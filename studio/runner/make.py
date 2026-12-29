"""Make one clip in the cloud (job kind "make"), from a picked moment to the finished file in the editor's Telegram.

Payload: {"clip": <bot clip id>, "video": "<id>", "moment": {start_s, end_s, hook_quote, hook_s, headline, why, format},
          "live": null | {"seg": 2.0, "sq_from": n, "sq_to": m}, "preacher": {...}, "rules": [...], "examples": [...],
          "note": null | "<the editor's note>", "prev": null | {previous plan}}
Steps (each timed): section (VOD sections or live pieces) -> Whisper -> cut plan (Sonnet, one narrow question, checked in
code) -> edges snapped into silence (code, from the sound) -> pm_clip cut + words -> proofread (Whisper vs YouTube,
Sonnet settles each disagreement) -> framing (pm_clip's tracker + wide shots shown whole) -> pm_clip render -> checks
(language, loudness, length) -> a look at the finished frames (Sonnet) -> captions -> Telegram -> the bot.
"""
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as c  # noqa: E402
import fastsec  # noqa: E402
import parts  # noqa: E402
import yt_upload  # noqa: E402

CL = os.path.abspath(os.path.join(HERE, "..", "cl"))
TOOLS = os.path.join(CL, "projects", "portion_media", "tools")
PM = os.path.join(TOOLS, "pm_clip.py")
FONTS = os.path.join(CL, "projects", "portion_media", "brand", "fonts")
SERMON = os.path.join(CL, "projects", "portion_media", "sermons", "JOB")
WORK = os.path.join(SERMON, "work")
NAME = "clip"
PAD = 25                                   # seconds fetched around the moment
FMT = ("137+bestaudio[ext=m4a][format_note*=original]/299+bestaudio[ext=m4a][format_note*=original]/137+140/299+140/"
       "136+bestaudio[ext=m4a][format_note*=original]/298+bestaudio[ext=m4a][format_note*=original]/136+140/298+140/"
       "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]")
WMODEL = None


def sh(cmd, timeout=None, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **kw)


def duration(path):
    r = sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path])
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def whisper():
    global WMODEL
    if WMODEL is None:
        sys.path.insert(0, os.path.join(CL, "core"))
        import x_formatter as xf
        from faster_whisper import WhisperModel
        WMODEL = WhisperModel(xf.local_model("large-v3-turbo"), device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    return WMODEL


ANCHOR_OK = 0.6        # the picked line must be heard at least this well in the section (0-1)
ANCHOR_FOUND = 0.75    # ...or found this well in the video's captions, to move the section to it
ANCHOR_LOST = 0.4      # under this a sermon card's line is simply not there (between: made, with a flag)


def hear(sec, vocab):
    """Whisper on a section: its words with times."""
    sys.path.insert(0, os.path.join(CL, "core"))
    import x_formatter as xf
    import contextlib
    # the transcriber prints the words it heard: never into this public repo's run log (found 25 Dec 2026)
    with open(os.devnull, "w", encoding="utf-8") as quiet, contextlib.redirect_stdout(quiet):
        xf.transcribe(whisper(), sec, sec[:-4] + ".words.json", vocab, context=True)
    words = json.load(open(sec[:-4] + ".words.json", encoding="utf-8"))["words"]
    return [w for w in words if w["text"].strip()]


# ---------- 1. the section ----------

def section_check(vid, a, b, sec):
    """A silent proof run also fetches the section the old way and compares: same pictures, same sound, same start?"""
    old, t0 = sec[:-4] + "_old.mp4", time.time()
    section_vod(vid, a, b, old, fast=False)
    took = round(time.time() - t0)

    def prints(f, s):
        o = sh(["ffmpeg", "-v", "error", "-i", f, "-map", f"0:{s}:0", "-c", "copy", "-f", "framemd5", "-"]).stdout
        return [l.rsplit(",", 1)[-1].strip() for l in o.splitlines() if l and not l.startswith("#")]

    res = {"fast_way_used": FAST["used"], "fast_way_s": FAST["s"], "old_way_s": took, "seconds": [duration(sec), duration(old)]}
    for s in ("v", "a"):
        x, y = prints(sec, s), prints(old, s)
        res[s] = {"packets": [len(x), len(y)], "same": len(set(x) & set(y)), "first_same": bool(x and y and x[0] == y[0]),
                  "last_same": bool(x and y and x[-1] == y[-1])}
    os.remove(old)
    return res

FAST = {"used": False, "s": None}      # whether the section came the fast way (a silent proof reports it)


def section_vod(vid, a, b, out, fast=True):
    t0 = time.time()
    if fast and fastsec.fetch(vid, a, b, out, FMT) and duration(out) >= (b - a) - 3:
        c.log("section: fast way")
        FAST.update(used=True, s=round(time.time() - t0))
        return
    for attempt in range(1, 7):
        if os.path.exists(out) and duration(out) >= (b - a) - 3:
            return
        if os.path.exists(out):
            os.remove(out)
        rc, _, err = c.ytdlp(["-q", "-f", FMT, "--merge-output-format", "mp4", "--downloader", "ffmpeg", "--downloader-args",
                              "ffmpeg_i:-reconnect 1 -reconnect_streamed 1 -reconnect_on_network_error 1 -reconnect_delay_max 20 -rw_timeout 30000000",
                              "--download-sections", f"*{a:.1f}-{b:.1f}", "-o", out[:-4] + ".%(ext)s", "--", vid], timeout=900)
        if c.BOT_WALL.search(err):
            raise RuntimeError("youtube login refused (bot check): " + err.strip()[-200:])
        if os.path.exists(out) and duration(out) >= (b - a) - 3:
            return
        time.sleep(15 * attempt)
    raise RuntimeError(f"section download failed: {err.strip()[-300:]}")


def section_live(vid, live, out):
    """Build the section from the live stream's own numbered pieces (event mode: no waiting for the replay)."""
    fmt = "137+140/299+140/136+140/298+140/bv*[height<=1080]+140"
    for attempt in range(4):
        rc, o, err = c.ytdlp(["--live-from-start", "-f", fmt, "--print", "LS %(live_status)s", "--print", "urls", "--", vid], timeout=180)
        status = next((l[3:].strip() for l in o.splitlines() if l.startswith("LS ")), "")
        if status and status not in ("is_live", "post_live"):
            # 28 Nov: for an ended live YouTube gives the replay's plain file addresses, where "&sq=N" means nothing
            # (each "piece" was a slice of the whole file): only a running (or just-ended) live has numbered pieces
            c.log("not live any more: using the replay")
            return False
        urls = [l for l in o.splitlines() if l.startswith("http")]
        if len(urls) >= 2:
            break
        time.sleep(15)
    else:
        return False                                       # not live any more: the caller uses the replay
    d = os.path.join(WORK, "pieces")
    for kind, url in (("v", urls[0]), ("a", urls[1])):
        os.makedirs(os.path.join(d, kind), exist_ok=True)
        nums = list(range(int(live["sq_from"]), int(live["sq_to"]) + 1))
        for rnd in range(4):
            need = [n for n in nums if not os.path.exists(os.path.join(d, kind, f"{n}.m4s"))]
            if not need:
                break
            cfg = os.path.join(d, kind + ".cfg")
            with open(cfg, "w") as f:
                for n in need:
                    f.write(f'url = "{url}&sq={n}"\noutput = "{os.path.join(d, kind, str(n) + ".m4s").replace(os.sep, "/")}"\n')
            try:
                sh(["curl", "-sL", "--fail", "--remove-on-error", "--parallel", "--parallel-max", "8", "--max-time", "60",
                    "--retry", "2", "--retry-delay", "2", "-K", cfg], timeout=240)
            except subprocess.TimeoutExpired:
                pass
        have = sum(os.path.exists(os.path.join(d, kind, f"{n}.m4s")) for n in nums)
        if have < 0.95 * len(nums):
            # 28 Nov: an ended live's pieces were slow or gone and the job died after 15 min; the replay is the way then
            c.log(f"live pieces: only {have} of {len(nums)}, using the replay")
            shutil.rmtree(d, ignore_errors=True)
            return False
        with open(os.path.join(d, kind + ".mp4"), "wb") as f:
            for n in nums:
                p = os.path.join(d, kind, f"{n}.m4s")
                if os.path.exists(p):
                    f.write(open(p, "rb").read())
    # re-zero the stream clock (pieces carry the live position) in one quick encode
    r = sh(["ffmpeg", "-y", "-v", "error", "-i", os.path.join(d, "v.mp4"), "-i", os.path.join(d, "a.mp4"),
            "-filter_complex", "[0:v]setpts=PTS-STARTPTS[v];[1:a]asetpts=PTS-STARTPTS,aresample=async=1[a]",
            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", out], timeout=1800)
    if r.returncode != 0:
        raise RuntimeError("live section build failed: " + r.stderr[-300:])
    shutil.rmtree(d, ignore_errors=True)
    return True


# ---------- 2. words and phrases ----------

def phrases(words, gap=0.32, most=14):
    """Section words grouped into short phrases (split at sentence ends and pauses): the cut plan picks whole phrases,
    so every cut falls between words."""
    runs, cur = [], []
    for i, w in enumerate(words):
        pause = w["start"] - words[i - 1]["end"] if i else 0.0
        # a real pause, or a smaller one right before a word that starts a clause
        if cur and (pause > gap or (pause >= 0.12 and len(cur) >= 3 and opener(w))):
            runs.append(cur)
            cur = []
        cur.append(i)
        # every sentence end closes a phrase, even a short one ("9th." must not open the next sentence's phrase, 28 Nov)
        if sentence_end(w["text"]):
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    out = [p for r in runs for q in split_question(words, r) for p in split_run(words, q, most)]
    return [{"id": k, "w0": p[0], "w1": p[-1], "start": words[p[0]]["start"], "end": words[p[-1]]["end"],
             "text": " ".join(words[i]["text"] for i in p)} for k, p in enumerate(out)]


def sentence_end(text):
    return bool(re.search(r"[.?!]$", text)) and not re.fullmatch(r"(Mr|Mrs|Dr|St|Rev|Prof|Pst|Ps|No)\.", text)


# words a clause usually starts with (Whisper often gives fast speech no full stops, so the words have to say it)
OPENERS = {"why", "what", "how", "when", "where", "who", "and", "but", "so", "because", "if", "now", "then", "sometimes",
           "listen", "look"}


def opener(w):
    return re.sub(r"[^a-z']", "", w["text"].lower()) in OPENERS


QUESTION = {"why", "what", "how", "when", "where", "who"}


def split_question(words, run):
    """A stretch that ends in a question mark with no full stop before the question: the question starts at its last
    question word, so it gets its own phrase ("...has done this | why are you clapping for the guy playing keyboard?")."""
    if not words[run[-1]]["text"].endswith("?"):
        return [run]
    for k in range(len(run) - 3, 3, -1):
        if re.sub(r"[^a-z']", "", words[run[k]]["text"].lower()) in QUESTION:
            return [run[:k], run[k:]]
    return [run]


def split_run(words, run, most):
    """A stretch with no pause and no full stop that is longer than `most` words: split it where the speaker pauses
    longest, rather at the start of a clause, never one or two words into one (25 Dec 2026: the old split counted 14
    words and closed, so "Why are" fell into the phrase before and the hook opened on "you clapping...")."""
    out = []
    while len(run) > most:
        best, top = None, None
        for k in range(5, min(most, len(run) - 3) + 1):          # the next phrase would start at run[k]
            i = run[k]
            score = words[i]["start"] - words[i - 1]["end"] + 0.002 * k
            if opener(words[i]):
                score += 0.12
            if opener(words[run[k - 1]]) or opener(words[run[k - 2]]):
                score -= 0.25
            if top is None or score >= top:
                best, top = k, score
        out.append(run[:best])
        run = run[best:]
    out.append(run)
    return out


# ---------- 3. cut plan ----------

CUT_SCHEMA = {"type": "object", "required": ["ranges", "mono_first", "headline", "hook_lines", "hook_key", "label", "end_line", "flags", "why"],
              "properties": {
                  "ranges": {"type": "array", "minItems": 1, "maxItems": 9, "items": {"type": "object", "required": ["from", "to", "role"],
                             "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "role": {"type": "string"}}}},
                  "mono_first": {"type": "boolean"}, "headline": {"type": "string"},
                  "hook_lines": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
                  "hook_key": {"type": "string"}, "label": {"type": "string"}, "end_line": {"type": "string"},
                  "context": {"type": "string"},
                  "flags": {"type": "array", "items": {"type": "string"}}, "why": {"type": "string"},
                  "rule": {"type": "string"}}}


def text_width(text, font, size):
    from PIL import ImageFont
    return ImageFont.truetype(os.path.join(FONTS, font), size).getlength(text)


special_event, event_line = c.special_event, c.event_line


def label_fits(text):
    """Does the name line fit the bar? Drawn in capitals with 0.09 em between letters; pm_clip.label_size goes down to
    26 px for a long one (28 Dec 2026: this measured small letters without the spacing, and a label ran off the bar)."""
    t = (text or "").upper()
    return text_width(t, "Figtree-SemiBold.ttf", 26) + 0.09 * 26 * len(t) <= 1080 - 2 * (46 + 22) - 2 * 24


# ---------- copy QA: every line a viewer reads (headline, context, end card, title, captions) ----------
# Taken over from the checks the editor's other brands already run on their copy (25 Dec 2026): filler words, slogan
# shapes, talk about our own process; and two truth checks: words put in quote marks and numbers must be in the clip.

FILLER = ["delve", "testament to", "vibrant", "tapestry", "landscape", "game-changer", "game changer", "seamless", "leverage",
          "robust", "embark", "dive in", "deep dive", "crucial", "pivotal", "navigate", "unlock", "elevate", "in today's world",
          "let that sink in", "here's the thing", "it's worth noting", "look no further", "next level", "whether you're"]
QUOTED = re.compile(r"[\"\u201c]([^\"\u201c\u201d]{3,400})[\"\u201d]")
SLOGAN = re.compile(r"\b(isn't|is not|wasn't|was not|aren't)\b[^.?!\n]{1,45}[.?!]\s+(It's|It is|It was|This is|They're)\b")
PROCESS = re.compile(r"\b(we (picked|chose|selected|checked|clipped|edited|found)|our (team|editors?|system)|"
                     r"this clip (was|is) (taken|cut|selected|picked))\b", re.I)
UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                    "fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}


def copy_shape(text):
    """Problems of form in one piece of our copy (the speaker's own words inside quote marks are left alone)."""
    bad = []
    ours = QUOTED.sub(" ", text)
    if "\u2014" in text or "\u2013" in text:
        bad.append("no long dash: use a full stop, a comma or a colon")
    hits = [w for w in FILLER if re.search(r"\b" + re.escape(w) + r"\b", ours.lower())]
    if hits:
        bad.append(f"filler words nobody says to a friend: {', '.join(hits)}; use the plain word")
    if SLOGAN.search(ours):
        bad.append("no slogan shape (\"X isn't A. It's B.\"): say it as one flowing sentence")
    if PROCESS.search(ours):
        bad.append("never talk about how the clip was picked or made: write only about the moment")
    sents = [x for x in re.split(r"(?<=[.!?])\s+", re.sub(r"#\w+", "", ours)) if x.strip()]
    run = 0
    for x in sents:
        run = run + 1 if len(x.split()) <= 3 and not x.strip().endswith("?") else 0
        if run >= 3:
            bad.append("no stop-start fragments (\"Two months. Zero sales. One text.\"): join them into a sentence")
            break
    return bad


def heard_numbers(heard):
    """Every number the clip, its title or its date gives: digits as written, and number words up to 99 ("twenty four")."""
    out = set(re.findall(r"\d+", heard.replace(",", "")))
    toks = c.norm(heard.replace("-", " "))
    for i, w in enumerate(toks):
        if w in UNITS:
            out.add(str(UNITS[w]))
        if w in TENS:
            out.add(str(TENS[w]))
            if i + 1 < len(toks) and toks[i + 1] in UNITS and UNITS[toks[i + 1]] < 10:
                out.add(str(TENS[w] + UNITS[toks[i + 1]]))
    return out


def copy_truth(text, heard):
    """Never misquote, never a number the clip doesn't give: words in quote marks must be heard in the clip (4+ words),
    and every number must be in the clip, its title or its date."""
    bad = []
    timed = [(0, w) for w in heard.split()]
    for q in QUOTED.findall(text):
        if len(q.split()) >= 4 and c.quote_score(timed, q) < 0.8:
            bad.append(f"the words in quote marks are not what the clip says: \"{q[:70]}\"; quote it exactly or drop the quote marks")
    have = heard_numbers(heard)
    plain = re.sub(r"#\w+|\b\d?\s?[A-Z][a-z]+ \d+:\d+(-\d+)?", " ", text)          # hashtags and Bible references aside
    missing = [n for n in re.findall(r"\d+", plain.replace(",", "")) if n not in have]
    if missing:
        bad.append(f"the number {', '.join(sorted(set(missing)))} is not in the clip, its title or its date: leave it out or say it without the number")
    return bad


def copy_qa(fields, heard, state):
    """All copy problems for {field: text}. The truth checks send an answer back once; if the second answer still
    fails them they are kept in state["soft"] for the editor's eyes instead of throwing the copy away."""
    state["n"] = state.get("n", 0) + 1
    bad = [f"{k}: {b}" for k, t in fields.items() if t for b in copy_shape(t)]
    soft = [f"{k}: {b}" for k, t in fields.items() if t for b in copy_truth(t, heard)]
    state["soft"] = soft
    return bad + (soft if state["n"] == 1 else [])


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


REBROADCAST = re.compile(r"re-?broadcast|replay|throwback|classic|from the archive", re.I)


def context_on(vid):
    """The context line under the name: playbook settings.json {"context_card": true}, or {"only_videos": [...]} while
    a new look is being tried on one clip."""
    v = (c.playbook_file("settings.json", {}) or {}).get("context_card")
    return bool(v) and (v is True or vid in (v.get("only_videos") or []))


def context_check(p, date=None):
    """The context line: one short line of ours that adds what the clip does not say, and no fact the brief didn't give."""
    t = (p.get("context") or "").strip()
    bad = []
    if not 12 <= len(t) <= 56 or text_width(t, "Figtree-SemiBold.ttf", 30) > 900:
        bad.append(f"context: one line of 12-56 characters (it is {len(t)}); it must fit one line on the screen")
    if re.search(r"[#@\u2014\u2013!\"\u201c\u201d]", t) or t.endswith("."):
        bad.append("context: no hashtag, quote marks, dash, exclamation mark or closing full stop")
    low = lambda x: re.sub(r"[^a-z0-9 ]", "", x.lower())
    if low(t) and (low(t) in low(p["headline"]) or low(p["headline"]) in low(t) or low(t) == low(p["label"])):
        bad.append("context: it repeats the headline or the label; say what they don't (where, when, to whom, what he was teaching)")
    if date and len(date) == 8:                                    # YYYYMMDD: a year or month named must be the video's
        yrs = re.findall(r"\b(?:19|20)\d\d\b", t)
        if any(y != date[:4] for y in yrs):
            bad.append(f"context: the year must be the video's ({date[:4]}) or left out")
        named = [m for m in MONTHS if re.search(r"\b" + m + r"\b", t.lower())]
        if any(m != MONTHS[int(date[4:6]) - 1] for m in named):
            bad.append(f"context: the month must be the video's ({MONTHS[int(date[4:6]) - 1].title()}) or left out")
    return bad


TESTIMONY = re.compile(r"testimon|testif", re.I)
NOT_THE_PREACHER = re.compile(r"\b(guest|member|sister|brother|congregant|testifier|unknown)\b", re.I)


def is_testimony(mo, heard=""):
    """The picked moment is somebody's testimony told by that person (a member, a guest), not the preacher's own
    words: the card's speaker is not the preacher and the card calls it a testimony (clip 18, 25 Dec 2026: a
    woman's testimony went out under the pastor's name alone)."""
    who = str(mo.get("speaker") or "")
    said = " ".join(str(mo.get(k) or "") for k in ("why", "headline", "judge", "speaker"))
    if re.search(r"preach|pastor|bishop|apostle|minister|prophet|\bhost\b", who, re.I):
        return False                                    # a guest PREACHER's message is not a testimony
    # 29 Dec 2026: the card said "family story", never the word, while the woman herself said it: her words count too
    return bool(NOT_THE_PREACHER.search(who) and TESTIMONY.search(said + ("" if re.search("unknown", who, re.I) else " " + heard)))


def check_plan(ph, fmt, ev=None, ctx=False, date=None, heard="", state=None, testimony=False):
    state = {} if state is None else state

    def check(p):
        bad = context_check(p, date) if ctx else []
        if date == "rebroadcast" and ctx and re.search(r"\b(19|20)\d\d\b|\b(" + "|".join(MONTHS) + r")\b", (p.get("context") or "").lower()):
            bad.append("context: this is a re-broadcast, so its date is not known: no year or month")
        bad += copy_qa({"headline": p["headline"], "end_line": p["end_line"], **({"context": p.get("context") or ""} if ctx else {})},
                       heard, state)
        # the event leads the label only when it fits with a name behind it; a long one is named in the context line instead
        if ev and label_fits(ev["name"] + " \u00b7 Pastor E.A. Adeboye") and ev["name"].lower() not in p["label"].lower() \
                and "testimony" not in p["label"].lower():
            bad.append(f"label: at this special service it must start with the event: \"{ev['name']} · <preacher>\"")
        n = len(ph)
        total = 0.0
        for k, r in enumerate(p["ranges"]):
            if not (0 <= r["from"] <= r["to"] < n):
                bad.append(f"range {k + 1}: phrase ids must be 0-{n - 1} with from <= to")
                continue
            total += ph[r["to"]]["end"] - ph[r["from"]]["start"] + 0.5
        lo, hi = (30, 172) if fmt != "long" else (240, 1500)   # shorts: up to ~170 s + the end card (3-min cap, 8 Dec 2026)
        if not lo <= total <= hi:
            bad.append(f"the clip would be about {total:.0f} s; it must be {lo}-{hi} s")
        if p.get("mono_first") and len(p["ranges"]) > 1 and p["ranges"][0]["from"] <= p["ranges"][1]["from"]:
            bad.append("mono_first is only for a hook taken from LATER in the story (range 1 must come after range 2 in time)")
        if re.match(r"\s*[A-Z][\w.'’ ]{1,34}:\s", p["headline"]):
            bad.append("headline: never start with a name and a colon; the name is in the label under it. Start with the line itself")
        joined = " ".join(l.strip() for l in p["hook_lines"])
        if re.sub(r"\s+", " ", joined).strip() != re.sub(r"\s+", " ", p["headline"]).strip():
            bad.append("hook_lines joined with spaces must equal the headline word for word")
        if not 2 <= len(p["hook_lines"]) <= 3:
            bad.append("the headline must be broken into 2 or 3 hook_lines")
        for l in p["hook_lines"]:
            if text_width(l, "Figtree-ExtraBold.ttf", 74) > 852:
                bad.append(f"hook line too wide for the screen: '{l}' (keep each line to about 22 characters)")
        if p["hook_key"] and p["hook_key"].lower().strip(".,!?") not in [w.lower().strip(".,!?'\"") for w in p["headline"].split()]:
            bad.append("hook_key must be one word of the headline")
        if text_width(p["end_line"], "Literata-SemiBoldItalic.ttf", 50) > 920 or len(p["end_line"]) > 40:
            bad.append(f"end_line too long: '{p['end_line']}' (at most about 35 characters)")
        if testimony and "testimony" not in p["label"].lower():
            bad.append("label: this clip is a member's or guest's testimony, so the label says so before the host's name: "
                       "\"<programme> testimony \u00b7 <preacher>\", e.g. \"NSPPD testimony \u00b7 Pastor Jerry Eze\"")
        if not label_fits(p["label"]):
            bad.append("label too long for the screen (it is drawn in capitals): use the preacher's name only, or the event's "
                       "usual short form, and let the context line name the event in full")
        return bad
    return check


def plan_user(pay, m, ph, yt_text, examples):
    mo = pay["moment"]
    d8 = str(m.get("upload_date") or "")
    when = [f"Date of the video: {int(d8[6:8])} {MONTHS[int(d8[4:6]) - 1].title()} {d8[:4]}"] if len(d8) == 8 and d8.isdigit() else []
    if REBROADCAST.search(m.get("title") or ""):
        when = ["This is a re-broadcast of an older service: the day it was first held is not known, so state no date."]
    lines = [f"Sermon: {m.get('title')}", f"Channel: {m.get('channel')}", *when, *event_line(special_event(m.get("title"))),
             f"Preacher (as shown on screen): {(pay.get('preacher') or {}).get('label') or 'check the transcript and the channel'}",
             f"Format: {mo.get('format', 'short')}",
             *([f"Who speaks in the picked moment (from its card): {mo.get('speaker')}"] if mo.get("speaker") else []),
             *(["This is a member's or guest's testimony, told by that person: the label names the programme and says "
                "\"testimony\" before the host's name, and the headline tells that person's story (never credit it to the preacher)."]
               if is_testimony(mo, " ".join(p["text"] for p in ph)) else []),
             f"The picked moment: hook \"{mo.get('hook_quote')}\"; idea for the headline: \"{mo.get('headline')}\"; why: {mo.get('why')}", ""]
    if examples:
        lines += ["Clips the editor approved (headline | hook lines | end line):"]
        lines += [f"- {e.get('headline')} | {' / '.join(e.get('hook_lines') or [])} | {e.get('end_line') or ''}" for e in examples[:12]]
        lines.append("")
    if pay.get("note"):
        lines += ["THE EDITOR SENT THIS CLIP BACK WITH A NOTE. Make a new plan that fixes it:", f"Note: {pay['note']}",
                  "Previous plan: " + json.dumps(pay.get("prev") or {}, ensure_ascii=False)[:3000],
                  "Also write `rule`: the general rule this note implies for every future clip, in one plain sentence "
                  "(empty if the note is only about this clip).", ""]
    lines += ["Phrases of the section (id [start-end seconds] text). Ranges are whole phrases, from id to id:"]
    lines += [f"P{p['id']} [{p['start']:.2f}-{p['end']:.2f}] {p['text']}" for p in ph]
    if yt_text:
        lines += ["", "YouTube's captions for the same minutes (a second hearing; words may differ):", yt_text]
    return "\n".join(lines)


# ---------- 4. edges into silence (code decides, from the sound) ----------

def envelope(path):
    raw = sh_bytes(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"])
    pcm = np.frombuffer(raw, np.int16).astype(np.float32)
    hop = 160                                                   # 10 ms
    n = len(pcm) // hop
    frames = pcm[:n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)


def sh_bytes(cmd):
    return subprocess.run(cmd, capture_output=True).stdout


def quietest(env, t0, t1):
    a, b = max(0, int(t0 * 100)), min(len(env), int(t1 * 100))
    if b <= a:
        return (t0 + t1) / 2
    k = a + int(np.argmin(env[a:b]))
    return k / 100.0 + 0.005


def on_sound(env, floor, t):
    """The same test pm_clip's cut check uses: the 40 ms around a cut edge are more than 12 dB over the room."""
    a, b = max(0, int((t - 0.02) * 100)), min(len(env), int((t + 0.02) * 100) + 1)
    if b <= a:
        return False
    return 10 * np.log10(np.mean(10 ** (env[a:b] / 10)) + 1e-12) > floor + 12


def start_in(words, env, w0):
    lo = max((words[w0 - 1]["start"] if w0 > 0 else 0.0) + 0.12, words[w0]["start"] - 0.6)
    return quietest(env, lo, max(lo + 0.02, words[w0]["start"] - 0.04))


def snap(words, ph, plan, env, sec_len, notes=None):
    """Range edges from phrases: start in the quiet 0.1-0.45 s before the first word, end in the quiet after the last
    word (never within 0.3 s of it when the pause allows); the last range runs on into the room's response.
    Two ranges that follow each other in the sermon become one (no seam to hear, no words said twice). A start that
    lands on sound gets a line for the editor in `notes`; it moves only when it sits one or two words into a clause."""
    out = []
    rs = []
    for r in plan["ranges"]:
        if rs and r["from"] == rs[-1]["to"] + 1:
            rs[-1] = dict(rs[-1], to=r["to"])
        else:
            rs.append(dict(r))
    floor = float(np.percentile(env, 10)) if len(env) else 0.0
    hold = 0.0
    for k, r in enumerate(rs):
        w0, w1 = ph[r["from"]]["w0"], ph[r["to"]]["w1"]
        if on_sound(env, floor, start_in(words, env, w0)):
            # no pause before the first word. Only one repair is safe: a phrase that begins one or two words into a
            # clause ("Why are | you clapping") goes back to the clause's first word. A phrase that already begins a
            # clause stays where it is: walking back for a pause pulled "that prohibit them" in front of "why are you
            # clapping" (clip 19, 25 Dec 2026). The speaker's own words decide, the editor hears the join.
            if not opener(words[w0]):
                for back in (1, 2):
                    i = w0 - back
                    if i < 0 or sentence_end(words[i]["text"]):
                        break
                    if opener(words[i]):
                        c.log(f"range {k + 1}: started {back} word(s) into a clause, moved back to its first word")
                        w0 = i
                        break
            if notes is not None and on_sound(env, floor, start_in(words, env, w0)):
                notes.append({"k": k, "t": 0, "text": " ".join(w["text"] for w in words[w0:w0 + 5]),
                              "why": ("the clip opens" if k == 0 else f"part {k + 1} starts") + " while the speaker is still talking "
                                     "(no pause to cut in): listen to that join"})
        t_in, t_out = words[w0]["start"], words[w1]["end"]
        prev_start = words[w0 - 1]["start"] if w0 > 0 else 0.0
        next_start = words[w1 + 1]["start"] if w1 + 1 < len(words) else sec_len
        next_end = words[w1 + 1]["end"] if w1 + 1 < len(words) else sec_len
        # Whisper's word edges are approximate (late on plosives, early at ends): search a wide window and let the
        # sound decide; the gap between two words is always quieter than either word (28 Nov: a start landed on sound)
        lo = max(prev_start + 0.12, t_in - 0.6)
        a = quietest(env, lo, max(lo + 0.02, t_in - 0.04))
        if k == len(rs) - 1:
            # the end: the pause or the congregation's response (amen, applause), up to 2.8 s, never the next sentence
            room = next_start - 0.08 - t_out
            b = t_out + max(0.3, min(2.8, room)) if room > 0.35 else quietest(env, t_out + 0.08, max(t_out + 0.1, next_start - 0.03))
            hold = round(max(0.0, 2.6 - (b - t_out)), 2)
        else:
            hi = min(t_out + 0.8, max(next_start + 0.1, (next_start + next_end) / 2))
            b = quietest(env, t_out + 0.3, hi) if next_start - t_out > 0.4 else quietest(env, t_out + 0.04, max(t_out + 0.1, hi))
        out.append([max(0.0, a), min(sec_len - 0.05, b)])
    return out, hold


def ts(x):
    return f"{int(x // 3600):02d}:{int(x // 60 % 60):02d}:{x % 60:06.3f}"


def clock_offset(words, yt_abs, a):
    """Where section second 0 sits on YouTube's clock: the median gap between matching words (Whisper vs captions).
    A section download starts on the keyframe before the asked time, up to ~6 s early."""
    import difflib
    yt = [(t, w) for t, w in yt_abs if a - 30 <= t <= a + words[-1]["end"] + 30]
    nw = [re.sub(r"[^\w']", "", w["text"].lower()) for w in words]
    ny = [re.sub(r"[^\w']", "", w.lower()) for _, w in yt]
    sm = difflib.SequenceMatcher(None, nw, ny, autojunk=False)
    d = [yt[j + k][0] - words[i + k]["start"] for i, j, n in sm.get_matching_blocks() if n >= 3 for k in range(n)]
    if len(d) < 15:
        return a
    off = float(np.median(d))
    return off if abs(off - a) < 15 else a


# ---------- 5. proofread ----------

FIX_SCHEMA = {"type": "object", "required": ["decisions", "flags"], "properties": {
    "decisions": {"type": "array", "items": {"type": "object", "required": ["id", "text"],
                  "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}},
    "flags": {"type": "array", "items": {"type": "object", "required": ["words", "why"],
              "properties": {"words": {"type": "string"}, "why": {"type": "string"}}}}}}


def locate(words, phrase):
    """Index of the word where `phrase` (as it reads in the final subtitles) best matches, or 0."""
    import difflib
    q = [re.sub(r"[^\w']", "", x.lower()) for x in phrase.split()]
    toks = [re.sub(r"[^\w']", "", w["text"].lower()) for w in words]
    best, at = 0.0, 0
    for i in range(0, max(1, len(toks) - len(q) + 1)):
        r = difflib.SequenceMatcher(None, q, toks[i:i + len(q)], autojunk=False).ratio()
        if r > best:
            best, at = r, i
    return at


def proofread(words, yt_clip, names, label):
    """words: Whisper's clip words. yt_clip: YouTube's words in clip time (or []). Returns (fixed words, flags)."""
    import difflib
    nw = [re.sub(r"[^\w']", "", w["text"].lower()) for w in words]
    issues = []
    if yt_clip:
        ny = [re.sub(r"[^\w']", "", w["text"].lower()) for w in yt_clip]
        sm = difflib.SequenceMatcher(None, nw, ny, autojunk=False)
        for op, a, b, x, y in sm.get_opcodes():
            if op == "equal" or (op == "insert"):
                continue
            issues.append({"i": a, "n": b - a, "whisper": " ".join(w["text"] for w in words[a:b]),
                           "youtube": " ".join(w["text"] for w in yt_clip[x:y])})
    taken = {k for it in issues for k in range(it["i"], it["i"] + it["n"])}
    for i, w in enumerate(words):
        if w.get("p", 1) < 0.55 and i not in taken:
            issues.append({"i": i, "n": 1, "whisper": w["text"], "youtube": "(low confidence)"})
    issues.sort(key=lambda it: it["i"])
    text = " ".join(f"[{i}]{w['text']}" for i, w in enumerate(words))
    user = (f"Preacher: {label}\nNames that may appear (spell them like this): {', '.join(names) or 'none listed'}\n\n"
            f"The clip's subtitles (Whisper), each word with its index:\n{text}\n\n"
            "Places where YouTube's captions heard something else, or Whisper was unsure:\n"
            + ("\n".join(f"#{k} words [{it['i']}..{it['i'] + it['n'] - 1}] whisper: \"{it['whisper']}\" | youtube: \"{it['youtube']}\""
                         for k, it in enumerate(issues)) or "(none)")
            + "\n\nFor every # give the final text for those words: Whisper's words when they make sense, YouTube's when "
              "theirs make sense and Whisper's don't (no flag needed then), your best reading from both when the sense is "
              "clear; empty text removes noise words never said. Then read the whole final text once as sentences: flag ONLY "
              "lines that still make no sense after that, names you are unsure of, and Yoruba/Pidgin/Igbo words (give the "
              "English meaning). In `words`, copy 3-8 words exactly as they read in the FINAL text, so the line can be found.")
    ans = c.brain(c.scrub(c.prompt("proofread")), user, FIX_SCHEMA,
                  check=lambda a: [] if all(0 <= d["id"] < len(issues) for d in a["decisions"]) else ["ids must be the # numbers"],
                  label="proofread")
    out = [dict(w) for w in words]
    repl = {}
    for d in ans["decisions"]:
        it = issues[d["id"]]
        new = d["text"].split()
        old = [w["text"] for w in words[it["i"]:it["i"] + it["n"]]]
        if [re.sub(r"[^\w']", "", x.lower()) for x in new] != [re.sub(r"[^\w']", "", x.lower()) for x in old]:
            repl[it["i"]] = (it["n"], new)
    for i in sorted(repl, reverse=True):                       # from the end, so indexes stay valid
        n, new = repl[i]
        seg = out[i:i + n]
        if not seg:
            continue
        t0, t1 = seg[0]["start"], seg[-1]["end"]
        k = len(new)
        out[i:i + n] = [dict(seg[0], text=x, start=round(t0 + (t1 - t0) * j / k, 3), end=round(t0 + (t1 - t0) * (j + 1) / k, 3), p=1.0)
                        for j, x in enumerate(new)]
    flags = []
    for f in ans["flags"][:8]:
        i = locate(out, f["words"]) if out else 0
        flags.append({"t": round(out[i]["start"], 1) if out else 0, "text": f["words"][:80], "why": f["why"]})
    return out, sorted(flags, key=lambda f: f["t"]), len(repl), len(issues)


# ---------- 6. framing ----------

def frame_and_fit(spec):
    """pm_clip's tracker, plus wide shots shown whole (a tiny preacher in a 9:16 crop looks lost) and the head placed
    just under the bar (src_y from where the faces really are)."""
    sys.path.insert(0, TOOLS)
    import pm_clip as pm
    clip = os.path.join(WORK, NAME + "_cut.mp4")
    fr = spec.get("framing", {})
    a = pm.analyse(clip)
    x0, shots = pm.track(a, fr.get("dark_cue", False), fr.get("overrides"), fr.get("x0_range"), fr.get("cuts"))
    fit, tops, chins, hs, faces = [], [], [], [], []
    for k, (s0, s1) in enumerate(shots):
        sampled = [i for i in range(s0, s1) if i in a["faces"]]
        biggest = [max(a["faces"][i], key=lambda f: f["w"]) for i in sampled if a["faces"][i]]
        frac = len(biggest) / max(1, len(sampled))
        med = float(np.median([f["w"] for f in biggest])) if biggest else 0.0
        if (s1 - s0) / a["fps"] >= 0.4 and (frac < 0.4 or med < 95):
            fit.append(k)
        else:
            tops += [f["cy"] - 0.85 * f["h"] for f in biggest]
            chins += [f["cy"] + 0.65 * f["h"] for f in biggest]
            hs += [f["h"] for f in biggest]
            faces += [(f["cy"], f["h"]) for f in biggest]
    np.savez(os.path.join(WORK, NAME + ".track.npz"), x0=x0, n=a["n"], fps=a["fps"], shots=np.array(shots))
    pm.shot_sheet(clip, a, x0, shots, os.path.join(WORK, NAME + "_shots.png"))
    pm.audit_sheet(clip, x0, os.path.join(WORK, NAME + "_audit.jpg"))
    tb = dict(spec["topbar"])
    if tops:
        top = float(np.percentile(tops, 10))
        tb["src_y"] = int(max(0, min(150, top - 70)))
        chin = float(np.percentile(chins, 90))
        if float(np.median(hs)) > 250 or tb["h"] + (chin - tb["src_y"]) * tb["scale"] > 1035:
            tb["scale"] = 0.85                                    # big close-ups: a little wider so the chin clears the subtitles
        tb.update(clear_face(tb, faces))
    return fit, tb, len(shots)


SUB_CLEAR = 1035       # output px: a chin above this line is clear of the subtitles (they start at 1045)


FULL_WIDTH = 0.5625    # at this scale the broadcast's whole width is on screen, nothing cut at the sides


def clear_face(tb, faces):
    """The face must sit between the headline bar and the subtitles. When it sits low in the broadcast's picture (a
    phone video shown inside a slide: clip 18, 25 Dec 2026, the subtitles and our logo lay over the woman's mouth for
    the whole clip), the picture is lifted, and made smaller only as far as needed, down to the broadcast's full width.
    `faces` = every sampled face as (centre y, height) in source px: the place is chosen by how many of them are clear,
    so one odd face or a speaker who moves about doesn't decide it (29 Dec 2026: the highest and lowest face did, and
    her mouth stayed covered). Returns the topbar values to change (nothing when the faces are already clear)."""
    cy, fh = np.array([f[0] for f in faces], float), np.array([f[1] for f in faces], float)
    top, chin = cy - 0.65 * fh, cy + 0.65 * fh                   # a little hair may go under the bar, never the forehead

    def bad(src_y, scale):
        covered = tb["h"] + (chin - src_y) * scale > SUB_CLEAR
        cut = top < src_y
        return float(np.mean(covered)), float(np.mean(cut))
    now = bad(tb["src_y"], tb["scale"])
    if now[0] <= 0.1:
        return {}
    best = (sum(now), 0, tb["src_y"], tb["scale"])
    for k, scale in enumerate(sorted({float(tb["scale"]), 0.85, 0.77, 0.7, 0.63, FULL_WIDTH}, reverse=True)):
        if scale > tb["scale"]:
            continue
        here = min((sum(bad(y, scale)), k, y, scale) for y in range(0, 481, 10))
        if here[0] < best[0] - 0.02:
            best = here
        if best[0] <= 0.1:                                       # the largest picture that keeps nine faces in ten clear
            break
    return {"src_y": int(best[2]), "scale": best[3]}


# ---------- 7. look ----------

LOOK_SCHEMA = {"type": "object", "required": ["ok", "problems"], "properties": {"ok": {"type": "boolean"},
               "problems": {"type": "array", "items": {"type": "object", "required": ["t", "to", "kind", "what"],
                            "properties": {"t": {"type": "number"}, "to": {"type": "number"}, "what": {"type": "string"},
                                           "kind": {"type": "string", "enum": ["face", "wrong_person", "text_on_face", "lower_third",
                                                                               "logo", "flash", "headline", "other"]}}}}}}


def look(out, every=3.0):
    sheet = os.path.join(WORK, "look_sheet.jpg")
    dur = duration(out)
    n = max(1, int(dur // every))
    cols = 6
    rows = (n + cols - 1) // cols
    font = os.path.join(FONTS, "Figtree-SemiBold.ttf").replace("\\", "/").replace(":", "\\:")
    sh(["ffmpeg", "-y", "-v", "error", "-i", out, "-vf", f"fps=1/{every},scale=216:384,drawtext=fontfile='{font}':text='%{{pts\\:hms}}':x=6:y=6:fontsize=18:fontcolor=yellow:box=1:boxcolor=black,tile={cols}x{rows}",
        "-frames:v", "1", "-q:v", "3", sheet])
    first = os.path.join(WORK, "look_first.jpg")
    sh(["ffmpeg", "-y", "-v", "error", "-i", out, "-frames:v", "1", "-q:v", "3", first])
    if not os.path.exists(sheet):
        return []
    user = (f"Look at two pictures of a finished 9:16 sermon clip: {first} (frame 0) and {sheet} (one frame every {every:.0f} s, "
            "time in yellow). Use the Read tool on both. Check: the preacher's face is in frame and not cut off; no text "
            "(headline bar, subtitles, logo) covers a face; the headline on the bar is readable at frame 0; no frame shows the "
            "wrong person framed on their own while the preacher speaks, a black or white flash, or another channel's logo. "
            "Report only real problems: `t` the second it starts, `to` the second it ends (the last frame that shows it), "
            "`kind` as the system prompt lists them.")
    os.environ["BRAIN_CWD"] = WORK
    try:
        ans = c.claude(c.scrub(c.prompt("look")), user, LOOK_SCHEMA, tools="Read", max_turns=6, label="look")
    finally:
        os.environ.pop("BRAIN_CWD", None)
    return [] if ans.get("ok") else ans.get("problems", [])


FIT_MAX_S = 30.0       # a shot longer than this is never switched to "shown whole" by the bot (it would change the whole clip)


def auto_fix(spec, problems, seconds):
    """Changes to the render spec for the picture problems the bot can fix itself. Returns [{"done": words for the
    editor, "for": [the problems it answers]}] and edits `spec` in place; an empty list means nothing to re-render.
    - the preacher's face cut off / out of frame, or the wrong person framed: that shot is shown whole (the wide
      picture as a band), so nobody is cropped out;
    - the broadcast's own lower-third text (offering account details, lyric lines): a soft band covers it for those seconds;
    - text over a face: the picture is shown a little smaller so the face clears the text.
    Everything else (another channel's logo, a flash, the headline) stays a flag for the editor."""
    out = []
    try:
        tr = np.load(os.path.join(WORK, NAME + ".track.npz"))
        fps, shots = float(tr["fps"]), [(int(x), int(y)) for x, y in tr["shots"]]
    except Exception:  # noqa: BLE001
        fps, shots = 0.0, []
    body = max(1.0, seconds - 2.5)                                   # the end card is not the sermon's picture
    fit = set(spec.get("framing", {}).get("fit_shots") or [])
    for p in problems:
        kind = (p.get("kind") or "other").lower()
        t0 = max(0.0, float(p.get("t") or 0))
        t1 = min(body, max(t0, float(p.get("to") or t0)))
        if t0 >= body:
            continue
        if kind in ("face", "wrong_person") and fps:
            hit = [k for k, (x, y) in enumerate(shots) if x / fps <= t1 and y / fps > t0
                   and k not in fit and (y - x) / fps <= FIT_MAX_S]
            if hit:
                fit.update(hit)
                out.append({"done": f"{c.hms(t0)}: {p['what'][:90]} → that shot is now shown whole", "for": [p]})
        elif kind == "lower_third":
            spec.setdefault("masks", []).append({"start": round(max(0.0, t0 - 1.5), 2), "end": round(min(body, t1 + 1.5), 2)})
            out.append({"done": f"{c.hms(t0)}: {p['what'][:90]} → covered with a soft band", "for": [p]})
        elif kind == "text_on_face" and float(spec["topbar"].get("scale", 1.0)) > 0.85:
            spec["topbar"]["scale"] = 0.85
            out.append({"done": f"{c.hms(t0)}: {p['what'][:90]} → the picture is shown a little smaller", "for": [p]})
    if fit:
        spec.setdefault("framing", {})["fit_shots"] = sorted(fit)
    return out


# ---------- 8. captions ----------

CAP_SCHEMA = {"type": "object", "required": ["youtube_title", "youtube", "instagram", "tiktok", "facebook", "x"],
              "properties": {k: {"type": "string"} for k in ["youtube_title", "youtube", "instagram", "tiktok", "facebook", "x"]}}


def event_check(a, ev):
    """At a special service: the event's name in every caption, its hashtags on IG/TikTok/YouTube; never in the
    YouTube title (the editor, 25 Dec 2026: Shorts titles naming an event won 0.41x as often; the title is who + what)."""
    if not ev:
        return [] if a["x"].count("#") == 0 else ["x: no hashtags"]
    core = re.sub(r"\s*\b20\d\d\b", "", ev["name"]).strip().lower()     # the name without its year
    bad = [f"{k}: name the special service ({ev['name']}) naturally" for k in ["youtube", "instagram", "tiktok", "facebook", "x"]
           if core not in a[k].lower()]
    if core in a["youtube_title"].lower():
        bad.append(f"youtube_title: leave the special service ({ev['name']}) out of the title; it stays in the description and the other captions")
    for tag in ev.get("tags") or []:
        bad += [f"{k}: add the hashtag {tag}" for k in ["instagram", "tiktok", "youtube"] if tag.lower() not in a[k].lower()]
    if a["x"].count("#") > len(ev.get("tags") or []):
        bad.append(f"x: only the event's hashtags ({' '.join(ev.get('tags') or [])}), no others")
    return bad


CAP_TEXTS = ["youtube_title", "youtube", "instagram", "tiktok", "facebook", "x"]


def captions(spec, words, pay, m, state=None):
    pre = pay.get("preacher") or {}
    ev = special_event(m.get("title"))
    name = spec["label"].split("·")[-1].strip()
    mo = pay.get("moment") or {}
    user = "\n".join([f"Headline on screen: {spec['headline']}", f"Label on screen: {spec['label']}",
                      f"Preacher (the channel's; the label says who speaks): {name}", f"Church: {pre.get('church', '')}",
                      f"Stream or sermon title: {m.get('title') or ''}", *event_line(ev),
                      f"The editor's note on the moment: {mo.get('why') or ''}",
                      f"Verified handles (use only these, each only on its own platform): {json.dumps(pre.get('handles') or {}, ensure_ascii=False)}",
                      f"What the clip says (subtitles): {' '.join(w['text'] for w in words)}", ""])
    heard = " ".join([w["text"] for w in words] + [m.get("title") or "", spec["label"], str(m.get("upload_date") or "")[:4]])
    return c.brain(c.scrub(c.prompt("captions")), user, CAP_SCHEMA, label="captions",
                   check=lambda a: caption_check(a, name, ev) + copy_qa({k: a[k] for k in CAP_TEXTS}, heard, state if state is not None else {}))


BAIT = re.compile(r"\b(type|comment|drop)\b[^.\n]{0,25}\bamen\b|\b(share|tag|repost)\b[^.\n]{0,12}\b(this|if|with|someone|a friend)\b"
                  r"|\blike (and|if you)\b|follow for part|\bclaim it\b|link in bio", re.I)
LINK = re.compile(r"https?://|www\.|\b[a-z0-9-]+\.(com|org|net|tv|ng)\b", re.I)


def caption_check(a, name, ev):
    """The platforms' own limits (read 25 Dec 2026) and the house rules a caption must pass."""
    bad = [] if len(a["youtube_title"]) <= 100 else ["youtube_title over 100 characters"]
    surname = re.sub(r"[^A-Za-z]", "", (name or "").split()[-1]) if (name or "").split() else ""
    if len(surname) > 2 and surname.lower() not in a["youtube_title"].lower():
        bad.append(f"youtube_title: write the preacher's name in words ({name}); for a testimony, as its host or programme")
    if "#" in a["youtube_title"]:
        bad.append("youtube_title: no hashtags")
    for k, most in [("instagram", 5), ("tiktok", 5), ("youtube", 3)]:
        if a[k].count("#") > most:
            bad.append(f"{k}: at most {most} hashtags")
    if len(a["x"]) > 280:
        bad.append(f"x: {len(a['x'])} characters, the limit is 280 (aim for 270)")
    if a["facebook"].count("#") > len((ev or {}).get("tags") or []):
        bad.append("facebook: no hashtags except the special service's")
    for k in ["facebook", "x"]:
        if LINK.search(a[k]):
            bad.append(f"{k}: no links or web addresses")
    for k in ["youtube", "instagram", "tiktok", "facebook", "x"]:
        hit = BAIT.search(a[k])
        if hit:
            bad.append(f"{k}: no ask to like, comment, share, tag or type Amen ('{hit.group(0)}')")
        if re.search(r"sermon on\b", a[k], re.I):
            bad.append(f"{k}: say what the moment is, never 'sermon on <topic>'")
        if "—" in a[k]:
            bad.append(f"{k}: no long dash")
    firsts = [a[k].strip().split("\n")[0].strip().lower() for k in ["youtube", "instagram", "tiktok", "facebook"]]
    if len(set(firsts)) < 4:
        bad.append("each platform's caption needs its own first sentence: two of them start with the same line")
    return bad + event_check(a, ev)


def template_captions(spec, pay, m=None):
    """Captions without the writing helper (the house template): headline, credit, verified handles, brand line, hashtags.
    No "sermon on <topic>" line (a moment is not the whole sermon); at a special service, the event and its hashtags."""
    pre = pay.get("preacher") or {}
    name = spec["label"].split("·")[-1].strip()
    church = pre.get("church") or ""
    h = pre.get("handles") or {}
    ev = special_event((m or {}).get("title"))
    credit = f"🎤 {name}" + (f" · {church}" if church else "")
    tag = "#" + re.sub(r"[^A-Za-z]", "", name.split(" ", 1)[-1] if " " in name else name)
    etags = (ev.get("tags") or []) if ev else []
    five = " ".join(([tag] + etags + ["#Sermon", "#Faith", "#Jesus", "#Christian"])[:5])
    three = " ".join(([tag] + etags + ["#Sermon", "#Faith"])[:3])
    base = f"{spec['headline']}\n\n{name} at {ev['name']}." if ev else spec["headline"]
    return {"youtube_title": f"{spec['headline']} | {name}"[:100],
            "youtube": f"{base}\n\n{credit}{(' ' + h['YouTube']) if h.get('YouTube') else ''}\n\nSubscribe to Portion Media for a daily portion of the Word.\n\n{three}",
            "instagram": f"{base}\n\n{credit}{(' ' + h['IG']) if h.get('IG') else ''}\n\nFollow Portion Media for a daily portion of the Word.\n\n{five}",
            "tiktok": f"{base}\n\n{credit}{(' ' + h['TikTok']) if h.get('TikTok') else ''}\n\nFollow Portion Media for a daily portion of the Word.\n\n{five}",
            "facebook": f"{base}\n\n{credit}\n\nFollow Portion Media for a daily portion of the Word." + (f"\n\n{' '.join(etags)}" if etags else ""),
            "x": f"{spec['headline']}\n\n{name}{(' at ' + ev['name']) if ev else ''}{(' ' + h['X']) if h.get('X') else ''}" + (f"\n\n{' '.join(etags)}" if etags else "")}


# ---------- main ----------

def main():
    pay = c.job()
    vid, mo = pay["video"], pay["moment"]
    fmt = mo.get("format", "short")
    clip_id = pay.get("clip")
    os.makedirs(os.path.join(WORK, "sections"), exist_ok=True)
    os.makedirs(os.path.join(SERMON, "clips"), exist_ok=True)
    c.report("progress", clip=clip_id, note="started")
    with c.Step("youtube info"):
        m = pay.get("meta") or {}
        if not m.get("title"):
            m = c.meta(vid)
    if not pay.get("preacher"):
        chans = (c.playbook_file("channels.json", {}) or {}).get("channels", [])
        cid, cname = m.get("channel_id") or "", (m.get("channel") or "").lower()
        pay["preacher"] = next((x for x in chans if (cid and cid in x["url"]) or x["name"].lower() == cname
                                or x["label"].lower() == cname or x["label"].lower() in cname), None)
    a = max(0.0, float(mo["start_s"]) - PAD)
    b = float(mo["end_s"]) + PAD
    if m.get("duration"):
        b = min(b, float(m["duration"]))
    sec = os.path.join(WORK, "sections", f"sec_{int(a)}.mp4")
    live = pay.get("live")
    timing_whisper = False
    cap, yt_abs, moved, pre_flags = None, [], 0.0, []
    quote = (mo.get("hook_quote") or "").strip()
    hook_at = float(mo.get("hook_s") or mo["start_s"])

    def move_to(shift):
        """The moment sits `shift` s from where its card says (a live card's times are the live stream's clock; the
        replay's clock can differ): the section is taken from its real place."""
        na = max(0.0, float(mo["start_s"]) + shift - PAD)
        nb = float(mo["end_s"]) + shift + PAD
        if m.get("duration"):
            nb = min(nb, float(m["duration"]))
        return na, nb, os.path.join(WORK, "sections", f"sec_{int(na)}.mp4")

    with c.Step("section"):
        if live and section_live(vid, live, sec):
            timing_whisper = True
            a = int(live["sq_from"]) * float(live["seg"])
        else:
            cap = c.captions(vid, WORK)
            for wait in (20, 40):
                if cap or not live:
                    break
                time.sleep(wait)                                # the fetch came back empty: YouTube may just have refused it
                cap = c.captions(vid, WORK)
            yt_abs = c.caption_words(cap) if cap else []
            if live and quote and yt_abs:
                # 25 Dec 2026 (clip 15): a live card made after the live ended was cut from the wrong part of the replay.
                # The picked line is looked up in the replay's captions first, and the section follows it.
                sc, at = c.find_quote(yt_abs, quote, near=hook_at)
                if sc >= ANCHOR_FOUND and abs(at - hook_at) > 8:
                    moved = at - hook_at
                    a, b, sec = move_to(moved)
                    c.log(f"re-anchored on the replay ({moved:+.0f} s)")
            section_vod(vid, a, b, sec)
    sec_check = None
    if pay.get("proof_only"):
        with c.Step("section, the old way (compare)"):
            sec_check = section_check(vid, a, b, sec)
    with c.Step("whisper"):
        vocab = ", ".join(filter(None, [(pay.get("preacher") or {}).get("label"), m.get("channel")] + (pay.get("names") or [])))[:600]
        words = hear(sec, vocab)
    if len(words) < 30 and not moved:
        raise RuntimeError(f"Whisper heard only {len(words)} words in the section (music, silence or the wrong audio track?)")
    # Is the picked line really in this section? (cheap, and it stops a clip of the wrong part before any rendering)
    heard = c.quote_score([(w["start"], w["text"]) for w in words], quote) if quote else 1.0
    if heard < ANCHOR_OK and not timing_whisper:
        sc, at = c.find_quote(yt_abs, quote, near=hook_at + moved) if yt_abs else (0.0, 0.0)
        if sc >= ANCHOR_FOUND and abs(at - (hook_at + moved)) > 20:
            with c.Step("re-anchor"):
                moved = at - hook_at
                a, b, sec = move_to(moved)
                section_vod(vid, a, b, sec)
                words = hear(sec, vocab)
                heard = c.quote_score([(w["start"], w["text"]) for w in words], quote)
        if heard < ANCHOR_OK:
            if live or heard < ANCHOR_LOST:
                said = f"the picked line isn't in the section taken from the video (heard {heard:.0%} of it at {c.hms(hook_at + moved)})"
                if not yt_abs:
                    # not final: another machine may get the captions (25 Dec 2026: one try had them, the next didn't)
                    raise RuntimeError(f"{said}, and I couldn't get the video's captions to find it by (none yet, or YouTube "
                                       f"refused them just now). Line: \"{quote[:120]}\"")
                raise c.Final(f"{said}, and the replay's captions don't have it either (best match {sc:.0%}). Line: \"{quote[:120]}\"")
            pre_flags.append({"t": 0, "text": quote[:80], "why": f"the picked line was only partly heard in this section ({heard:.0%}): check it's the right moment"})
    if len(words) < 30:
        raise RuntimeError(f"Whisper heard only {len(words)} words in the section (music, silence or the wrong audio track?)")
    sec_len = duration(sec)
    ph = phrases(words)
    off = clock_offset(words, yt_abs, a) if yt_abs else a     # section time = YouTube time - off (the download starts on a keyframe)
    yt = [(t - off, w) for t, w in yt_abs]
    yt_text = c.transcript([(t, w) for t, w in yt if 0 <= t <= sec_len], every=10) if yt else ""
    examples = pay.get("examples") or c.playbook_file("examples.json", []) or []
    system = c.scrub(c.prompt("cut")).replace("{rules}", c.scrub(c.playbook_file("rules/house.md", "")))
    if pay.get("rules"):
        system += "\n\nRules learned from the editor's reviews (follow them):\n- " + "\n- ".join(pay["rules"])
    ctx_on = context_on(vid) and fmt != "long"
    d8 = str(m.get("upload_date") or "")
    # what a line of ours may quote or count from: the section's words, the title, the video's date
    heard_all = " ".join([w["text"] for w in words] + [m.get("title") or "", d8[:4], str(int(d8[6:8])) if len(d8) == 8 and d8.isdigit() else ""])
    plan_qa, cap_qa = {}, {}
    try:
        with c.Step("cut plan"):
            plan = c.brain(system, plan_user(pay, m, ph, yt_text, examples), CUT_SCHEMA, check=check_plan(ph, fmt, special_event(m.get("title")), ctx_on,
                                             "rebroadcast" if REBROADCAST.search(m.get("title") or "") else str(m.get("upload_date") or ""),
                                             heard_all, plan_qa, is_testimony(mo, " ".join(p["text"] for p in ph))), label="cut plan")
        env = envelope(sec)
        cut_notes = []
        ranges, hold = snap(words, ph, plan, env, sec_len, cut_notes)
        for n in cut_notes:                                     # where that join is in the finished clip
            n["t"] = round(sum(y - x for x, y in ranges[:n.pop("k")]), 1)
        pre_flags += cut_notes
        mono = []
        if plan.get("mono_first") and len(ranges) > 1:
            mono = [[0, round(ranges[0][1] - ranges[0][0], 2)]]
        n_lines = len(plan["hook_lines"])
        key = ""                    # no word of the headline is highlighted (the editor, 25 Dec 2026); the field stays for old plans
        # the file's own name: for a live, `a` moves to the first piece's position after the file is named (28 Nov)
        spec = {"name": NAME, "source": "work/sections/" + os.path.basename(sec), "source_offset": round(off, 3),
                "timestamps": [[ts(x), ts(y)] for x, y in ranges], "headline": plan["headline"], "hook_lines": plan["hook_lines"],
                "hook_key": [key] if key else [], "label": plan["label"], "credit": "",
                "framing": {}, "scripture": [], "mono": mono, "fixes": [], "topbar": {"h": 625, "scale": 1.0, "src_y": 150},
                "hook_y": 290, "label_y": 292 + 96 * n_lines, "logo_boxes": [], "hold": hold,
                "end_card": {"question": plan["end_line"]}, "loop_seam": True}
        if ctx_on:
            # the line sits under the name inside the bar; a 3-line headline moves up to the safe zone's edge and the
            # bar grows by 19 px so the line has room
            if n_lines >= 3:
                spec.update(hook_y=272, label_y=528, context={"text": plan["context"].strip(), "y": 584})
                spec["topbar"]["h"] = 644
            else:
                spec.update(context={"text": plan["context"].strip(), "y": spec["label_y"] + 62})
        if timing_whisper:
            spec["timing"] = "whisper"
        manifest = {"vocabulary": vocab, "snippets": [spec]}
        json.dump(manifest, open(os.path.join(SERMON, "snippets.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        json.dump({"id": vid, "title": m.get("title"), "channel": m.get("channel")}, open(os.path.join(SERMON, "episode.json"), "w", encoding="utf-8"))
        with c.Step("cut"):
            r = sh([sys.executable, PM, "cut", SERMON, NAME], cwd=CL, timeout=1800)
            if r.returncode != 0:
                raise RuntimeError("cut failed: " + (r.stdout + r.stderr)[-600:])
            warns = [l.strip() for l in r.stdout.splitlines() if "WARN" in l]
            r = sh([sys.executable, PM, "words", SERMON, NAME], cwd=CL, timeout=600)
            if r.returncode != 0:
                raise RuntimeError("words failed: " + (r.stdout + r.stderr)[-600:])
        cw = json.load(open(os.path.join(WORK, NAME + ".words.json"), encoding="utf-8"))
        # YouTube's words in clip time, range by range (the same mapping pm_clip uses)
        yt_clip, clip_t = [], 0.0
        for x, y in ranges:
            yt_clip += [{"text": w, "start": clip_t + t - x} for t, w in yt if x - 0.05 <= t < y - 0.1]
            clip_t += y - x
        with c.Step("proofread"):
            fixed, flags, n_fix, n_issue = proofread(cw["words"], yt_clip, pay.get("names") or [], plan["label"])
            flags = pre_flags + flags
        json.dump({"clip": NAME + "_cut.mp4", "proofread": True, "source": cw.get("source"), "words": fixed},
                  open(os.path.join(WORK, NAME + ".final.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        with c.Step("frame"):
            fit, tb, n_shots = frame_and_fit(spec)
            spec["framing"]["fit_shots"] = fit
            spec["topbar"] = tb
            json.dump(manifest, open(os.path.join(SERMON, "snippets.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            os.utime(os.path.join(WORK, NAME + ".track.npz"))
        S = {"pay": pay, "m": m, "fmt": fmt, "clip_id": clip_id, "vid": vid, "plan": plan, "manifest": manifest, "ranges": ranges,
             "a": a, "words": words, "fixed": fixed, "flags": flags, "warns": warns, "n_fix": n_fix, "n_issue": n_issue,
             "n_shots": n_shots, "moved": moved, "ctx_on": ctx_on, "plan_qa": plan_qa, "sec_check": sec_check}
        tr = np.load(os.path.join(WORK, NAME + ".track.npz"))
        of, S["proof"] = machines(pay, vid, int(tr["n"]) / float(tr["fps"]))
        if of:
            # The render is shared out: this machine stops here, `of` machines render the pieces side by side, and
            # a last one joins them, checks the clip and sends it (stage "join").
            with c.Step("hook bar"):
                r = sh([sys.executable, PM, "setup", SERMON, NAME], cwd=CL, timeout=900, env=dict(os.environ, DO_NOT_TRACK="1"))
                if r.returncode != 0:
                    raise RuntimeError("render setup failed: " + (r.stdout + r.stderr)[-600:])
            S.update(of=of, steps=c.STEPS, usage=c.USAGE)
            c.report("progress", clip=clip_id, note=f"rendering on {of} machines")
            parts.hand_over(S, SERMON, "prep", PREP_FILES, {"parts": json.dumps(list(range(of))), "of": str(of)})
            c.log(f"handed to {of} render machines")
            return
        with c.Step("render"):
            done = render_whole()
    except c.PlanLimit as e:
        c.limit_wait(e)
    after_render(S, os.path.join(SERMON, "clips", NAME + ".mp4"), done)


PREP_FILES = ["snippets.json", "episode.json", f"work/{NAME}_cut.mp4", f"work/{NAME}.final.json", f"work/{NAME}.track.npz",
              f"work/pm_layers/{NAME}_hookbar.mp4", f"work/pm_layers/{NAME}_hookbar/index.html"]
MACHINES_MAX = 8       # render machines for one clip (the account's other jobs need room too)


def machines(pay, vid, seconds):
    """How many machines share this clip's render (0 = this machine renders it whole), and whether this run also
    proves the split (renders the clip whole too and compares the two files). Playbook settings.json "split_render":
    false = never; {"machines": n} = that many; {"proof": ["<video id>", ...]} = prove it on those videos; missing =
    on, one machine per 8 s of clip, 2 to 8."""
    cfg = (c.playbook_file("settings.json", {}) or {}).get("split_render", True)
    if (cfg is False and not pay.get("proof_only")) or not os.environ.get("GITHUB_OUTPUT") or pay.get("split") is False:
        return 0, False
    cfg = cfg if isinstance(cfg, dict) else {}
    of = int(cfg.get("machines") or min(MACHINES_MAX, max(2, math.ceil(seconds / 8))))
    return max(2, min(MACHINES_MAX, of)), bool(pay.get("proof_only")) or vid in (cfg.get("proof") or [])


def render_whole():
    """pm_clip's render of the whole clip on this machine. Returns its DONE / CHECK lines."""
    r = sh([sys.executable, PM, "render", SERMON, NAME], cwd=CL, timeout=3600, env=dict(os.environ, DO_NOT_TRACK="1"))
    if r.returncode != 0 or not os.path.exists(os.path.join(SERMON, "clips", NAME + ".mp4")):
        raise RuntimeError("render failed: " + (r.stdout + r.stderr)[-900:])
    return [l for l in r.stdout.splitlines() if l.startswith(("DONE", "CHECK"))]


def join_parts():
    """The pieces from every render machine into the finished clip (pm_clip join). Returns its DONE / CHECK lines."""
    r = sh([sys.executable, PM, "join", SERMON, NAME], cwd=CL, timeout=1800, env=dict(os.environ, DO_NOT_TRACK="1"))
    if r.returncode != 0 or not os.path.exists(os.path.join(SERMON, "clips", NAME + ".mp4")):
        raise RuntimeError("join failed: " + (r.stdout + r.stderr)[-900:])
    return [l for l in r.stdout.splitlines() if l.startswith(("DONE", "CHECK"))]


def proof(out):
    """Is a clip rendered in pieces on several machines the same clip? The whole clip is rendered again here, on
    one machine, from the very same files, and the two are compared: frame count, where each stream starts, the
    picture frame by frame (matched by frame number, also one frame early and late, so a shift shows as a shift),
    the worst frames (saved from both, for the QC sheet), loudness, and the sound sample by sample.
    The joined one stays `out`."""
    split, single = os.path.join(WORK, "proof_split.mp4"), os.path.join(WORK, "proof_single.mp4")
    shutil.copy(out, split)
    t0 = time.time()
    render_whole()
    tr = np.load(os.path.join(WORK, NAME + ".track.npz"))
    res = {"whole_render_s": round(time.time() - t0), "frames_planned": int(tr["n"]), "fps": float(tr["fps"])}
    shutil.copy(out, single)
    shutil.copy(split, out)

    def facts(f):
        j = json.loads(sh(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                           "stream=codec_type,nb_read_frames,r_frame_rate,start_time,duration:format=duration,size,start_time",
                           "-of", "json", f]).stdout)
        v = next(x for x in j["streams"] if x["codec_type"] == "video")
        au = next((x for x in j["streams"] if x["codec_type"] == "audio"), {})
        pts = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", f]).stdout.split()
        pts = [float(x.strip(",")) for x in pts if x.strip(",")]
        steps = sorted({round(y - x, 4) for x, y in zip(pts, pts[1:])})
        loud = re.findall(r"I:\s+(-?[\d.]+) LUFS", sh(["ffmpeg", "-hide_banner", "-nostats", "-i", f, "-af", "ebur128", "-f", "null", "-"]).stderr)
        return {"frames": int(v["nb_read_frames"]), "rate": v["r_frame_rate"], "video_starts": v.get("start_time"),
                "video_s": v.get("duration"), "sound_starts": au.get("start_time"), "sound_s": au.get("duration"),
                "first_pts": pts[:3], "last_pts": pts[-2:], "frame_steps": steps[:6],
                "seconds": round(float(j["format"]["duration"]), 3), "mb": round(int(j["format"]["size"]) / 1e6, 2),
                "lufs": loud[-1] if loud else "?"}
    res["split"], res["whole"] = facts(split), facts(single)

    def compare(d):
        """Frame k of the joined clip against frame k + d of the whole render, by frame number."""
        log = f"proof_psnr_{d + 1}.log"
        a = f"[0:v]{'trim=start_frame=' + str(-d) + ',' if d < 0 else ''}setpts=N/FRAME_RATE/TB[a]"
        b = f"[1:v]{'trim=start_frame=' + str(d) + ',' if d > 0 else ''}setpts=N/FRAME_RATE/TB[b]"
        r = sh(["ffmpeg", "-hide_banner", "-nostats", "-i", split, "-i", single, "-lavfi",
                f"{a};{b};[a][b]psnr=stats_file={log}:shortest=1", "-f", "null", "-"], cwd=WORK, timeout=1800)
        mm = re.search(r"PSNR .*average:([\d.inf]+) min:([\d.inf]+)", r.stderr)
        rows = []
        try:
            rows = [(float(re.search(r"psnr_avg:([\d.]+|inf)", l).group(1)), int(re.search(r"n:(\d+)", l).group(1)) - 1)
                    for l in open(os.path.join(WORK, log))]
        except Exception:  # noqa: BLE001
            pass
        return {"avg": mm.group(1) if mm else None, "min": mm.group(2) if mm else None, "frames": len(rows),
                "under_35": sum(1 for v, _ in rows if v < 35), "under_30": sum(1 for v, _ in rows if v < 30),
                "worst": [{"frame": n, "psnr": v} for v, n in sorted(rows)[:6]]}
    res["picture"] = {f"{d:+d}": compare(d) for d in (-1, 0, 1)}
    best = max(res["picture"], key=lambda k: float(res["picture"][k]["avg"] or 0) if res["picture"][k]["avg"] != "inf" else 999)
    res["best_match"] = best
    r = sh(["ffmpeg", "-hide_banner", "-nostats", "-i", split, "-i", single, "-lavfi",
            f"[0:v]{'trim=start_frame=' + str(-int(best)) + ',' if int(best) < 0 else ''}setpts=N/FRAME_RATE/TB[a];"
            f"[1:v]{'trim=start_frame=' + str(int(best)) + ',' if int(best) > 0 else ''}setpts=N/FRAME_RATE/TB[b];[a][b]ssim=shortest=1",
            "-f", "null", "-"], cwd=WORK, timeout=1800)
    mm = re.search(r"SSIM .*All:([\d.]+)", r.stderr)
    res["ssim"] = float(mm.group(1)) if mm else None
    # the worst frames, from both files, for eyes (they go into the QC sheet)
    for k, w in enumerate(res["picture"][best]["worst"][:3]):
        n = w["frame"]
        for tag, f, nn in (("split", split, n + max(0, -int(best))), ("whole", single, n + max(0, int(best)))):
            sh(["ffmpeg", "-y", "-v", "error", "-i", f, "-vf", f"select=eq(n\\,{nn}),scale=540:-2", "-frames:v", "1", "-q:v", "3",
                os.path.join(WORK, f"proof_{k}_{tag}.jpg")])
    pa, pb = (np.frombuffer(sh_bytes(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", "48000", "-f", "s16le", "-"]), np.int16).astype(np.float64)
              for f in (split, single))
    n = min(len(pa), len(pb))
    if n:
        d = pa[:n] - pb[:n]
        big = np.nonzero(np.abs(d) > 8)[0]
        res["sound"] = {"samples": [len(pa), len(pb)], "max_diff": int(np.abs(d).max()), "rms_diff": round(float(np.sqrt((d ** 2).mean())), 3),
                        "over_8": int(len(big)), "first_over_8_s": round(float(big[0]) / 48000, 3) if len(big) else None}
    json.dump(res, open(os.path.join(WORK, "proof.json"), "w"), indent=1)
    return res


def qc_sheet(out, seconds):
    """Frames of the finished clip for whoever maintains the bot to look at, without sending the editor anything
    extra: three full-size stills (the opening, the middle, just before the end card) and pm_clip's contact sheet,
    passed on as an encrypted hand-over called "sheet" (kept one day). Never stops a clip."""
    if not os.environ.get("GITHUB_OUTPUT"):
        return
    try:
        rels = []
        for k, t in enumerate((2.5, seconds / 2, max(0.0, seconds - 5))):
            rel = f"work/qc_{k}.jpg"
            sh(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", out, "-frames:v", "1", "-q:v", "3", os.path.join(SERMON, rel)])
            rels.append(rel)
        rels += ["work/proof.json"] + [f"work/proof_{k}_{t}.jpg" for k in range(3) for t in ("split", "whole")]
        parts.pack(SERMON, "sheet", rels + [f"work/{NAME}_sheet.png"])
    except Exception as e:  # noqa: BLE001
        c.log(f"no QC sheet ({type(e).__name__})")


def after_render(S, out, done):
    """The clip is rendered: checks, the picture check, and what the bot can fix itself. A fix on a split render goes
    back to the render machines (stage "join2" finishes it); otherwise the clip is sent from here."""
    pay, manifest, flags = S["pay"], S["manifest"], S["flags"]
    spec = manifest["snippets"][0]
    with c.Step("checks"):
        checks = {"render": (done[-1] if done else "?").split("|", 1)[-1].strip()}
        probe = os.path.join(WORK, "lang.wav")
        sh(["ffmpeg", "-y", "-v", "error", "-i", out, "-t", "12", "-ac", "1", "-ar", "16000", probe])
        _, info = whisper().transcribe(probe, beam_size=1)
        checks["language"] = f"{info.language} {info.language_probability:.2f}"
        if info.language != "en":
            flags.append({"t": 0, "text": "", "why": f"the first 12 s sound like '{info.language}', not English: check the audio track"})
        checks["seconds"] = round(duration(out), 1)
        checks["mb"] = round(os.path.getsize(out) / 1e6, 1)
        checks["cut_warnings"] = S["warns"][:6]
        if S.get("of"):
            checks["machines"] = S["of"]
        if S.get("proof_result"):
            checks["proof"] = S["proof_result"]
    # The clip is made. From here a refused or failed writing step never throws it away (28 Nov: a limit at the
    # picture check lost a finished render): the picture check is skipped with a note, captions fall back to the template.
    problems, self_fixed = [], []
    with c.Step("look"):
        try:
            problems = look(out)
        except Exception as e:  # noqa: BLE001
            why = "the writing helper was at its limit" if isinstance(e, c.PlanLimit) else type(e).__name__
            problems = [{"t": 0, "what": f"the picture check didn't run ({why}): look at the framing yourself"}]
    # Picture problems the bot can fix itself are fixed and the clip rendered again, once (25 Dec 2026): the editor
    # gets the fixed clip with a line on what was done; anything it can't fix stays a flag.
    changes = auto_fix(spec, problems, checks["seconds"]) if problems and pay.get("auto_fix", True) else []
    if changes and S.get("of"):
        # the fixed version is rendered on the machines too; the first version travels along in case that fails
        json.dump(manifest, open(os.path.join(SERMON, "snippets.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        shutil.copy(out, os.path.join(WORK, "clip_before_fix.mp4"))
        S.update(steps=c.STEPS, usage=c.USAGE, checks=checks, problems=problems, fix_done=[ch["done"] for ch in changes],
                 fix_left=[p for p in problems if not any(p is x for ch in changes for x in ch["for"])])
        c.report("progress", clip=S["clip_id"], note=f"fixing the picture, rendering again on {S['of']} machines")
        parts.hand_over(S, SERMON, "fix", ["snippets.json"], {"fix": "1"})
        parts.pack(SERMON, "first", ["work/clip_before_fix.mp4"])
        c.log("picture fix handed to the render machines")
        return
    if changes:
        keep = os.path.join(WORK, "clip_before_fix.mp4")
        try:
            with c.Step("fix + render again"):
                shutil.copy(out, keep)
                json.dump(manifest, open(os.path.join(SERMON, "snippets.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
                os.utime(os.path.join(WORK, NAME + ".track.npz"))
                render_whole()
                if duration(out) < checks["seconds"] - 2:
                    raise RuntimeError("the fixed render came out short")
                checks["mb"] = round(os.path.getsize(out) / 1e6, 1)
            before = problems
            self_fixed = [ch["done"] for ch in changes]
            with c.Step("look again"):
                try:
                    problems = look(out)
                except Exception:  # noqa: BLE001
                    problems = [p for p in before if not any(p is x for ch in changes for x in ch["for"])]
        except Exception as e:  # noqa: BLE001
            c.log("the fix didn't render: keeping the first version")
            if os.path.exists(keep):
                shutil.copy(keep, out)
            self_fixed = []
            checks["fix_failed"] = f"{type(e).__name__}: {str(e)[:200]}"
    checks["self_fixed"] = self_fixed
    deliver(S, out, checks, problems, self_fixed)


def after_fix(S):
    """Stage "join2": the fixed version's pieces are back from the machines. Joined, looked at again and sent; if the
    fix failed anywhere, the first version is sent instead (it travelled along)."""
    out, keep, checks = os.path.join(SERMON, "clips", NAME + ".mp4"), os.path.join(WORK, "clip_before_fix.mp4"), S["checks"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        with c.Step(f"fix: join {S['of']} machines' pieces"):
            join_parts()
            if duration(out) < checks["seconds"] - 2:
                raise RuntimeError("the fixed render came out short")
            checks["mb"] = round(os.path.getsize(out) / 1e6, 1)
        self_fixed = S["fix_done"]
        with c.Step("look again"):
            try:
                problems = look(out)
            except Exception:  # noqa: BLE001
                problems = S["fix_left"]
    except Exception as e:  # noqa: BLE001
        c.log("the fix didn't render: keeping the first version")
        shutil.copy(keep, out)
        self_fixed, problems = [], S["problems"]
        checks["fix_failed"] = f"{type(e).__name__}: {str(e)[:200]}"
    checks["self_fixed"] = self_fixed
    deliver(S, out, checks, problems, self_fixed)


def deliver(S, out, checks, problems, self_fixed):
    """Captions, the private YouTube upload, the clip into the editor's chat, the report to the bot."""
    pay, m, fmt, clip_id, plan, manifest, ranges, a = (S[k] for k in ("pay", "m", "fmt", "clip_id", "plan", "manifest", "ranges", "a"))
    words, fixed, flags, n_fix, n_issue, n_shots, moved, ctx_on, plan_qa = (
        S[k] for k in ("words", "fixed", "flags", "n_fix", "n_issue", "n_shots", "moved", "ctx_on", "plan_qa"))
    spec, cap_qa = manifest["snippets"][0], {}
    qc_sheet(out, checks.get("seconds") or 0)
    with c.Step("captions"):
        try:
            caps = captions(spec, fixed, pay, m, cap_qa)
        except Exception as e:  # noqa: BLE001
            caps = template_captions(spec, pay, m)
            caps["_note"] = f"template captions ({type(e).__name__})"
    # a quote or a number the second answer still got wrong is not thrown away: the editor sees it with the clip
    flags += [{"t": 0, "text": "", "why": "check this wording, " + x} for x in (plan_qa.get("soft") or []) + (cap_qa.get("soft") or [])][:4]
    # YouTube: the finished Short goes up as PRIVATE while the file is here; the editor's ✅ makes it public (the bot),
    # his 🗑 or a newer version deletes it. A refused upload never stops the clip: he posts that one by hand.
    yt_id = None
    if yt_upload.on() and fmt == "short" and pay.get("youtube", True):
        with c.Step("youtube (private)"):
            try:
                yt_id = yt_upload.upload(out, caps["youtube_title"], caps["youtube"])
            except Exception as e:  # noqa: BLE001
                checks["youtube_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    send = out
    if os.path.getsize(out) > 49.5e6:                     # Telegram's bot upload limit: a phone copy that fits
        send = os.path.join(WORK, "clip_tg.mp4")
        kbps = int(48e6 * 8 / max(1.0, duration(out)) / 1000) - 200
        sh(["ffmpeg", "-y", "-v", "error", "-i", out, "-c:v", "libx264", "-preset", "medium", "-b:v", f"{kbps}k", "-maxrate",
            f"{kbps}k", "-bufsize", f"{2 * kbps}k", "-c:a", "copy", "-movflags", "+faststart", send], timeout=1800)
    mins = sum(s["s"] for s in c.STEPS) / 60
    flag_lines = [f"🎧 {f['t']:.0f}s: {c.esc(f['why'])}" + (f" (<i>{c.esc(f['text'])}</i>)" if f.get("text") else "") for f in flags[:6]]
    flag_lines += [f"👀 {p['t']:.0f}s: {c.esc(p['what'])}" for p in problems[:4]]
    fixed_lines = [f"🔧 {c.esc(x)}" for x in self_fixed[:4]]
    cap_text = (f"🎬 <b>{c.esc(plan['headline'])}</b>\n{c.esc(plan['label'])} · {checks['seconds']:.0f} s\n\n"
                + ("<b>Fixed by me after my own picture check:</b>\n" + "\n".join(fixed_lines) + "\n\n" if fixed_lines else "")
                + ("<b>Check these:</b>\n" + "\n".join(flag_lines) + "\n\n" if flag_lines else "")
                + ("▶️ It's on YouTube as <b>private</b>. ✅ makes it public there at once.\n\n" if yt_id else "")
                + "👉 ✅ if it's good, or <b>reply to this video</b> with a note and I'll fix it.")[:1024]
    kb = {"inline_keyboard": [[{"text": "✅ Approve", "callback_data": f"ok:{clip_id}"},
                               {"text": "✏️ Note", "callback_data": f"note:{clip_id}"},
                               {"text": "🗑 Drop", "callback_data": f"drop:{clip_id}"}]]}
    with c.Step("telegram"):
        with open(send, "rb") as f:
            msg = c.tg("sendVideo", files={"video": f}, chat_id=c.TG_CHAT, caption=cap_text, parse_mode="HTML",
                       supports_streaming="true", width=1080, height=1920, duration=int(checks["seconds"]), reply_markup=kb)
    prev = {"ranges_source": [[round(x + a, 2), round(y + a, 2)] for x, y in ranges],
            "ranges_text": [" ".join(w["text"] for w in words if x <= w["start"] < y)[:400] for x, y in ranges],
            "headline": plan["headline"], "hook_lines": plan["hook_lines"], "end_line": plan["end_line"], "label": plan["label"],
            "mono_first": plan.get("mono_first"), "context": (spec.get("context") or {}).get("text")}
    if ctx_on and (c.playbook_file("settings.json", {}) or {}).get("context_card") is not True:
        # a look on trial: one still of the top of the clip goes to the editor with it, so he judges the look itself
        try:
            still = os.path.join(WORK, "context_frame.jpg")
            sh(["ffmpeg", "-y", "-v", "error", "-ss", "2.5", "-i", out, "-frames:v", "1", "-q:v", "2", still])
            with open(still, "rb") as f:
                ph_msg = c.tg("sendPhoto", files={"photo": f}, chat_id=c.TG_CHAT, reply_to_message_id=msg["message_id"],
                              caption="A still from this clip: the new line under the name says where and when this is, "
                                      "in our own words. It is on this one clip only until you say yes.")
            checks["frame_file"] = (ph_msg.get("photo") or [{}])[-1].get("file_id")
        except Exception as e:
            c.log(f"context still not sent: {str(e)[:120]}")
    c.report("clip_ready", clip=clip_id, message_id=msg["message_id"], file_id=(msg.get("video") or {}).get("file_id"),
             spec=spec, plan=prev, captions=caps, flags=flags, look=problems, checks=checks, rule=plan.get("rule") or "",
             proofread={"issues": n_issue, "fixed": n_fix}, shots=n_shots, minutes=round(mins, 1), usage=c.USAGE,
             why=plan.get("why"), plan_flags=plan.get("flags") or [], youtube=yt_id, moved=round(moved, 1))
    c.log("clip sent")




def staged():
    """One clip, one machine: main() does everything. A clip whose render is shared out comes back here on other
    machines: MAKE_STAGE=join (the first render's pieces) and MAKE_STAGE=join2 (a picture fix's pieces)."""
    stage = os.environ.get("MAKE_STAGE") or ""
    if not stage:
        return main()
    S = parts.take_over(SERMON)
    os.makedirs(WORK, exist_ok=True)
    c.STEPS[:] = S.get("steps") or []                       # the earlier machines' steps and usage: one timing line
    c.USAGE.update(S.get("usage") or {})
    os.utime(os.path.join(WORK, NAME + ".track.npz"))       # newer than the cut: the framing is not redone
    if stage == "join2":
        return after_fix(S)
    c.STEPS.append({"step": f"render on {S['of']} machines", "s": round(time.time() - S["t_handed"]), "ok": True})
    with c.Step("join"):
        done = join_parts()
    if S.get("proof"):
        with c.Step("proof: the whole render on one machine, compared"):
            S["proof_result"] = proof(os.path.join(SERMON, "clips", NAME + ".mp4"))
            S["proof_result"]["section"] = S.get("sec_check")
            S["proof_result"]["label"] = (S.get("plan") or {}).get("label")
        if S["pay"].get("proof_only"):
            # a maintainer's test (payload "proof_only"): the numbers and frames go into the QC sheet, nothing is sent
            qc_sheet(os.path.join(SERMON, "clips", NAME + ".mp4"), duration(os.path.join(SERMON, "clips", NAME + ".mp4")))
            c.report("proof_done", proof=S["proof_result"])
            c.log("proof done (nothing sent)")
            return
    after_render(S, os.path.join(SERMON, "clips", NAME + ".mp4"), done)


if __name__ == "__main__":
    c.guarded(staged)
