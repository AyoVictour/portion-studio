"""Find one moment the editor asked for in plain words (job kind "seek"), e.g. "the testimony from tonight's service".

Payload: {"video": "<id>", "ask": "<what to find, in full words>", "request": "<his own words>", "rules": [...]}
- An ended video: YouTube's captions (or a rough transcript of our own when there are none), one narrow question to the
  brain: where is it? Code checks the quotes. The bot gets it as a proposal card ("You asked: ...").
- A live service: the stream's own numbered audio pieces from its very start, a fast rough transcript of all of it, the
  brain finds the part; that part is heard again with the big Whisper model and the brain picks its exact phrases. The
  card goes out at once with a 20-second sound bite, and 🎬 makes it from the live pieces, like a hot moment.
- Not there (yet): the bot is told why and how much was heard; while the service is live it looks again later.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as c  # noqa: E402

WORK = os.path.abspath("work")
BLOCK = 120                 # live pieces per rough-transcript block (~10 min): times stay right even if a piece is missing
MARGIN_S = 40               # the found part is heard again with this much around it
FIND_SCHEMA = {"type": "object", "required": ["found", "reason", "start", "end", "hook_quote", "hook_time", "conclusion_quote",
                                              "headline", "why", "speaker", "format"],
               "properties": {"found": {"type": "boolean"}, "reason": {"type": "string"}, "start": {"type": "string"},
                              "end": {"type": "string"}, "hook_quote": {"type": "string"}, "hook_time": {"type": "string"},
                              "conclusion_quote": {"type": "string"}, "headline": {"type": "string"}, "why": {"type": "string"},
                              "speaker": {"type": "string"}, "format": {"type": "string", "enum": ["short", "long"]}}}
EXACT_SCHEMA = {"type": "object", "required": ["from", "to", "hook_phrase", "hook_quote", "headline", "why", "speaker"],
                "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "hook_phrase": {"type": "integer"},
                               "hook_quote": {"type": "string"}, "headline": {"type": "string"}, "why": {"type": "string"},
                               "speaker": {"type": "string"}}}


def system_prompt(pay):
    s = c.scrub(c.prompt("seek"))
    if pay.get("rules"):
        s += "\n\nRules learned from the editor's reviews (follow them):\n- " + "\n- ".join(pay["rules"])
    return s


def ask_head(pay, title, channel, live):
    return (f"THE EDITOR ASKED FOR: {pay['ask']}\n(his words: \"{pay.get('request') or pay['ask']}\")\n\n"
            f"{'Live service (still on)' if live else 'Video'}: {title}\nChannel: {channel}\n"
            + "\n".join(c.event_line(c.special_event(title))) + "\n")


def get_photo(pay):
    """The screenshot he sent with the request (a Telegram file id), saved next to the work, or None."""
    if not pay.get("photo"):
        return None
    try:
        import requests
        f = c.tg("getFile", file_id=pay["photo"])
        r = requests.get(f"https://api.telegram.org/file/bot{c.TG_TOKEN}/{f['file_path']}", timeout=60)
        out = os.path.join(WORK, "shot.jpg")
        open(out, "wb").write(r.content)
        return out if r.ok and len(r.content) > 1000 else None
    except Exception as e:  # noqa: BLE001
        c.log(f"screenshot not fetched ({type(e).__name__})")
        return None


def find(system, user, check, photo, label="seek"):
    """The brain's 'where is it?'. With a screenshot it may open the picture (Read, from the work folder) first."""
    if not photo:
        return c.brain(system, user, FIND_SCHEMA, check=check, label=label)
    user = ("The editor also sent a screenshot of the moment: shot.jpg in the current folder. Open it first (Read shot.jpg) and "
            "note who is on stage, what they hold or wear, and any words on screen; use that to recognise the moment in the "
            "transcript (e.g. a minister reading a testimony while a family holds babies).\n\n" + user)
    os.environ["BRAIN_CWD"] = WORK
    try:
        return c.brain(system, user, FIND_SCHEMA, check=check, label=label, tools="Read", max_turns=6)
    finally:
        os.environ.pop("BRAIN_CWD", None)


def check_find(words, lo, hi, quote_min):
    def check(a):
        if not a["found"]:
            return []
        bad = []
        try:
            s, e, ht = c.secs(a["start"]), c.secs(a["end"]), c.secs(a["hook_time"])
        except ValueError:
            return ["times must be H:MM:SS"]
        if not (lo - 30 <= s < e <= hi + 30):
            bad.append(f"{a['start']}-{a['end']} is outside the transcript ({c.hms(lo)} to {c.hms(hi)})")
        if a["format"] == "short" and not 20 <= e - s <= 300:
            bad.append(f"a short needs 20-300 s of source, this is {e - s:.0f} s")
        if c.quote_score(words, a["hook_quote"], ht) < quote_min:
            bad.append("the hook quote is not word for word in the transcript near its time")
        return bad
    return check


# ---------- an ended video ----------

def seek_vod(pay, m):
    vid = pay["video"]
    from propose import rough_words
    cap = c.captions(vid, WORK)
    if cap:
        words, quote_min, kind = [(t, w) for t, w in c.caption_words(cap) if not w.startswith("[")], 0.8, "YouTube captions"
    else:
        with c.Step("rough transcript"):
            words, quote_min, kind = rough_words(vid), 0.7, "a rough machine transcript (names are often misheard)"
    if len(words) < 50:
        c.report("seek_none", reason="no words could be heard in that video", live=False, heard_s=0)
        return
    dur = float(m.get("duration") or words[-1][0])
    user = ask_head(pay, m.get("title"), m.get("channel"), False) + f"Length: {c.hms(dur)}\n\nTranscript ({kind}, time = start of each line):\n" + c.transcript(words)
    with c.Step("find it"):
        a = find(system_prompt(pay), user, check_find(words, 0, dur, quote_min), get_photo(pay))
    info = {"title": m.get("title"), "channel": m.get("channel"), "channel_id": m.get("channel_id"), "duration": m.get("duration")}
    if not a["found"]:
        c.report("seek_none", reason=a["reason"], live=False, heard_s=dur, info=info)
        return
    p = {k: a[k] for k in ("format", "start", "end", "hook_quote", "hook_time", "conclusion_quote", "headline", "why", "speaker")}
    p.update(start_s=c.secs(a["start"]), end_s=c.secs(a["end"]), hook_s=c.secs(a["hook_time"]), score=10, asked=pay["ask"])
    c.report("proposals", info=info, proposals=[p], asked=pay["ask"], usage=c.USAGE)


# ---------- a live service ----------

def gentle_fetch(lv, head, budget_s=900):
    """Every piece 0..head, gently: YouTube throttles bulk downloads from GitHub's machines (8 Dec 2026: 194 of 1502 pieces
    in one rush; from a home connection all 400 of a batch came in 14 s). Batches of 100, 4 at a time, a pause between
    batches, a fresh address and a longer pause when it refuses, until 98% is in or the time is up."""
    import collections
    import subprocess
    import time
    t0, rnd = time.time(), 0
    while time.time() - t0 < budget_s:
        missing = [n for n in range(0, head + 1) if n not in lv.have]
        if len(missing) <= 0.02 * (head + 1):
            break
        rnd += 1
        batch = missing[:100]
        cfg = os.path.join(WORK, "fetch.cfg")
        with open(cfg, "w") as f:
            for n in batch:
                f.write(f'url = "{lv.aurl}&sq={n}"\noutput = "{os.path.join(L_A(), f"{n}.m4s.part").replace(os.sep, "/")}"\n')
        try:
            r = subprocess.run(["curl", "-sL", "--fail", "--remove-on-error", "--parallel", "--parallel-max", "4", "--max-time", "45",
                                "--retry", "2", "--connect-timeout", "15", "-w", "%{http_code} %{filename_effective}\n", "-K", cfg],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            out = r.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout or ""
            out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
        codes = collections.Counter()
        for line in out.splitlines():
            code, _, fn = line.partition(" ")
            codes[code] += 1
            if code == "200" and fn.endswith(".part") and os.path.exists(fn):
                os.replace(fn, fn[:-5])
                lv.have.add(int(os.path.basename(fn)[:-9]))
        ok = codes.get("200", 0)
        if rnd <= 3 or ok < len(batch) / 2:
            c.log(f"fetch round {rnd}: {dict(codes)} ({len(missing) - ok} still missing)")
        if ok < len(batch) / 2:                  # refused: a fresh address and a breather
            lv.refresh()
            time.sleep(20)
        else:
            time.sleep(1)


def L_A():
    import listen as L
    return L.A

def seek_live(pay):
    import listen as L
    from make import phrases, whisper
    from faster_whisper import WhisperModel
    vid = pay["video"]
    lv = L.Live(vid)
    with c.Step("live address"):
        if not lv.refresh() or lv.status != "is_live":
            return False
        head = lv.read_head()
        if head is None:
            return False
        lv.head = head
    with c.Step("audio from the start"):
        gentle_fetch(lv, head)
        lv.seg = lv.measure_seg() or 5.0
    got = len([n for n in range(0, head + 1) if n in lv.have])
    heard_s = got * lv.seg
    c.log(f"{got} of {head + 1} pieces, piece {lv.seg:.1f}s")
    if got < 0.8 * (head + 1):
        c.report("seek_none", reason=f"YouTube only let me download {round(100 * got / (head + 1))}% of the stream so far, so I can't be sure. "
                 "I'll try again.", live=True, heard_s=heard_s, info={"title": lv.title, "channel": lv.channel})
        return True
    # a fast rough transcript of everything (names will be off: the brain matches on meaning)
    rough = WhisperModel("base.en" if heard_s > 2400 else "small.en", device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    words = []
    with c.Step("rough transcript"):
        for s0 in range(0, head + 1, BLOCK):
            s1 = min(head, s0 + BLOCK - 1)
            wav = os.path.join(WORK, "block.wav")
            if not lv.audio(s0, s1, wav):
                continue
            segs, _ = rough.transcribe(wav, language="en", beam_size=1, vad_filter=True, condition_on_previous_text=False)
            for sg in segs:
                ws = sg.text.split()
                for i, w in enumerate(ws):
                    words.append((s0 * lv.seg + sg.start + (sg.end - sg.start) * i / max(1, len(ws)), w))
    info = {"title": lv.title, "channel": lv.channel, "channel_id": None, "duration": None}
    if len(words) < 50:
        c.report("seek_none", reason="almost nothing could be heard so far", live=True, heard_s=heard_s, info=info)
        return True
    system = system_prompt(pay)
    user = ask_head(pay, lv.title, lv.channel, True) + (f"Heard so far: {c.hms(heard_s)} of the stream.\n\nTranscript (a rough machine "
                                                         "transcript: names and Nigerian words are often misheard; stream time = start of each line):\n") + c.transcript(words)
    with c.Step("find it"):
        a = find(system, user, check_find(words, 0, heard_s, 0.6), get_photo(pay))
    if not a["found"]:
        c.report("seek_none", reason=a["reason"], live=True, heard_s=heard_s, info=info)
        return True
    # hear the found part again with the big model, then pick its exact phrases
    s, e = c.secs(a["start"]), c.secs(a["end"])
    p0, p1 = max(0, int((s - MARGIN_S) / lv.seg)), min(head, int(math.ceil((e + MARGIN_S) / lv.seg)))
    wav = os.path.join(WORK, "part.wav")
    fine = []
    with c.Step("hear it clearly"):
        if lv.audio(p0, p1, wav):
            segs, _ = whisper().transcribe(wav, language="en", word_timestamps=True, beam_size=5, vad_filter=True,
                                           condition_on_previous_text=False, initial_prompt=", ".join(filter(None, [lv.channel, a["speaker"]])))
            for sg in segs:
                for w in sg.words or []:
                    if w.word.strip():
                        fine.append({"text": w.word.strip(), "start": round(p0 * lv.seg + w.start, 2), "end": round(p0 * lv.seg + w.end, 2), "p": round(w.probability, 3)})
    if len(fine) < 30:
        c.report("seek_none", reason="the part was found but its audio could not be heard clearly", live=True, heard_s=heard_s, info=info)
        return True
    ph = phrases(fine)
    user2 = (ask_head(pay, lv.title, lv.channel, True) + f"It was found here: {a['why']} (speaker: {a['speaker']}).\n\n"
             "Now the same part heard clearly. Choose the exact phrases of the clip (from, to, hook_phrase are the P numbers), "
             "the hook quote word for word from these phrases, the headline, why and the speaker.\n\n"
             + "\n".join(f"P{q['id']} [{c.hms(q['start'])}] {q['text']}" for q in ph))

    def check2(b):
        if not (0 <= b["from"] <= b["hook_phrase"] <= b["to"] < len(ph)):
            return [f"ids must satisfy from <= hook_phrase <= to, within 0-{len(ph) - 1}"]
        bad = []
        span = ph[b["to"]]["end"] - ph[b["from"]]["start"]
        if not 20 <= span <= 180:
            bad.append(f"the clip is {span:.0f} s; it needs 20-180 s")
        if c.quote_score([(w["start"], w["text"]) for w in fine], b["hook_quote"]) < 0.8:
            bad.append("the hook quote is not word for word in the phrases")
        return bad
    with c.Step("exact phrases"):
        b = c.brain(system, user2, EXACT_SCHEMA, check=check2, label="seek exact")
    a0, b0 = ph[b["from"]]["start"] - 1.0, ph[b["to"]]["end"] + 2.0
    hook_t = ph[b["hook_phrase"]]["start"]
    sq_from = max(0, int(a0 / lv.seg) - int(25 / lv.seg))
    sq_to = min(head, int(math.ceil(b0 / lv.seg)) + int(25 / lv.seg))
    moment = {"start_s": a0, "end_s": b0, "hook_s": hook_t, "hook_quote": b["hook_quote"], "headline": b["headline"], "why": b["why"],
              "speaker": b["speaker"], "score": 10, "format": "short", "asked": pay["ask"],
              "live": {"seg": lv.seg, "sq_from": sq_from, "sq_to": sq_to}, "info": info}
    r = c.api("/runner/moment", {"video": vid, "moment": moment})
    mid = r.get("id")
    if not mid:
        raise RuntimeError("the bot gave no id for the moment")
    bite = os.path.join(WORK, f"bite_{mid}.ogg")
    q0, q1 = int(max(0, hook_t - 4) / lv.seg), int((hook_t + 17) / lv.seg)
    lv.audio(q0, q1, bite, fmt=("-ss", f"{max(0.0, hook_t - 4 - q0 * lv.seg):.2f}", "-t", "20", "-c:a", "libopus", "-b:a", "48k"))
    cap = (f"📌 <b>You asked:</b> {c.esc(pay.get('request') or pay['ask'])}\n\n🔥 <b>{c.esc(b['headline'])}</b>\n<i>“{c.esc(b['hook_quote'])}”</i>\n\n"
           f"{c.esc(b['why'])}\n\n{c.esc(lv.channel)} · live, {c.hms(hook_t)} in · {c.esc(b['speaker'])}\n🎧 The line is in this sound bite.")[:1024]
    kb = {"inline_keyboard": [[{"text": "🎬 Make it now", "callback_data": f"mk:{mid}"}, {"text": "✖ Skip", "callback_data": f"sk:{mid}"}]]}
    if os.path.exists(bite):
        with open(bite, "rb") as f:
            msg = c.tg("sendVoice", files={"voice": f}, chat_id=c.TG_CHAT, caption=cap, parse_mode="HTML", reply_markup=kb)
    else:
        msg = c.tg("sendMessage", chat_id=c.TG_CHAT, text=cap, parse_mode="HTML", reply_markup=kb)
    c.report("seek_found", moment=mid, message_id=msg["message_id"], usage=c.USAGE)
    return True


def main():
    pay = c.job()
    c.report("progress", note="started")
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(os.path.join(os.path.abspath("live"), "a"), exist_ok=True)
    try:
        # YouTube's plain info lookup fails on many live streams ("No video formats found", 8 Dec 2026): try the stream
        # the listener's way first; only a video that isn't live goes through the info lookup
        try:
            if seek_live(pay):
                return
        except c.PlanLimit:
            raise
        except Exception as e:  # noqa: BLE001
            if "login refused" in str(e):
                raise
            c.log(f"not as a live ({type(e).__name__})")
        with c.Step("youtube info"):
            m = c.meta(pay["video"])
        if m.get("live_status") == "is_upcoming":
            c.report("seek_none", reason="the stream hasn't started yet", live=True, heard_s=0)
            return
        seek_vod(pay, m)
    except c.PlanLimit as e:
        c.limit_wait(e)


if __name__ == "__main__":
    c.guarded(main)
