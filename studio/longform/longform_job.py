"""Long-form job: one sermon section -> a finished YouTube long-form video, its chapters and three thumbnails, in the editor's Telegram.

Started by .github/workflows/longform.yml with only a job id (nothing private in the public run list). The payload comes from
the bot (GET {WORKER_URL}/runner/job/{id}, the same protocol as studio.yml) or, for tests, from the file JOB_FILE:

  {"kind": "longform", "name": "private_relationship",
   "source": {"video_id": "abc123", "start": 2250, "end": 3000}        # or {"file": "<path to a ready section>"} in tests
   "spec": { ...longform.json entry without "source": hook, ranges, title, label, label_small, cold_open_label, chapters,
             prompts, delogo, blessing, vocabulary, keep... },        # section seconds, written by the cut-plan step
   "thumb": {"face_s": 30, "inset_s": 300, "text": "Line one|Line *two*", "stack": null, "delogo": [x, y, w, h],
                       "photo": "<path or https URL of a sharp official photo of the speaker>"},
   "final_words": "<path>"}                                           # tests only: proofread words to use instead of Sonnet's

Steps (each timed): section -> cut -> Whisper on the cut -> proofread (Sonnet, one narrow question per chunk, checked in code)
-> render -> thumbnails -> review copy -> delivery. Public logs print step names and times only; everything else goes to the bot.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "jobs"))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "cl", "projects", "portion_media", "tools"))
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "cl", "core")))
from common import claude, log as _log, telegram  # noqa: E402

WORKER = (os.environ.get("WORKER_URL") or "").rstrip("/")
SECRET = os.environ.get("RUNNER_SECRET", "")
JOB = os.environ.get("JOB_ID", "")
LOCAL = os.environ.get("JOB_FILE")
UA = "portion-studio-runner/1.0"
T0 = time.time()
STEPS = []


def log(m):
    _log(f"+{(time.time() - T0) / 60:.1f}m {m}")


class Step:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        log("start " + self.name)

    def __exit__(self, et, ev, tb):
        s = round(time.time() - self.t, 1)
        STEPS.append({"step": self.name, "s": s, "ok": et is None})
        log(f"{'done' if et is None else 'FAILED'} {self.name} {s:.0f}s")
        return False


def api(path, data=None):
    if not WORKER:
        return {}
    req = urllib.request.Request(WORKER + path, method="GET" if data is None else "POST",
                                 data=None if data is None else json.dumps(data, ensure_ascii=False).encode(),
                                 headers={"authorization": "Bearer " + SECRET, "content-type": "application/json", "user-agent": UA})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=30).read() or b"{}")
    except Exception as e:  # noqa: BLE001
        log(f"bot call failed ({type(e).__name__})")
        return {}


def report(stage, **data):
    body = {"job": JOB, "stage": stage, "kind": "longform", "run_id": os.environ.get("GITHUB_RUN_ID", "local"), "steps": STEPS, **data}
    if LOCAL:
        open(LOCAL + ".reports.jsonl", "a", encoding="utf-8").write(json.dumps(body, ensure_ascii=False) + "\n")
        return
    api("/runner/report", body)


def payload():
    if LOCAL:
        return json.load(open(LOCAL, encoding="utf-8"))
    p = api(f"/runner/job/{JOB}").get("payload")
    if not p:
        log("no job payload from the bot")
        sys.exit(1)
    return p


def sh(cmd, **kw):
    r = subprocess.run(cmd, **kw)
    if r.returncode:
        raise RuntimeError(f"{os.path.basename(str(cmd[1] if len(cmd) > 1 else cmd[0]))} failed (exit {r.returncode})")


# ---------- proofread ----------

def json_list(text):
    """The first JSON list in an answer, wherever it sits (the model may add a sentence before or after it)."""
    dec = json.JSONDecoder()
    for m in re.finditer(r"\[", text):
        try:
            val, _ = dec.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(val, list):
            return val
    raise ValueError("no JSON list in the answer")


def proofread(words, vocab, chunk=450):
    """Sonnet reads the Whisper words in chunks and returns only the words that are clearly wrong (names, scripture, mishearings).
    Code checks: indices exist, a word becomes one token of at most 24 characters (or nothing), no more than 8% of a chunk changes."""
    fixed = [dict(w) for w in words]
    changes = 0
    for a in range(0, len(words), chunk):
        part = words[a:a + chunk]
        text = " ".join(f"{a + i}:{w['text']}" for i, w in enumerate(part))
        q = ("These are the words of a sermon, each with its number, from speech recognition (Nigerian English, some Yoruba and Pidgin). "
             f"Names and terms that may appear: {vocab or '(none given)'}.\n"
             "Return ONLY a JSON list of corrections for words that are clearly wrong: [{\"i\": number, \"text\": \"the right word\"}]. "
             "Fix mis-heard names, scripture book names, and plain mishearings. Keep the speaker's own grammar, dialect and Pidgin as spoken: do not "
             "polish. Each correction replaces one numbered word. A name heard as several words: put the whole name on "
             "the first word and give the other words an empty text (\"\"). If nothing is clearly wrong, return [].\n\n" + text)
        fixes = None
        for attempt in range(3):                                     # a busy plan answers "refused": wait and ask again
            try:
                fixes = json_list(claude(q, model="sonnet", max_turns=1, timeout=300))
                break
            except Exception as e:  # noqa: BLE001
                log(f"proofread chunk {a // chunk + 1}: try {attempt + 1} failed ({type(e).__name__}: {str(e)[:100]})")
                time.sleep(20 * (attempt + 1))
        if fixes is None:
            continue
        ok = [f for f in fixes if isinstance(f, dict) and isinstance(f.get("i"), int) and a <= f["i"] < a + len(part)
              and isinstance(f.get("text"), str) and len(f["text"]) <= 24 and " " not in f["text"].strip()]
        if len(ok) > 0.08 * len(part):
            log(f"proofread chunk {a // chunk + 1}: too many changes, dropped")
            continue
        for f in ok:
            w = fixed[f["i"]]
            lead = re.match(r"^\W*", w["text"]).group(0)
            tail = re.search(r"\W*$", w["text"]).group(0)
            new = f["text"].strip(".,?!:;\"'")
            w["text"] = (lead + new + tail) if new else ""
            changes += 1
    return [w for w in fixed if w["text"]], changes             # an emptied word is dropped; the others keep their own times


# ---------- the job ----------

def main():
    p = payload()
    name = p["name"]
    work = tempfile.mkdtemp(prefix="lf_")
    sermon = os.path.join(work, "sermon")
    os.makedirs(os.path.join(sermon, "work", "sections"), exist_ok=True)
    os.makedirs(os.path.join(sermon, "clips"), exist_ok=True)
    import shutil
    for f in os.listdir(os.path.join(HERE, "tools")):                 # the tools sit beside brand/ and core/, as on the laptop
        shutil.copy2(os.path.join(HERE, "tools", f), TOOLS)
    report("started")
    sec = os.path.join(sermon, "work", "sections", "section.mp4")

    with Step("section"):
        src = p["source"]
        if src.get("file"):
            shutil.copy2(src["file"], sec)
        else:
            ck = os.environ.get("COOKIES_FILE", "")
            if not ck and os.environ.get("YT_COOKIES"):
                ck = os.path.join(work, "cookies.txt")
                open(ck, "w", newline="\n").write(os.environ["YT_COOKIES"].rstrip("\n") + "\n")
            cmd = ["yt-dlp", "--js-runtimes", "node", "-f", "bv*[height<=1080]+ba/b[height<=1080]", "--merge-output-format", "mp4",
                   "--download-sections", f"*{src['start']}-{src['end']}", "--force-keyframes-at-cuts", "-o", sec,
                   f"https://www.youtube.com/watch?v={src['video_id']}"]
            if ck:
                cmd[1:1] = ["--cookies", ck]
            sh(cmd)

    spec = dict(p["spec"])
    spec["source"] = "work/sections/section.mp4"
    json.dump({name: spec}, open(os.path.join(sermon, "longform.json"), "w", encoding="utf-8"), indent=1)
    py = sys.executable
    lg = os.path.join(TOOLS, "longform_gist.py")
    with Step("cut"):
        sh([py, lg, "cut", sermon, name])
    with Step("whisper"):
        sh([py, lg, "words", sermon, name])
    pass2 = os.path.join(sermon, "work", f"{name}.lf.pass2.json")
    final = os.path.join(sermon, "work", f"{name}.lf.final.json")
    d = json.load(open(pass2, encoding="utf-8"))
    changes = 0
    with Step("proofread"):
        if p.get("final_words"):
            shutil.copy2(p["final_words"], final)
        else:
            d["words"], changes = proofread(d["words"], spec.get("vocabulary", ""))
            json.dump(d, open(final, "w", encoding="utf-8"), ensure_ascii=False)
    with Step("render"):
        sh([py, lg, "render", sermon, name])
    mp4 = os.path.join(sermon, "clips", f"{name}_longform.mp4")

    thumbs = []
    t = p.get("thumb")
    with Step("thumbnails"):
        if t:
            env = dict(os.environ)
            if t.get("delogo"):
                env["THUMB_DELOGO"] = ",".join(str(int(v)) for v in t["delogo"])
            if t.get("photo"):                                          # a sharp official photo of the speaker: the cut-out comes from it
                ph = t["photo"]
                if ph.startswith("http"):
                    local = os.path.join(work, "speaker.jpg")
                    req = urllib.request.Request(ph, headers={"User-Agent": UA})
                    open(local, "wb").write(urllib.request.urlopen(req, timeout=60).read())
                    ph = local
                env["THUMB_PHOTO"] = ph
            cmd = [py, os.path.join(TOOLS, "thumbnail.py"), sec, str(t["face_s"]), str(t["inset_s"]), t["text"], os.path.join(sermon, "clips", name)]
            if t.get("stack"):
                cmd.append(t["stack"])
            sh(cmd, env=env)
            thumbs = [os.path.join(sermon, "clips", f"{name}_thumb_{k}.jpg") for k in "ABC"]

    with Step("review copy"):                                          # Telegram's bot limit is 50 MB: a 640-wide copy for watching
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4], capture_output=True, text=True).stdout)
        vb = max(150, int((46 * 8 * 1000 / dur) - 64))                 # kbit/s so the whole file stays under ~46 MB
        review = os.path.join(sermon, "clips", f"{name}_review.mp4")
        sh(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vf", "scale=854:-2", "-c:v", "libx264", "-preset", "veryfast", "-b:v", f"{vb}k", "-maxrate", f"{vb}k",
            "-bufsize", f"{vb * 2}k", "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", review])

    chapters = open(os.path.join(sermon, "clips", f"{name}_chapters.txt"), encoding="utf-8").read()
    sent = {"review": False, "full": False}
    with Step("delivery"):
        title = spec.get("title", name)
        # message ids (not just "sent"): the bot copies these messages into the content bank once the video is approved
        sent["review"] = telegram("", file_path=review, caption=f"Long-form ready to review: {title}\n\nChapters:\n{chapters}"[:1000], as_="video")
        thumb_msgs = [m for m in (telegram("", file_path=th, caption=f"Cover {os.path.basename(th)[-5:-4]}", as_="photo") for th in thumbs) if m]
        if os.environ.get("TG_API_ID") and os.environ.get("TG_API_HASH"):
            r = subprocess.run([py, os.path.join(HERE, "tg_upload.py"), mp4, f"{title} (full size, for YouTube)"], capture_output=True, text=True)
            m = re.search(r"message_id (\d+)", r.stdout or "")
            sent["full"] = int(m.group(1)) if r.returncode == 0 and m else False
    size = round(os.path.getsize(mp4) / 1e6, 1)
    report("done", name=name, duration_s=round(dur, 1), size_mb=size, proofread_changes=changes, sent=sent, chapters=chapters, thumb_msgs=thumb_msgs,
           full_file="sent in Telegram" if sent["full"] else f"{size} MB, kept on the runner only: set TG_API_ID and TG_API_HASH for the full file")
    log("job done")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        report("failed", reason=f"{type(e).__name__}: {str(e)[:300]}", detail=traceback.format_exc()[-3000:])
        log("job failed (details sent to the bot)")
        sys.exit(1)
