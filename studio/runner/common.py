"""Shared helpers for the studio's cloud jobs (GitHub Actions, public repo).

Public logs: only step names and times are printed. Titles, links, quotes, errors with details go to the bot
(the Worker), never to stdout. Everything secret comes from the environment (GitHub secrets).
"""
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

WORKER = (os.environ.get("WORKER_URL") or "").rstrip("/")
SECRET = os.environ.get("RUNNER_SECRET", "")
JOB = os.environ.get("JOB_ID", "")
TG_TOKEN = os.environ.get("TG_BOT_TOKEN", "")
TG_CHAT = os.environ.get("TG_CHAT_ID", "")
COOKIES = os.environ.get("COOKIES_FILE", "")
PLAYBOOK = os.environ.get("PLAYBOOK_DIR") or os.path.join(os.path.dirname(__file__), "..", "..", "playbook")
SONNET = os.environ.get("BRAIN_MODEL", "claude-sonnet-5-5")
UA = "portion-studio-runner/1.0"          # Cloudflare refuses Python's default user agent (error 1010)
T0 = time.time()
STEPS = []                                 # (name, seconds, ok) for the bot's timing line


def log(msg):
    """Public log line: step names and times only."""
    print(f"{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m {msg}", flush=True)


class Step:
    """with Step("whisper"): ...  times the block and records it (shown to the editor in the details line)."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        log(f"start {self.name}")
        return self

    def __exit__(self, et, ev, tb):
        s = round(time.time() - self.t, 1)
        STEPS.append({"step": self.name, "s": s, "ok": et is None})
        log(f"{'done' if et is None else 'FAILED'} {self.name} {s:.0f}s")
        return False


# ---------- the bot ----------

def api(path, data=None, timeout=30, tries=3):
    """GET (data None) or POST JSON to the Worker. Returns its JSON or {} (a report must never stop the job)."""
    if not WORKER:
        return {}
    for i in range(tries):
        try:
            req = urllib.request.Request(WORKER + path, method="GET" if data is None else "POST",
                                         data=None if data is None else json.dumps(data, ensure_ascii=False).encode(),
                                         headers={"authorization": "Bearer " + SECRET, "content-type": "application/json",
                                                  "user-agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                log(f"bot call failed ({type(e).__name__})")
            time.sleep(2 + 3 * i)
    return {}


LOCAL = os.environ.get("JOB_FILE")         # tests on a laptop: payload from a file, reports appended to <file>.reports.jsonl


def job():
    """This job's payload from the bot (the GitHub inputs carry only the job id, so nothing private is in the logs)."""
    if LOCAL:
        return json.load(open(LOCAL, encoding="utf-8"))
    j = api(f"/runner/job/{JOB}")
    if not j.get("payload"):
        log("no job payload from the bot")
        sys.exit(1)
    return j["payload"]


def report(stage, **data):
    body = {"job": JOB, "stage": stage, "run_id": os.environ.get("GITHUB_RUN_ID", "local"), "steps": STEPS, **data}
    if LOCAL:
        with open(LOCAL + ".reports.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(body, ensure_ascii=False) + "\n")
        return {}
    return api("/runner/report", body)


class Final(RuntimeError):
    """A failure another try on a fresh machine cannot fix (the moment isn't in the video, ...): the bot doesn't retry."""


def guarded(main):
    """Run main(); any crash goes to the bot with its traceback (private), the public log says only 'failed'.
    The reason is kept whole enough to act on (25 Dec 2026: a cut plan failed its checks twice and which check
    it was got lost): the step that was running, then the error's own words."""
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        step = next((x["step"] for x in reversed(STEPS) if not x["ok"]), "")
        kind = "" if isinstance(e, Final) else f"{type(e).__name__}: "
        report("failed", reason=f"{kind}{str(e)[:900]}", step=step, final=isinstance(e, Final), detail=traceback.format_exc()[-3000:])
        log("job failed (details sent to the bot)")
        sys.exit(1)


# ---------- Telegram (files go straight from here to the editor's chat: never stored as run artifacts) ----------

def tg(method, files=None, **params):
    import requests
    for k, v in list(params.items()):
        if isinstance(v, (dict, list)):
            params[k] = json.dumps(v, ensure_ascii=False)
    for i in range(4):
        try:
            r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/{method}", data=params, files=files, timeout=600)
            j = r.json()
            if j.get("ok"):
                return j["result"]
            if j.get("error_code") == 429:
                time.sleep(int((j.get("parameters") or {}).get("retry_after", 5)) + 1)
                continue
            raise RuntimeError(f"telegram {method}: {j.get('description')}")
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(5 * (i + 1))
        finally:
            for f in (files or {}).values():
                try:
                    f.seek(0)
                except Exception:  # noqa: BLE001
                    pass
    raise RuntimeError(f"telegram {method}: no answer")


def esc(s):
    return (str(s or "")).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------- YouTube (the studio's own login) ----------

def ytdlp(args, timeout=240):
    """yt-dlp with a private copy of the login (yt-dlp writes cookies back on exit: never into the saved file)."""
    ck = []
    if COOKIES and os.path.exists(COOKIES):
        tmp = os.path.join(tempfile.gettempdir(), f"ck_{os.getpid()}_{time.time_ns()}.txt")
        shutil.copy(COOKIES, tmp)
        ck = ["--cookies", tmp]
    cmd = ["yt-dlp", *ck, "--js-runtimes", "node", "--socket-timeout", "30", "--no-warnings", "--no-progress", *args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timed out"
    finally:
        if ck:
            try:
                os.remove(ck[1])
            except OSError:
                pass


BOT_WALL = re.compile(r"not a bot|Sign in to confirm|page needs to be reloaded|cookies are no longer valid", re.I)


def meta(video, tries=3):
    """yt-dlp -J for one video (title, channel, duration, views, heatmap, live status, captions list)."""
    err = ""
    for i in range(tries):
        rc, out, err = ytdlp(["-J", "--skip-download", "--", video], timeout=180)
        if rc == 0 and out.strip():
            return json.loads(out)
        if BOT_WALL.search(err):
            raise RuntimeError("youtube login refused (bot check): " + err.strip()[-200:])
        time.sleep(10 * (i + 1))
    raise RuntimeError("youtube metadata failed: " + err.strip()[-300:])


def captions(video, folder):
    """YouTube's auto captions (json3, original language track first). Returns the file path or None."""
    os.makedirs(folder, exist_ok=True)
    for langs, flag in (("en-orig", "--write-auto-subs"), ("en", "--write-auto-subs"), ("en.*", "--write-subs")):
        ytdlp(["--skip-download", flag, "--sub-langs", langs, "--sub-format", "json3",
               "-o", os.path.join(folder, "yt_captions_" + video), "--", video], timeout=180)
        got = sorted(f for f in os.listdir(folder) if f.startswith("yt_captions_" + video) and f.endswith(".json3"))
        if got:
            return os.path.join(folder, got[0])
        time.sleep(4)
    return None


def caption_words(path, keep_marks=False):
    """[(t, word)] from a json3 file. keep_marks keeps [Applause]/[Laughter] (hints for the brain)."""
    out = []
    for e in json.load(open(path, encoding="utf-8")).get("events", []):
        t0 = e.get("tStartMs", 0) / 1000
        for s in e.get("segs", []) or []:
            w = re.sub(r"^>>\s*", "", (s.get("utf8") or "").strip())
            if not w or w == "\n" or w == ">>":
                continue
            if re.fullmatch(r"\[.*\]", w) and not keep_marks:
                continue
            out.append((t0 + s.get("tOffsetMs", 0) / 1000, w))
    out.sort()
    return out


def hms(s):
    s = int(max(0, s))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def secs(t):
    p = [float(x) for x in str(t).strip().split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(p)))


def transcript(words, every=15):
    lines, cur, start = [], [], None
    for t, w in words:
        if start is None:
            start = t
        if t - start >= every and cur:
            lines.append(f"[{hms(start)}] " + " ".join(cur))
            cur, start = [], t
        cur.append(w)
    if cur:
        lines.append(f"[{hms(start)}] " + " ".join(cur))
    return "\n".join(lines)


def norm(s):
    return [w for w in re.sub(r"[^\w' ]", " ", str(s).lower()).split() if w]


def quote_score(words, quote, around=None, window=150):
    """Best match (0-1) of a quote among the words, within +-window s of `around` (None = anywhere)."""
    q = norm(quote)
    if not q:
        return 0.0
    near = [w for t, w in words if around is None or abs(t - around) <= window]
    toks = norm(" ".join(near))
    best = 0.0
    step = max(1, len(q) // 4)
    for i in range(0, max(1, len(toks) - len(q) + 1), 1 if len(toks) < 6000 else step):
        best = max(best, difflib.SequenceMatcher(None, q, toks[i:i + len(q)], autojunk=False).ratio())
        if best > 0.97:
            break
    return round(best, 3)


def find_quote(words, quote, near=None):
    """Where a quote sits among timed words [(t, word)]: (score 0-1, the time of its first word).
    Of equally good places, the one nearest `near` seconds (None = the first)."""
    q = norm(quote)
    toks = [(t, n) for t, w in words for n in norm(w)]
    if not q or len(toks) < len(q):
        return 0.0, 0.0
    seq = [n for _, n in toks]
    last = len(seq) - len(q)
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(q)

    def ratio(i):
        sm.set_seq1(seq[i:i + len(q)])
        return sm.ratio()
    step = max(1, len(q) // 3) if len(seq) > 3000 else 1
    coarse = sorted(((ratio(i), i) for i in range(0, last + 1, step)), reverse=True)[:6]
    fine = {}
    for _, i in coarse:
        for k in range(max(0, i - step), min(last, i + step) + 1):
            if k not in fine:
                fine[k] = ratio(k)
    top = max(fine.values())
    good = [k for k, r in fine.items() if r >= top - 0.02]
    k = min(good, key=lambda k: abs(toks[k][0] - near)) if near is not None else min(good)
    return round(fine[k], 3), toks[k][0]


# ---------- the brain: Sonnet on the editor's own plan, only through the Claude Code CLI ----------

LIMIT = re.compile(r"usage limit|limit reached|rate.?limit|out of (extra )?usage|5-hour limit|weekly limit", re.I)


class PlanLimit(Exception):
    def __init__(self, resets_at, msg):
        super().__init__(msg)
        self.resets_at = resets_at


def prompt(name):
    """A prompt from the private playbook repo (checked out next to the code at run time)."""
    return open(os.path.join(PLAYBOOK, "prompts", name + ".md"), encoding="utf-8").read()


def playbook_file(rel, default=None):
    p = os.path.join(PLAYBOOK, rel)
    if not os.path.exists(p):
        return default
    return json.load(open(p, encoding="utf-8")) if p.endswith(".json") else open(p, encoding="utf-8").read()


def special_event(title):
    """The special service a sermon or live belongs to (playbook events.json: name, theme, tags), or None."""
    for e in (playbook_file("events.json", {}) or {}).get("events", []):
        if title and re.search(e["match"], title, re.I):
            return e
    return None


def event_line(ev):
    """The brief's line for a special service (empty list for a regular one)."""
    if not ev:
        return []
    theme = f", theme \"{ev['theme']}\"" if ev.get("theme") else ""
    return [f"Special service: {ev['name']}{theme} (hashtags {' '.join(ev.get('tags') or [])})"]


USAGE = {"calls": 0, "five_hour": None, "seven_day": None, "resets_at": None}


def claude(system, user, schema, model=None, tools="", timeout=900, max_turns=4, label="brain"):
    """One narrow question, a strict JSON answer. Returns the parsed object.
    No tools (unless `tools`, e.g. "Read" for looking at pictures), our system prompt, nothing saved, run from an
    empty folder so no settings or hooks apply. Raises PlanLimit when the plan refuses (the bot waits for the reset)."""
    model = model or SONNET
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, "system.txt")
        open(sp, "w", encoding="utf-8").write(system)
        cmd = [os.environ.get("CLAUDE_BIN") or "claude", "-p", "--model", model, "--tools", tools, "--system-prompt-file", sp,
               "--json-schema", json.dumps(schema), "--output-format", "stream-json", "--verbose",
               "--no-session-persistence", "--setting-sources", "project", "--max-turns", str(max_turns)]
        if tools:
            cmd += ["--allowedTools", tools]
        t = time.time()
        try:
            r = subprocess.run(cmd, input=user, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               cwd=os.environ.get("BRAIN_CWD") or d, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"{label}: no answer in {timeout} s")
    events = []
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    USAGE["calls"] += 1
    for e in events:
        if e.get("type") == "rate_limit_event" and e.get("rate_limit_info"):
            info = e["rate_limit_info"]
            win = info.get("unifiedWindows") or {}
            USAGE["five_hour"] = (win.get("five_hour") or {}).get("utilization", USAGE["five_hour"])
            USAGE["seven_day"] = (win.get("seven_day") or {}).get("utilization", USAGE["seven_day"])
            USAGE["resets_at"] = (win.get("five_hour") or {}).get("resetsAt") or info.get("resetsAt")
            if info.get("status") not in (None, "allowed", "allowed_warning"):
                raise PlanLimit(info.get("resetsAt") or USAGE["resets_at"], f"plan refused: {info.get('status')}")
    res = next((e for e in reversed(events) if e.get("type") == "result"), {})
    txt = res.get("result") or ""
    if res.get("is_error") and LIMIT.search(txt + r.stderr):
        raise PlanLimit(USAGE["resets_at"], txt[:200])
    so = res.get("structured_output")
    if so is None and txt:
        try:
            so = json.loads(txt[txt.find("{"):txt.rfind("}") + 1])
        except ValueError:
            so = None
    if so is None:
        raise RuntimeError(f"{label}: no usable answer (exit {r.returncode}): {(txt or r.stderr)[-400:]}")
    log(f"{label} answered in {time.time() - t:.0f}s")
    return so


def brain(system, user, schema, check=None, label="brain", lenient=False, **kw):
    """claude() + a code check. A failed check goes back once with the reasons; a second failure raises, or with
    lenient=True returns the answer anyway (the caller drops the items that fail, e.g. one bad proposal of eight)."""
    ans = claude(system, user, schema, label=label, **kw)
    if not check:
        return ans
    problems = check(ans)
    if not problems:
        return ans
    log(f"{label}: {len(problems)} check(s) failed, asking again")
    ans = claude(system, user + "\n\nYour previous answer failed these checks. Fix every one and answer again in full:\n- "
                 + "\n- ".join(problems) + "\n\nPrevious answer:\n" + json.dumps(ans, ensure_ascii=False)[:6000],
                 schema, label=label + " (retry)", **kw)
    problems = check(ans)
    if problems and not lenient:
        raise RuntimeError(f"{label}: checks failed twice: " + "; ".join(problems)[:600])
    if problems:
        log(f"{label}: {len(problems)} item(s) still fail; they are dropped")
    return ans


def limit_wait(e):
    """The plan refused: tell the bot (it re-runs this job after the reset) and stop cleanly."""
    report("limit", resets_at=e.resets_at, reason=str(e)[:200], usage=USAGE)
    log("plan limit reached: the bot will re-run this job after the reset")
    sys.exit(0)


def scrub(text):
    """Nothing personal goes to the model: the editor's name (listed in the private playbook) becomes "the editor"."""
    text = text or ""
    for name in playbook_file("private_names.json", []) or []:
        text = re.sub(re.escape(name) + r"('s)?", lambda m: "the editor" + ("'s" if m.group(1) else ""), text)
    return text
