"""Shared helpers for the cloud jobs (traction snapshot, weekly report, algorithm watch, long-form hand-off).

Everything here is plain standard library, so a job starts in seconds.

Environment (all optional; a missing one only switches that feature off):
  DATA_DIR            checkout of the private data repo; jobs write under DATA_DIR/traction, DATA_DIR/algorithm_watch ...
  TG_BOT_TOKEN, TG_CHAT_ID  the studio bot's token and the editor's chat (same names as studio.yml; TELEGRAM_* also accepted)
  WORKER_URL, RUNNER_SECRET  the studio bot's small "job result" call (see jobs/README.md)
  CLAUDE_CODE_OAUTH_TOKEN  the editor's plan sign-in key, used only through the Claude Code CLI
"""
import datetime as dt
import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.request

WAT = dt.timezone(dt.timedelta(hours=1))


def now_wat():
    return dt.datetime.now(WAT)


def data_dir(sub):
    base = os.environ.get("DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "_local_data")
    p = os.path.join(base, sub)
    os.makedirs(p, exist_ok=True)
    return p


def log(*a):
    """Public run logs: step names, counts and times only. Never titles, links or ids."""
    print(*a, flush=True)


def _post(url, data, headers, timeout=60):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"


def telegram(text, file_path=None, caption=None, as_="document"):
    """Direct message to the editor through the studio bot. Returns True when Telegram accepted it."""
    tok = os.environ.get("TG_BOT_TOKEN") or os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TG_CHAT_ID") or os.environ.get("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        log("telegram: not configured (no token or chat id), message not sent")
        return False
    base = f"https://api.telegram.org/bot{tok}"
    if file_path:
        field, method = {"video": ("video", "sendVideo"), "photo": ("photo", "sendPhoto")}.get(as_, ("document", "sendDocument"))
        extra = ["-F", "supports_streaming=true"] if as_ == "video" else []
        out = subprocess.run(["curl", "-sS", "-m", "300", "-F", f"chat_id={chat}", "-F", f"{field}=@{file_path}", *extra,
                              "--form-string", f"caption={(caption or text)[:1000]}", f"{base}/{method}"],
                             capture_output=True, text=True).stdout
    else:
        out = _post(f"{base}/sendMessage", json.dumps({"chat_id": chat, "text": text[:4000], "disable_web_page_preview": True}).encode(),
                    {"Content-Type": "application/json"})
    try:
        mid = json.loads(out)["result"]["message_id"] if '"ok":true' in out else None
    except Exception:  # noqa: BLE001
        mid = None
    log("telegram:", "sent" if mid else "FAILED " + out[:120])
    return mid or False                     # the message id (true) or False: the bot can copy the message later


def bot_job_result(kind, payload):
    """The documented hand-off to the studio bot (jobs/README.md): POST {WORKER_URL}/jobs/result, Bearer RUNNER_SECRET,
    JSON {kind, at, ...payload}. A quiet no-op until the Worker has the endpoint: the data is in the data repo anyway.
    Returns True when the Worker accepted it."""
    url, sec = (os.environ.get("WORKER_URL") or "").rstrip("/"), os.environ.get("RUNNER_SECRET")
    if not (url and sec):
        return False
    body = json.dumps({"kind": kind, "at": now_wat().strftime("%Y-%m-%d %H:%M"), **payload}, ensure_ascii=False).encode()
    out = _post(url + "/jobs/result", body, {"Content-Type": "application/json", "Authorization": "Bearer " + sec,
                                              "User-Agent": "portion-studio-runner/1.0"})   # Cloudflare refuses Python's own agent (1010)
    ok = not out.startswith("HTTP")
    log("bot hand-off:", kind, "ok" if ok else out[:60])
    return ok


def claude(prompt, model="sonnet", tools=None, max_turns=1, system=None, timeout=900):
    """One narrow question to Sonnet through the Claude Code CLI on the editor's plan. Returns the answer text.
    Raises RuntimeError with a plain reason when the plan refuses or the CLI fails."""
    cmd = ["claude", "-p", "--model", model, "--max-turns", str(max_turns), "--output-format", "json"]
    if tools:
        cmd += ["--allowedTools", ",".join(tools)]
    if system:
        cmd += ["--append-system-prompt", system]
    with tempfile.TemporaryDirectory() as td:        # an empty folder: the model sees nothing but the prompt
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=td, timeout=timeout)
    try:
        d = json.loads(r.stdout)
    except Exception:
        raise RuntimeError(f"claude failed (exit {r.returncode}): {(r.stderr or r.stdout)[-200:]}")
    if d.get("is_error"):
        raise RuntimeError("claude refused: " + str(d.get("result"))[:200])
    return d.get("result", "")
