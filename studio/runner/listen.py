"""Event mode: listen to a live service and send its hot moments while it is still on (job kind "listen").

Payload: {"video": "<id>", "part": 1, "sent": [[start_s, end_s], ...], "info": {...}, "rules": [...]}
- The live's own numbered audio pieces (the another job recorder's method: <signed address>&sq=N, the live edge from
  X-Head-Seqnum), fetched in the background from 20 minutes before the edge.
- Every 6 minutes of new audio: Whisper (stream clock) and loudness peaks measured by code. Every 30 minutes (and once
  more when the live ends or the next part takes over): one narrow question to the brain on the last 35 minutes: which
  moment is juicy? Code checks every answer (real phrases, length, not sent before). The editor asked on 5 Dec 2026 for
  juicy moments only and for fewer plan calls: at most one card per pass, score 9 or more.
- Each juicy moment goes to the editor at once: the card, a 20-second sound bite, 🎬 / ✖. 🎬 starts a make job that builds the
  clip from the live pieces (the bot passes it the piece numbers), without waiting for the service to end.
- A beat to the bot every minute (the editor's /stop arrives there). Near GitHub's 6-hour limit the next part takes over.
"""
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as c  # noqa: E402
from make import phrases, whisper, CL  # noqa: E402

D = os.path.abspath("live")
A = os.path.join(D, "a")
CHUNK_S = 360              # Whisper every 6 minutes of new audio (keeps the beat going; Whisper costs no plan)
BACK_S = 20 * 60           # start 20 minutes before the live edge
BRAIN_EVERY_S = 30 * 60    # the brain looks every 30 minutes of stream (5 Dec 2026: was every 6)
WINDOW_S = 35 * 60         # ... at the last 35 minutes, so passes overlap by 5 and nothing falls between them
HANDOVER_S = 5 * 3600 + 35 * 60
HOT_MIN = 9.0              # juicy only (5 Dec 2026: 811 cards at 7.5+ in a week, 3 made)
PER_PASS = 1               # at most one card per pass
READ_OUT = re.compile(r"\b(reading|read out|read by|reads?)\b[^.;]{0,40}\b(testimon\w*|letter|slide|message from)\b"
                      r"|\b(testimon\w*|letter)\b[^.;]{0,30}\b(read out|read by|being read)\b", re.I)

HOT_SCHEMA = {"type": "object", "required": ["moments"], "properties": {"moments": {"type": "array", "maxItems": 3, "items": {
    "type": "object", "required": ["from", "to", "hook_phrase", "hook_quote", "why", "speaker", "headline", "score"],
    "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "hook_phrase": {"type": "integer"},
                   "hook_quote": {"type": "string"}, "why": {"type": "string"}, "speaker": {"type": "string"},
                   "headline": {"type": "string"}, "score": {"type": "number"}}}}}}


def sh(cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


class Live:
    def __init__(self, vid):
        self.vid = vid
        self.url = f"https://www.youtube.com/watch?v={vid}"
        self.aurl = None
        self.status = None
        self.title = ""
        self.channel = ""
        self.head = None
        self.seg = None
        self.have = set()
        self.first = None
        self.stop = threading.Event()
        self.last_refresh = 0
        self.ended_checks = 0
        os.makedirs(A, exist_ok=True)

    def refresh(self):
        self.last_refresh = time.time()
        rc, out, err = c.ytdlp(["--live-from-start", "-f", "140/bestaudio[ext=m4a]", "--print", "INFO %(live_status)s|%(channel)s|%(title)s",
                                "--print", "urls", "--", self.vid], timeout=150)
        info = [l[5:] for l in out.splitlines() if l.startswith("INFO ")]
        if info:
            self.status, self.channel, self.title = (info[-1].split("|", 2) + ["", ""])[:3]
        urls = [l for l in out.splitlines() if l.startswith("http")]
        if urls:
            self.aurl = urls[0]
        if c.BOT_WALL.search(err):
            raise RuntimeError("youtube login refused (bot check): " + err.strip()[-200:])
        if not info and re.search(r"has ended|not currently live|Private video|unavailable", err, re.I):
            self.status = "was_live"
        return bool(urls)

    def read_head(self):
        for args in (["-I", self.aurl], ["-r", "0-0", "-o", os.devnull, "-D", "-", f"{self.aurl}&sq={self.head or 0}"]):
            try:
                r = sh(["curl", "-sL", "--max-time", "30", *args], timeout=40)
            except subprocess.TimeoutExpired:
                continue
            h = re.findall(r"(?im)^x-head-seqnum:\s*(\d+)", r.stdout)
            if h:
                return int(h[-1])
        return None

    def fetch(self, nums):
        nums = [n for n in nums if n not in self.have]
        if not nums or not self.aurl:
            return 0
        cfg = os.path.join(D, "a.cfg")
        with open(cfg, "w") as f:
            for n in nums:
                f.write(f'url = "{self.aurl}&sq={n}"\noutput = "{os.path.join(A, f"{n}.m4s.part").replace(os.sep, "/")}"\n')
        try:
            r = sh(["curl", "-sL", "--fail", "--remove-on-error", "--parallel", "--parallel-max", "8", "--max-time", "60", "--retry", "2",
                    "--connect-timeout", "20", "-w", "%{http_code} %{filename_effective}\n", "-K", cfg], timeout=600)
            out = r.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout or ""
        got = 0
        for line in out.splitlines():
            code, _, fn = line.partition(" ")
            if code == "200" and fn.endswith(".part") and os.path.exists(fn):
                os.replace(fn, fn[:-5])
                self.have.add(int(os.path.basename(fn)[:-9]))
                got += 1
            elif code in ("403", "404"):
                self.aurl_stale = True
        return got

    def measure_seg(self):
        n = max(self.have) if self.have else None
        if n is None:
            return None
        r = sh(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "a", "-show_entries", "stream=nb_read_packets,sample_rate",
                "-of", "json", os.path.join(A, f"{n}.m4s")], timeout=30)
        try:
            st = json.loads(r.stdout)["streams"][0]
            return round(int(st["nb_read_packets"]) * 1024 / int(st["sample_rate"]), 3)
        except (KeyError, IndexError, ValueError):
            return None

    def follower(self):
        """Background: keep the newest pieces coming (and the address fresh), until stop."""
        while not self.stop.is_set():
            try:
                if time.time() - self.last_refresh > 1500 or getattr(self, "aurl_stale", False):
                    self.aurl_stale = False
                    self.refresh()
                h = self.read_head()
                if h is not None:
                    self.head = h
                if self.head is not None and self.first is not None:
                    lo = max(self.first, (max(self.have) + 1) if self.have else self.first)
                    missing = [n for n in range(self.first, self.head + 1) if n not in self.have]
                    self.fetch(missing[-400:] if len(missing) > 400 else missing)
            except Exception as e:  # noqa: BLE001
                c.log(f"follower: {type(e).__name__}")
            self.stop.wait(15)

    def audio(self, s0, s1, out, fmt=("-ac", "1", "-ar", "16000")):
        """Pieces s0..s1 (inclusive) as one decoded file. Missing pieces are skipped (their words are just not heard)."""
        cat = os.path.join(D, "cat.mp4")
        with open(cat, "wb") as f:
            for n in range(s0, s1 + 1):
                p = os.path.join(A, f"{n}.m4s")
                if os.path.exists(p):
                    f.write(open(p, "rb").read())
        r = sh(["ffmpeg", "-y", "-v", "error", "-i", cat, "-af", "asetpts=PTS-STARTPTS", *fmt, out], timeout=300)
        return r.returncode == 0 and os.path.exists(out)


def loud_peaks(wav, t0, n=6):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", wav, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"], capture_output=True).stdout
    pcm = np.frombuffer(raw, np.int16).astype(np.float32)
    secs = len(pcm) // 16000
    if secs < 5:
        return []
    db = 20 * np.log10(np.sqrt((pcm[:secs * 16000].reshape(secs, 16000) ** 2).mean(axis=1)) + 1e-9)
    med = float(np.median(db))
    top = sorted(range(secs), key=lambda i: -db[i])[: n * 3]
    out = []
    for i in sorted(top):
        if db[i] > med + 7 and all(abs(i - j) > 8 for j, _ in out):
            out.append((i, round(float(db[i] - med), 1)))
    return [(t0 + i, d) for i, d in out[:n]]


def main():
    pay = c.job()
    c.report("progress", note="started")
    vid = pay["video"]
    lv = Live(vid)
    t_start = time.time()
    with c.Step("live address"):
        # a stream that is about to start ("begins in a few moments") is waited for, up to 2 hours, beating the bot
        ended = 0
        while time.time() - t_start < 7200:
            got = lv.refresh()
            if got and lv.status == "is_live":
                break
            if lv.status in ("was_live", "post_live", "not_live"):
                ended += 1
                if ended >= 2:
                    break
            ans = c.api("/runner/beat", {"video": vid, "job": c.JOB, "info": {"title": lv.title, "channel": lv.channel}, "waiting": True})
            if ans.get("stop"):
                c.report("listen_end", reason="stopped")
                return
            time.sleep(45)
    if lv.status != "is_live":
        c.report("listen_end", reason="not_live", status=lv.status)
        return
    head = lv.read_head()
    lv.head = head
    lv.fetch([head - 1])
    lv.seg = lv.measure_seg() or 5.0
    back = int(BACK_S / lv.seg)
    lv.first = max(0, head - back)
    c.log(f"piece {lv.seg:.0f}s")
    threading.Thread(target=lv.follower, daemon=True).start()
    info = {"title": lv.title, "channel": lv.channel}
    chans = (c.playbook_file("channels.json", {}) or {}).get("channels", [])
    ch = next((x for x in chans if x["name"].lower() == lv.channel.lower() or x["label"].lower() in lv.channel.lower()), None)
    sent = [tuple(x) for x in pay.get("sent") or []]
    words = []                          # stream-time words heard so far (only the last ~40 min are kept)
    done_to = lv.first                  # pieces before this one are transcribed
    brain_at = None                     # stream time of the last brain pass
    last_beat = 0
    n_sent = 0
    system = c.scrub(c.prompt("hot"))
    if pay.get("rules"):
        system += "\n\nRules learned from the editor's reviews (follow them):\n- " + "\n- ".join(pay["rules"])
    model = whisper()
    peaks_all = []                      # crowd peaks heard so far (stream time, dB)

    def hot_pass(edge_t):
        """One brain pass over the last WINDOW_S of stream; sends at most PER_PASS juicy cards."""
        nonlocal sent, n_sent, brain_at
        window = [w for w in words if w["start"] > edge_t - WINDOW_S]
        if len(window) < 80:
            return
        ph = phrases(window)
        peaks = [p for p in peaks_all if p[0] > edge_t - WINDOW_S]
        user = (f"Live: {lv.title}\nChannel: {lv.channel}\nUsual preacher on this channel: {(ch or {}).get('label', 'unknown')}"
                f"{' (other speakers are common here)' if (ch or {}).get('speaker_varies') else ''}\n"
                f"Crowd loudness peaks (stream time, dB over the usual level): " + (", ".join(f"{c.hms(t)} +{d}" for t, d in peaks) or "none") + "\n"
                "Already sent (never repeat): " + (", ".join(f"{c.hms(a)}-{c.hms(b)}" for a, b in sent) or "nothing yet") + "\n\n"
                "The last minutes (phrase id [stream time] text):\n" + "\n".join(f"P{p['id']} [{c.hms(p['start'])}] {p['text']}" for p in ph))

        def check(a):
            bad = []
            for k, m in enumerate(a["moments"]):
                if not (0 <= m["from"] <= m["hook_phrase"] <= m["to"] < len(ph)):
                    bad.append(f"moment {k + 1}: ids must satisfy from <= hook_phrase <= to, within 0-{len(ph) - 1}")
                    continue
                span = ph[m["to"]]["end"] - ph[m["from"]]["start"]
                if not 20 <= span <= 180:
                    bad.append(f"moment {k + 1}: {span:.0f} s; a moment needs 25-120 s")
                if c.quote_score([(w["start"], w["text"]) for w in window], m["hook_quote"]) < 0.8:
                    bad.append(f"moment {k + 1}: the hook quote is not word for word in the transcript")
            return bad
        try:
            with c.Step("hot pass"):
                ans = c.brain(system, user, HOT_SCHEMA, check=check, label="hot")
        except c.PlanLimit as e:
            c.report("limit", resets_at=e.resets_at, reason=str(e)[:200], usage=c.USAGE, keep_running=True)
            time.sleep(300)
            return
        except RuntimeError as e:
            c.log(f"hot pass skipped ({type(e).__name__})")
            return
        brain_at = edge_t
        sent_now = 0
        for m in sorted(ans["moments"], key=lambda m: -m["score"]):
            if sent_now >= PER_PASS:
                break
            if m["score"] < HOT_MIN:
                continue
            # 28 Nov: a testimony read out by the MC is a text slide on screen (no face, logos, phone numbers)
            if READ_OUT.search(f"{m['speaker']} {m['why']}"):
                c.log("skipped a read-out testimony")
                continue
            a, b = ph[m["from"]]["start"] - 1.0, ph[m["to"]]["end"] + 2.0
            if any(min(b, y) - max(a, x) > 0.4 * (b - a) for x, y in sent):
                continue
            hook_t = ph[m["hook_phrase"]]["start"]
            sq_from = max(0, int(a / lv.seg) - int(25 / lv.seg))
            sq_to = min(lv.head or 10 ** 9, int(math.ceil(b / lv.seg)) + int(25 / lv.seg))
            moment = {"start_s": a, "end_s": b, "hook_s": hook_t, "hook_quote": m["hook_quote"], "headline": m["headline"],
                      "why": m["why"], "speaker": m["speaker"], "score": m["score"], "format": "short",
                      "live": {"seg": lv.seg, "sq_from": sq_from, "sq_to": sq_to},
                      "info": {"title": lv.title, "channel": lv.channel, "channel_id": None, "duration": None}}
            r = c.api("/runner/moment", {"video": vid, "moment": moment})
            mid = r.get("id")
            if not mid:
                continue
            bite = os.path.join(D, f"bite_{mid}.ogg")
            b0, b1 = int(max(0, hook_t - 4) / lv.seg), int((hook_t + 17) / lv.seg)
            lv.audio(b0, b1, bite, fmt=("-ss", f"{max(0.0, hook_t - 4 - b0 * lv.seg):.2f}", "-t", "20", "-c:a", "libopus", "-b:a", "48k"))
            cap = (f"🔥 <b>{c.esc(m['headline'])}</b>\n<i>“{c.esc(m['hook_quote'])}”</i>\n\n{c.esc(m['why'])}\n\n"
                   f"{c.esc(lv.channel)} · live, {c.hms(hook_t)} in · {c.esc(m['speaker'])}\n🎧 The line is in this sound bite.")[:1024]
            kb = {"inline_keyboard": [[{"text": "🎬 Make it now", "callback_data": f"mk:{mid}"}, {"text": "✖ Skip", "callback_data": f"sk:{mid}"}]]}
            try:
                if os.path.exists(bite):
                    with open(bite, "rb") as f:
                        msg = c.tg("sendVoice", files={"voice": f}, chat_id=c.TG_CHAT, caption=cap, parse_mode="HTML", reply_markup=kb)
                else:
                    msg = c.tg("sendMessage", chat_id=c.TG_CHAT, text=cap, parse_mode="HTML", reply_markup=kb)
                c.report("moment_sent", moment=mid, message_id=msg["message_id"])
                sent.append((a, b))
                n_sent += 1
                sent_now += 1
            except Exception as e:  # noqa: BLE001
                c.log(f"card not sent ({type(e).__name__})")

    try:
        while True:
            now = time.time()
            if now - last_beat > 50:
                last_beat = now
                ans = c.api("/runner/beat", {"video": vid, "job": c.JOB, "info": info, "head": lv.head, "heard_min": round((done_to - lv.first) * lv.seg / 60, 1)})
                if ans.get("stop"):
                    c.report("listen_end", reason="stopped")
                    break
                sent = [tuple(x) for x in ans.get("sent", sent)]
            if now - t_start > HANDOVER_S and not getattr(lv, "handed", False):
                lv.handed = True
                c.report("handover")
            if now - t_start > HANDOVER_S + 300:
                if brain_at is None or done_to * lv.seg - brain_at > 120:
                    hot_pass(done_to * lv.seg)
                c.report("handed_over")
                c.log("handed over")
                break
            if lv.status != "is_live" and time.time() - lv.last_refresh > 120:
                lv.refresh()
                lv.ended_checks = lv.ended_checks + 1 if lv.status != "is_live" else 0
            ended = lv.ended_checks >= 2
            have_to = done_to
            while have_to in lv.have:
                have_to += 1
            ready = (have_to - done_to) * lv.seg
            if ready < CHUNK_S and not (ended and ready > 20):
                if ended:
                    if brain_at is None or done_to * lv.seg - brain_at > 120:
                        hot_pass(done_to * lv.seg)
                    c.report("listen_end", reason="ended")
                    break
                time.sleep(10)
                continue
            s0, s1 = done_to, have_to - 1
            t0 = s0 * lv.seg
            wav = os.path.join(D, "chunk.wav")
            with c.Step("whisper chunk"):
                if not lv.audio(s0, s1, wav):
                    done_to = have_to
                    continue
                segs, _ = model.transcribe(wav, language="en", word_timestamps=True, beam_size=5, vad_filter=True,
                                           condition_on_previous_text=False, initial_prompt=", ".join(filter(None, [lv.channel, (ch or {}).get("label")])))
                for sg in segs:
                    for w in sg.words or []:
                        if w.word.strip():
                            words.append({"text": w.word.strip(), "start": round(t0 + w.start, 2), "end": round(t0 + w.end, 2), "p": round(w.probability, 3)})
            peaks_all.extend(loud_peaks(wav, t0))
            done_to = have_to
            edge_t = done_to * lv.seg
            words = [w for w in words if w["start"] > edge_t - WINDOW_S - 300]
            peaks_all[:] = [p for p in peaks_all if p[0] > edge_t - WINDOW_S - 300]
            if brain_at is None or edge_t - brain_at >= BRAIN_EVERY_S or ended:
                hot_pass(edge_t)
    finally:
        lv.stop.set()
    c.log(f"{n_sent} hot moments sent")


if __name__ == "__main__":
    c.guarded(main)
