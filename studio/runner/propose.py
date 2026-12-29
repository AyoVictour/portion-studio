"""Propose the best moments of one sermon (job kind "propose").

Payload: {"video": "<id>", "n": 6, "skip": [[start, end], ...] (already clipped), "rules": [learned rules], "examples": [...],
          "want_long": true when the week is short of long videos (ask for the sermon's long sections too)}
1. YouTube metadata + captions (the studio's own login), "most replayed" curve, [Applause]/[Laughter] marks.
2. Two separate proposal passes (first half, second half with overlap), so nothing late in a long service is skimmed.
3. A separate judge scores every candidate against the rubric and keeps the best n. Proposer and judge never see
   each other's reasoning.
4. Code checks every answer: quotes really in the captions near their time (made-up quotes are dropped), lengths,
   not already clipped. The bot gets the proposals and shows them to the editor as cards.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

WORK = os.path.abspath("work")

JUICY_MIN = 8.5
LONG_MIN = 8.5                               # long sections: same bar, scored on the whole arc (judge.md)
LONG_PER_SERMON = 1                          # the best long section of a sermon, on top of its shorts
PROP_SCHEMA = {"type": "object", "required": ["proposals"], "properties": {"proposals": {"type": "array", "maxItems": 8, "items": {
    "type": "object", "required": ["format", "start", "end", "hook_quote", "hook_time", "conclusion_quote", "headline", "why", "speaker"],
    "properties": {"format": {"type": "string", "enum": ["short", "long"]}, "start": {"type": "string"}, "end": {"type": "string"},
                   "hook_quote": {"type": "string"}, "hook_time": {"type": "string"}, "conclusion_quote": {"type": "string"},
                   "headline": {"type": "string"}, "why": {"type": "string"}, "speaker": {"type": "string"}}}}}}
JUDGE_SCHEMA = {"type": "object", "required": ["ranked"], "properties": {"ranked": {"type": "array", "items": {
    "type": "object", "required": ["id", "score", "keep", "note"],
    "properties": {"id": {"type": "integer"}, "score": {"type": "number"}, "keep": {"type": "boolean"}, "note": {"type": "string"}}}}}}


def heat_hint(m):
    """The 'most replayed' peaks: where viewers rewatched (yt-dlp heatmap), as a hint, never a rule."""
    hm = m.get("heatmap") or []
    if not hm:
        return "Most replayed: not available."
    top = sorted(hm, key=lambda h: -h.get("value", 0))[:8]
    return "Most replayed (viewers rewatched these spans; a hint only): " + ", ".join(
        f"{c.hms(h['start_time'])}-{c.hms(h['end_time'])} ({h['value']:.2f})" for h in sorted(top, key=lambda h: h["start_time"]))


def rough_words(vid):
    """No YouTube captions (YouTube skips them on very long streams, e.g. an all-night vigil): a rough transcript of our
    own from the audio, with a small fast Whisper. Good enough to find moments; the clip job re-hears its section with
    the big model. Words get times spread evenly inside each Whisper segment."""
    out = os.path.join(WORK, "audio.m4a")
    rc, _, err = c.ytdlp(["-f", "bestaudio[ext=m4a][format_note*=original]/140/bestaudio[ext=m4a]/bestaudio", "-o", out, "--", vid], timeout=2400)
    if not os.path.exists(out):
        raise RuntimeError("audio download failed: " + err.strip()[-300:])
    from faster_whisper import WhisperModel
    model = WhisperModel("small.en", device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
    segs, _ = model.transcribe(out, language="en", beam_size=1, vad_filter=True, condition_on_previous_text=False)
    words = []
    for s in segs:
        ws = s.text.split()
        for i, w in enumerate(ws):
            words.append((s.start + (s.end - s.start) * i / max(1, len(ws)), w))
    return words


def check_props(words, lo, hi):
    def check(ans):
        bad = []
        for i, p in enumerate(ans.get("proposals", [])):
            try:
                a, b, ht = c.secs(p["start"]), c.secs(p["end"]), c.secs(p["hook_time"])
            except ValueError:
                bad.append(f"proposal {i + 1}: times must be H:MM:SS")
                continue
            if not (lo - 60 <= a < b <= hi + 60):
                bad.append(f"proposal {i + 1}: {p['start']}-{p['end']} is outside the transcript part you were given")
            span = b - a
            if p["format"] == "short" and not 25 <= span <= 300:
                bad.append(f"proposal {i + 1}: a short needs 25-300 s of source, this is {span:.0f} s")
            if p["format"] == "long" and not 300 <= span <= 1800:
                bad.append(f"proposal {i + 1}: a long-form section needs 5-30 min of source, this is {span / 60:.1f} min")
            if c.quote_score(words, p["hook_quote"], ht) < 0.8:
                bad.append(f"proposal {i + 1}: the hook quote is not word for word in the transcript near {p['hook_time']}")
        return bad
    return check


def main():
    pay = c.job()
    c.report("progress", note="started")
    vid, n = pay["video"], int(pay.get("n", 6))
    want_long = bool(pay.get("want_long"))
    with c.Step("youtube"):
        m = c.meta(vid)
        cap = c.captions(vid, WORK)
    info = {"title": m.get("title"), "channel": m.get("channel"), "channel_id": m.get("channel_id"), "duration": m.get("duration"),
            "views": m.get("view_count"), "upload_date": m.get("upload_date"), "live_status": m.get("live_status")}
    if not cap and m.get("live_status") in ("is_live", "is_upcoming", "post_live"):
        c.report("no_captions", info=info, reason="still live: listen instead")
        return
    if cap:
        words = c.caption_words(cap, keep_marks=True)
    else:
        with c.Step("own transcript (no captions)"):
            words = rough_words(vid)
        if len(words) < 200:
            c.report("no_captions", info=info, reason=f"no captions and only {len(words)} words heard")
            return
    plain = [(t, w) for t, w in words if not w.startswith("[")]
    dur = float(m.get("duration") or plain[-1][0])
    system = c.scrub(c.prompt("propose")).replace("{rules}", c.scrub(c.playbook_file("rules/house.md", "")))
    learned = pay.get("rules") or []
    if learned:
        system += "\n\nRules learned from the editor's reviews (follow them):\n- " + "\n- ".join(learned)
    head = (f"Sermon: {m.get('title')}\nChannel: {m.get('channel')}\nLength: {c.hms(dur)}\nViews so far: {m.get('view_count')}\n"
            f"{heat_hint(m)}\nAlready clipped (skip these spans): "
            + (", ".join(f"{c.hms(a)}-{c.hms(b)}" for a, b in pay.get("skip", [])) or "none") + "\n")
    # two halves with 4 minutes of overlap, so a story across the middle is seen whole once
    mid = dur / 2
    halves = [(0, mid + 120), (mid - 120, dur + 1)] if dur > 2400 else [(0, dur + 1)]
    cands = []
    long_ask = ("We are short of long videos this week. Besides the shorts, look hard for this part's best \"long\" section "
                "(6-20 min, the long-form bar above) and propose it if one meets the bar; up to 2 long sections. None is fine "
                "if nothing holds a stranger for the whole section.\n") if want_long and dur >= 600 else ""
    try:
        for k, (lo, hi) in enumerate(halves):
            part = [(t, w) for t, w in words if lo <= t < hi]
            if not part:
                continue
            user = head + (f"\nThis is part {k + 1} of {len(halves)} of the transcript ({c.hms(lo)} to {c.hms(min(hi, dur))}). "
                           f"Propose the {6 if len(halves) > 1 else 8} strongest moments in THIS part only.\n" if len(halves) > 1 else
                           "\nPropose the 8 strongest moments.\n") + long_ask + "\nTranscript (YouTube captions, time = start of each line):\n" + c.transcript(part)
            with c.Step(f"propose pass {k + 1}"):
                ans = c.brain(system, user, PROP_SCHEMA, check=check_props(plain, lo, hi), label=f"propose {k + 1}", lenient=True)
            for p in ans["proposals"]:
                p["pass"] = k + 1
                cands.append(p)
        # drop failed and overlapping candidates in code (the judge only sees real ones)
        good = []
        for p in cands:
            try:
                a, b, ht = c.secs(p["start"]), c.secs(p["end"]), c.secs(p["hook_time"])
            except ValueError:
                continue
            if b <= a or (p["format"] == "short" and not 25 <= b - a <= 300) or (p["format"] == "long" and not 300 <= b - a <= 1800):
                continue
            p["quote_ok"] = c.quote_score(plain, p["hook_quote"], ht)
            p["end_ok"] = c.quote_score(plain, p["conclusion_quote"], b, window=200)
            if p["quote_ok"] < 0.8:
                continue
            if any(min(b, y) - max(a, x) > 0.5 * (b - a) for x, y in pay.get("skip", [])):
                continue
            if any(q["format"] == p["format"] and min(b, c.secs(q["end"])) - max(a, c.secs(q["start"])) > 0.6 * (b - a) for q in good):
                continue
            good.append(p)
        if not good:
            if not cands:
                # the reader proposed nothing at all (a prayer meeting with no story or teaching in it): that is an
                # answer, not a failure. The bot says "no strong moments" and does not read the video again.
                c.report("proposals", info=info, proposals=[], candidates=0, usage=c.USAGE)
                c.log("nothing proposed")
                return
            c.report("failed", info=info, reason="no proposal passed the quote check")
            return
        judge_user = head + "\nCandidates (each with the transcript around it):\n\n" + "\n\n".join(
            f"#{i} [{p['format']}] {p['start']}-{p['end']} | hook: \"{p['hook_quote']}\" ({p['hook_time']}) | headline: {p['headline']}\n"
            + c.transcript([(t, w) for t, w in words if c.secs(p['start']) - 20 <= t <= c.secs(p['end']) + 20])
            for i, p in enumerate(good)) + f"\n\nScore every candidate and keep the best {n} shorts" + (
                " and the best long section (scored on the long-form bar)." if any(p["format"] == "long" for p in good) else ".")
        with c.Step("judge"):
            j = c.brain(c.scrub(c.prompt("judge")), judge_user, JUDGE_SCHEMA,
                        check=lambda a: [] if all(0 <= r["id"] < len(good) for r in a["ranked"]) else ["ids must be the # numbers given"],
                        label="judge")
    except c.PlanLimit as e:
        c.limit_wait(e)
    # juicy only (the editor, 5 Dec 2026): the judge keeps 9+; 8.5 leaves a little room for its rounding
    ranked = sorted((r for r in j["ranked"] if r.get("keep") and r["score"] >= JUICY_MIN), key=lambda r: -r["score"])
    # shorts and long sections are kept apart: the best long section never pushes out a short, nor the other way
    seen, shorts, longs = set(), [], []
    for r in ranked:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        p = dict(good[r["id"]], score=r["score"], judge=r["note"])
        p["start_s"], p["end_s"], p["hook_s"] = c.secs(p["start"]), c.secs(p["end"]), c.secs(p["hook_time"])
        if p["format"] == "long":
            if p["score"] >= LONG_MIN and len(longs) < LONG_PER_SERMON:
                longs.append(p)
        elif len(shorts) < n:
            shorts.append(p)
    out = longs + shorts
    c.report("proposals", info=info, proposals=out, candidates=len(cands), usage=c.USAGE)
    c.log(f"{len(out)} proposals sent")


if __name__ == "__main__":
    c.guarded(main)
