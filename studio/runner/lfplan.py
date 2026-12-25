"""Plan one long YouTube video from a section the editor kept (job kind "lfplan").

Payload: {"moment_id": n, "video": "<id>", "moment": {start_s, end_s, hook_quote, headline, why, speaker},
          "info": {title, channel, ...}, "rules": [learned rules], "name": "short_slug"}
1. YouTube's captions for the section (the studio's login) and the section's sound (audio only) for the cut edges.
2. One brain question: the cold open, the parts to drop, chapters and the text (code checks ids, order and lengths).
3. Code turns the answer into the long-form spec (section seconds; studio/longform/README.md): edges snapped into
   silence from the sound, silences over 4 s split out, chapters on range starts, like / subscribe prompts placed.
   The bot gets the payload, shows the plan and starts the long-form job (longform.yml).
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as c  # noqa: E402
import make as mk   # noqa: E402  (phrases, envelope, quietest, duration)

WORK = os.path.abspath("work")
PAD = 3.0
LONG_SILENCE = 4.0                           # house rule (16 Oct): trim only silences over 4 s

PLAN_SCHEMA = {"type": "object", "required": ["body_from", "body_to", "drop", "hook", "chapters", "title", "cold_open_label",
                                              "label", "label_small", "blessing", "vocabulary", "keep", "thumb_text", "description", "flags"],
               "properties": {
                   "body_from": {"type": "integer"}, "body_to": {"type": "integer"},
                   "drop": {"type": "array", "items": {"type": "object", "required": ["from", "to", "why"],
                            "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}, "why": {"type": "string"}}}},
                   "hook": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "object", "required": ["from", "to"],
                            "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}}}},
                   "chapters": {"type": "array", "minItems": 2, "maxItems": 8, "items": {"type": "object", "required": ["at", "title"],
                                "properties": {"at": {"type": "integer"}, "title": {"type": "string"}}}},
                   "title": {"type": "string"}, "cold_open_label": {"type": "string"}, "label": {"type": "string"},
                   "label_small": {"type": "string"}, "blessing": {"type": "string"}, "vocabulary": {"type": "string"},
                   "keep": {"type": "array", "items": {"type": "string"}}, "thumb_text": {"type": "string"}, "description": {"type": "string"},
                   "flags": {"type": "array", "items": {"type": "string"}}}}


def cap_words(yt_abs, a, b):
    """YouTube caption words in section time, as {start, end, text} (a word ends where the next starts, or ~0.5 s on)."""
    ws = [(t - a, w) for t, w in yt_abs if a <= t <= b]
    out = []
    for i, (t, w) in enumerate(ws):
        nxt = ws[i + 1][0] if i + 1 < len(ws) else t + 0.6
        out.append({"start": round(t, 2), "end": round(min(nxt - 0.02, t + 0.25 + 0.07 * len(w)), 2), "text": w})
    return out


def kept(p, n):
    """Phrase ids of the body after the drops, as a sorted set."""
    ids = set(range(p["body_from"], p["body_to"] + 1))
    for d in p["drop"]:
        ids -= set(range(d["from"], d["to"] + 1))
    return ids


def spans(ids):
    """Sorted ids -> [(first, last)] runs of consecutive ids."""
    out = []
    for i in sorted(ids):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(x) for x in out]


def check_plan(ph, window):
    n = len(ph)
    lo = min(360.0, 0.75 * window)

    def ok_id(i):
        return 0 <= i < n

    def check(p):
        bad = []
        if not (ok_id(p["body_from"]) and ok_id(p["body_to"]) and p["body_from"] < p["body_to"]):
            return [f"body_from and body_to must be phrase ids 0-{n - 1} with body_from < body_to"]
        for d in p["drop"]:
            if not (ok_id(d["from"]) and ok_id(d["to"]) and d["from"] <= d["to"]):
                bad.append(f"drop {d['from']}-{d['to']}: ids must be 0-{n - 1} with from <= to")
        ids = kept(p, n)
        body = sum(ph[b]["end"] - ph[a]["start"] for a, b in spans(ids))
        if not lo <= body <= 1500:
            bad.append(f"the body would be about {body / 60:.1f} min after the drops; it must be {lo / 60:.0f}-25 min")
        hook = 0.0
        for h in p["hook"]:
            if not (ok_id(h["from"]) and ok_id(h["to"]) and h["from"] <= h["to"]):
                bad.append(f"hook {h['from']}-{h['to']}: ids must be 0-{n - 1} with from <= to")
                continue
            if not set(range(h["from"], h["to"] + 1)) <= ids:
                bad.append(f"hook P{h['from']}-P{h['to']} must be inside the kept body (not dropped, not outside it)")
            hook += ph[h["to"]]["end"] - ph[h["from"]]["start"]
        if not 12 <= hook <= 50:
            bad.append(f"the cold open would be {hook:.0f} s; it must be 15-45 s")
        ats = [ch["at"] for ch in p["chapters"]]
        if ats != sorted(set(ats)):
            bad.append("chapters must be in time order, one per phrase")
        for ch in p["chapters"]:
            if ch["at"] not in ids:
                bad.append(f"chapter '{ch['title']}' at P{ch['at']} must be on a kept phrase of the body")
        if (body >= 480 and len(ats) < 3) or len(ats) > 8:
            bad.append("3-8 chapters (2 only for a body under 8 minutes)")
        # the preacher's name in words, anywhere in the title (a story title may start with it; a teaching title ends "| <name>")
        surname = re.sub(r"[^A-Za-z]", "", (p["label"].split() or [""])[-1])
        if len(p["title"]) > 95 or (len(surname) > 2 and surname.lower() not in p["title"].lower()):
            bad.append(f"title: at most 90 characters, with the preacher's name written out ({p['label']})")
        if "#" in p["title"]:
            bad.append("title: no hashtags")
        if len(p["cold_open_label"]) > 42:
            bad.append("cold_open_label: at most 40 characters")
        if len(p["label_small"]) > 42 or len(p["label"]) > 40:
            bad.append("label at most 40 characters, label_small at most 40")
        if not 10 <= len(p["blessing"].split()) <= 32:
            bad.append("blessing: about 20-25 words")
        if p["thumb_text"].count("|") != 1 or not re.search(r"\*[^*]+\*", p["thumb_text"]) or len(p["thumb_text"].split()) > 7:
            bad.append("thumb_text: 2-6 words, two lines split by one '|', one word in *stars*")
        if not 300 <= len(p["description"]) <= 1000 or p["description"].count("#") < 2:
            bad.append("description: 400-900 characters, ending with 3 hashtags")
        if re.search("[–—]", p["title"] + p["cold_open_label"] + p["blessing"] + p["thumb_text"] + p["description"] + "".join(ch["title"] for ch in p["chapters"])):
            bad.append("no en or em dashes in any text")
        return bad
    return check


def user_text(pay, m, ph, preacher):
    mo = pay.get("moment") or {}
    lines = [f"Sermon: {m.get('title')}", f"Channel: {m.get('channel')}", *c.event_line(c.special_event(m.get("title"))),
             f"Preacher (as known on screen): {(preacher or {}).get('label') or mo.get('speaker') or 'check the transcript and the channel'}",
             f"Church: {(preacher or {}).get('church') or ''}",
             f"Why this section was kept: {mo.get('headline')}. {mo.get('why') or ''} Key line: \"{mo.get('hook_quote')}\"", ""]
    lines += ["Phrases of the section (id [start-end seconds] text; YouTube's automatic captions, so words may be misheard "
              "and there is little punctuation):"]
    lines += [f"P{p['id']} [{p['start']:.1f}-{p['end']:.1f}] {p['text']}" for p in ph]
    return "\n".join(lines)


def snap_span(words, ph, i0, i1, env, sec_len):
    """Phrase span -> [start, end] seconds in the quiet before its first word and after its last."""
    w0, w1 = ph[i0]["w0"], ph[i1]["w1"]
    t_in = words[w0]["start"]
    prev_start = words[w0 - 1]["start"] if w0 > 0 else 0.0
    lo = max(prev_start + 0.15, t_in - 0.7)
    a = mk.quietest(env, lo, max(lo + 0.02, t_in - 0.02))
    last_start = words[w1]["start"]
    next_start = words[w1 + 1]["start"] if w1 + 1 < len(words) else sec_len
    b = mk.quietest(env, last_start + 0.2, max(last_start + 0.25, next_start - 0.02))
    return [round(max(0.0, a), 2), round(min(sec_len - 0.05, b), 2)]


def split_silences(r, env, floor):
    """Split a range at silences longer than LONG_SILENCE, keeping 0.4 s of each side's pause."""
    a, b = r
    i0, i1 = int(a * 100), min(len(env), int(b * 100))
    quiet = env[i0:i1] < floor
    out, start, k = [], a, 0
    while k < len(quiet):
        if quiet[k]:
            j = k
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - k) / 100.0 > LONG_SILENCE:
                s0, s1 = (i0 + k) / 100.0, (i0 + j) / 100.0
                out.append([round(start, 2), round(s0 + 0.4, 2)])
                start = s1 - 0.4
            k = j
        else:
            k += 1
    out.append([round(start, 2), round(b, 2)])
    return [x for x in out if x[1] - x[0] > 0.8]


def place_prompts(ranges):
    """Like / subscribe prompts at range ends near 20/40/60/80% of the body (laptop practice: just before a cut)."""
    total = sum(b - a for a, b in ranges)
    ends, acc = [], 0.0
    for a, b in ranges[:-1]:
        acc += b - a
        ends.append((acc, b))
    out, used = [], set()
    for k, frac in enumerate((0.2, 0.4, 0.6, 0.8)):
        if not ends:
            break
        pos, t = min(ends, key=lambda e: abs(e[0] - frac * total))
        if t in used or abs(pos - frac * total) > 0.12 * total:
            continue
        used.add(t)
        out.append(["like" if k % 2 == 0 else "subscribe", round(t - 0.3, 2)])
    return out


def slug(text):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return "_".join(s.split("_")[:4]) or "longform"


def main():
    pay = c.job()
    vid, mo = pay["video"], pay.get("moment") or {}
    os.makedirs(WORK, exist_ok=True)
    c.report("progress", note="started")
    with c.Step("youtube info"):
        m = c.meta(vid)
    info = {"title": m.get("title"), "channel": m.get("channel"), "channel_id": m.get("channel_id"), "duration": m.get("duration")}
    chans = (c.playbook_file("channels.json", {}) or {}).get("channels", [])
    cid, cname = m.get("channel_id") or "", (m.get("channel") or "").lower()
    preacher = next((x for x in chans if (cid and cid in x["url"]) or x["name"].lower() == cname
                     or x["label"].lower() == cname or x["label"].lower() in cname), None)
    a = max(0.0, float(mo["start_s"]) - PAD)
    b = float(mo["end_s"]) + PAD
    if m.get("duration"):
        b = min(b, float(m["duration"]))
    if b - a > 45 * 60:
        b = a + 45 * 60
    with c.Step("captions"):
        cap = c.captions(vid, WORK)
    if not cap:
        c.report("no_captions", info=info, reason="no captions yet")
        return
    words = cap_words(c.caption_words(cap), a, b)
    if len(words) < 200:
        c.report("failed", info=info, reason=f"only {len(words)} caption words in the section")
        return
    ph = mk.phrases(words, gap=0.45, most=18)
    snd = os.path.join(WORK, "section.m4a")
    with c.Step("section sound"):
        rc, _, err = c.ytdlp(["-q", "-f", "bestaudio[ext=m4a]/bestaudio", "--download-sections", f"*{a:.1f}-{b:.1f}",
                              "--force-keyframes-at-cuts", "-o", snd, "--", vid], timeout=900)
        if c.BOT_WALL.search(err):
            raise RuntimeError("youtube login refused (bot check): " + err.strip()[-200:])
        if not os.path.exists(snd):
            raise RuntimeError("section sound download failed: " + err.strip()[-300:])
    env = mk.envelope(snd)
    sec_len = len(env) / 100.0
    system = c.scrub(c.prompt("longcut")).replace("{rules}", c.scrub(c.playbook_file("rules/house.md", "")))
    if pay.get("rules"):
        system += "\n\nRules learned from the editor's reviews (follow them where they apply to long videos):\n- " + "\n- ".join(pay["rules"])
    try:
        with c.Step("long-form plan"):
            p = c.brain(system, user_text(pay, m, ph, preacher), PLAN_SCHEMA, check=check_plan(ph, b - a), label="long-form plan")
    except c.PlanLimit as e:
        c.limit_wait(e)
    # body: the kept phrase runs, each snapped into silence, then long silences split out
    speech = env[env > np.percentile(env, 20)]
    floor = float(np.percentile(speech, 50)) - 28 if len(speech) else -60.0
    ids = kept(p, len(ph))
    ranges = []
    for i0, i1 in spans(ids):
        ranges += split_silences(snap_span(words, ph, i0, i1, env, sec_len), env, floor)
    hook = [snap_span(words, ph, h["from"], h["to"], env, sec_len) for h in p["hook"]]

    def range_start_for(i):
        t = words[ph[i]["w0"]]["start"]
        r = next((r for r in ranges if r[0] - 0.8 <= t <= r[1]), None) or min(ranges, key=lambda r: abs(r[0] - t))
        return r[0] if t - r[0] < 1.5 else round(max(r[0], t - 0.3), 2)

    chapters = []
    for k, ch in enumerate(p["chapters"]):
        t = ranges[0][0] if k == 0 else range_start_for(ch["at"])
        if chapters and t <= chapters[-1][0]:
            continue
        title = re.sub(r"^\s*(\d+\s*[.):-]\s*)+", "", ch["title"]).strip()      # the brain may number them too ("2. 1. Is he...")
        chapters.append([t, f"{len(chapters) + 1}. {title}"])
    body_s = sum(y - x for x, y in ranges)
    hook_s = sum(y - x for x, y in hook)
    name = pay.get("name") or slug(p["title"].split("|")[0])
    spec = {"hook": hook, "ranges": ranges, "title": p["title"].strip(), "label": p["label"].strip(),
            "label_small": p["label_small"].strip(), "cold_open_label": p["cold_open_label"].strip(), "chapters": chapters,
            "prompts": place_prompts(ranges), "punch_in": 1.12, "blessing": p["blessing"].strip(),
            "vocabulary": p["vocabulary"][:600], "keep": [k for k in p["keep"] if k][:60]}
    if preacher and preacher.get("delogo"):
        spec["delogo"] = preacher["delogo"]
    thumb = {"face_s": round(hook[0][0] + 1.5, 1), "inset_s": round(ranges[len(ranges) // 2][0] + 2, 1), "text": p["thumb_text"].strip()}
    if preacher and preacher.get("photo"):
        thumb["photo"] = preacher["photo"]
    if preacher and preacher.get("delogo"):
        thumb["delogo"] = preacher["delogo"]
    payload = {"kind": "longform", "name": name, "source": {"video_id": vid, "start": round(a, 2), "end": round(b, 2)},
               "spec": spec, "thumb": thumb}
    flags = list(p.get("flags") or [])
    if not thumb.get("photo"):
        flags.append("no official photo of the speaker on file: the cover cut-out comes from a video frame")
    summary = {"title": spec["title"], "minutes": round((hook_s + body_s) / 60 + 0.2, 1), "hook_s": round(hook_s), "cuts": len(ranges),
               "chapters": [x[1] for x in chapters], "drops": [d["why"] for d in p["drop"]][:8], "thumb_text": thumb["text"], "description": p["description"].strip(),
               "flags": flags[:6]}
    c.report("lf_plan", info=info, moment=pay.get("moment_id"), payload=payload, summary=summary, usage=c.USAGE)
    c.log("plan sent to the bot")


if __name__ == "__main__":
    c.guarded(main)
