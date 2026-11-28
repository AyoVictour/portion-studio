"""Apply proofreading edits to a <name>.words.json produced by x_formatter.py transcribe.

Edits reference the ORIGINAL word indices (as printed by `show`), so they can be listed in any order:
  set     {i: "text"}                   replace the text, keep the timing
  delete  [i, ...]                      drop a word (e.g. a hallucinated filler)
  merge   [(i, j, "text"), ...]         words i..j become one word with the combined timing
  insert  [(after_i, ["w1", "w2"], start, end), ...]   words Whisper missed, spread evenly over start-end

Usage from Python:
  from proofread import show, apply
  show(path, 0, 50)
  apply(path, set={5: "honours"}, delete=[92], merge=[(15, 16, "US")], insert=[(110, ["is", "there"], 45.5, 46.5)])
"""
import json


def show(path, first=0, last=None, low=0.6):
    words = json.load(open(path, encoding="utf-8"))["words"]
    for i, w in enumerate(words[first:last], start=first):
        flag = "  <-- low confidence" if w.get("p", 1) < low else ""
        print(f"{i:4d} {w['start']:7.2f}-{w['end']:7.2f}  {w['text']}{flag}")


def apply(path, set=None, delete=None, merge=None, insert=None, proofread=True):
    data = json.load(open(path, encoding="utf-8"))
    words = data["words"]
    set, delete, merge, insert = set or {}, set_of(delete), merge or [], insert or []

    merged_away = {}
    for i, j, text in merge:
        merged_away.update({k: i for k in range(i + 1, j + 1)})
        words[i] = {**words[i], "text": text, "end": words[j]["end"], "p": 1.0}
    inserts = {after: (texts, start, end) for after, texts, start, end in insert}

    out = []
    for i, w in enumerate(words):
        if i not in delete and i not in merged_away:
            out.append({**w, "text": set.get(i, w["text"])} if i in set else w)
        if i in inserts:
            texts, start, end = inserts[i]
            step = (end - start) / len(texts)
            for n, text in enumerate(texts):
                out.append({"text": text, "start": round(start + n * step, 3),
                            "end": round(start + (n + 1) * step - 0.02, 3), "p": 1.0, "inserted": True})

    for a, b in zip(out, out[1:]):
        if b["start"] < a["start"]:
            raise ValueError(f"Timing out of order after edit: {a} then {b}")
    data["words"], data["proofread"] = out, proofread
    json.dump(data, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(out)} words, proofread={proofread}")
    print(" ".join(w["text"] for w in out))


def set_of(items):
    return {int(i) for i in (items or [])}


def norm(token):
    return "".join(c for c in token.lower() if c.isalnum())


def align(timing_json, corrected_text, out_json, clip_end=None):
    """Map a proofread text onto Whisper word timings.

    Equal words keep Whisper's timing; replaced words share the span of the words they replace;
    words Whisper missed are spread over the gap they fall in. Prints every non-equal edit for review.
    """
    import difflib
    import re
    data = json.load(open(timing_json, encoding="utf-8"))
    src = [w for w in data["words"] if norm(w["text"])]
    # Optional anchors: a token like {45.5-46.5} pins the timing of the inserted/replaced run that follows it
    dst, anchors = [], {}
    for token in corrected_text.split():
        m = re.fullmatch(r"\{(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)\}", token)
        if m:
            anchors[len(dst)] = (float(m.group(1)), float(m.group(2)))
        else:
            dst.append(token)
    ops = difflib.SequenceMatcher(None, [norm(w["text"]) for w in src], [norm(t) for t in dst], autojunk=False).get_opcodes()
    end_of_clip = clip_end if clip_end is not None else (src[-1]["end"] + 0.5 if src else 0)

    out, edits = [], []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for k in range(j2 - j1):
                w = src[i1 + k]
                out.append({"text": dst[j1 + k], "start": w["start"], "end": w["end"], "p": w.get("p", 1)})
            continue
        if tag == "delete":
            edits.append(f"DROP    '{' '.join(w['text'] for w in src[i1:i2])}' @ {src[i1]['start']:.2f}")
            continue
        if tag == "replace":
            start, end = src[i1]["start"], src[i2 - 1]["end"]
            edits.append(f"REPLACE '{' '.join(w['text'] for w in src[i1:i2])}' -> '{' '.join(dst[j1:j2])}' @ {start:.2f}")
        else:  # insert: fill the gap between the previous output word and the next Whisper word
            start = out[-1]["end"] if out else 0.0
            end = src[i1]["start"] if i1 < len(src) else end_of_clip
            if end - start < 0.12 * (j2 - j1) and out:
                # no room: share the previous word's span
                start = out[-1]["start"]
                out[-1]["end"] = start + (end - start) / (j2 - j1 + 1)
                start = out[-1]["end"]
            edits.append(f"INSERT  '{' '.join(dst[j1:j2])}' @ {start:.2f}-{end:.2f}")
        if j1 in anchors:
            start, end = anchors[j1]
            if out and start < out[-1]["start"]:
                raise ValueError(f"Anchor {start} is before the previous word at {out[-1]['start']}")
            if out and out[-1]["end"] > start:
                out[-1]["end"] = start
            edits[-1] += f"  [anchored {start:.2f}-{end:.2f}]"
        weights = [max(len(norm(t)), 1) for t in dst[j1:j2]]
        total, t = sum(weights), start
        for n, weight in enumerate(weights):
            span = (end - start) * weight / total
            out.append({"text": dst[j1 + n], "start": round(t, 3), "end": round(t + span, 3), "p": 1.0, "edited": True})
            t += span

    for a, b in zip(out, out[1:]):
        if b["start"] < a["start"] - 1e-6:
            raise ValueError(f"Timing out of order: {a} then {b}")
    json.dump({"clip": data.get("clip"), "proofread": True, "source": timing_json, "words": out},
              open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(out)} words -> {out_json}  ({len(edits)} edits)")
    for e in edits:
        print("  " + e)
