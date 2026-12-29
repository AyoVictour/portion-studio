"""Portion Media sermon clips: cut, transcribe, and render one 1080x1920 file for IG, FB, TikTok and YT Shorts.

  python projects/portion_media/tools/pm_clip.py cut        '<sermon folder>' <name>
  python projects/portion_media/tools/pm_clip.py transcribe '<sermon folder>' <name>   # Whisper (if it holds English)
  python projects/portion_media/tools/pm_clip.py words      '<sermon folder>' <name>   # or YouTube captions + anchors
  python projects/portion_media/tools/pm_clip.py frame      '<sermon folder>' <name>   # crop plan + work/<name>_shots.png + _audit.jpg to check
  python projects/portion_media/tools/pm_clip.py audit      '<sermon folder>' <name>   # redraw the audit sheet only
  python projects/portion_media/tools/pm_clip.py render     '<sermon folder>' <name>   # -> <sermon>/clips/<name>.mp4 (one file, all platforms)
  python projects/portion_media/tools/pm_clip.py variants   '<sermon folder>' <name>   # redo only logo + progress bar

Run from the ContentLab root. Sermons are downloaded in sections (transcript-first), so each snippet in
<sermon>/snippets.json names its own "source" file and its timestamps are relative to that file:

  {"snippets": [{"name": "used_the_leper", "source": "work/sections/sec_3320.mp4",
                 "timestamps": [["00:05:31.2", "00:06:02.0"], ...],      # hook sandwich: order is kept
                 "headline": "...", "label": "PASTOR JERRY EZE | 2 KINGS 7",
                 "credit": "Source: ...",
                 "scripture": [{"ref": "2 Kings 7:3 (KJV)", "text": "...", "start": 12.0, "end": 17.5}]}],
   "vocabulary": "Whisper prompt words"}

Scripture times are seconds in the finished clip. Uses core tools unchanged (video_processor, x_formatter,
reframe's face analysis and camera-operator tracking). The look is v0, a stand-in until the G3 brand kit.
"""
import os
import re
import sys
import glob
import json
import argparse
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont

CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "core")
sys.path.insert(0, os.path.abspath(CORE))
import video_processor as vp   # noqa: E402
import x_formatter as xf       # noqa: E402
import reframe as rf           # noqa: E402
import pipeline as pl          # noqa: E402

BRAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "brand")
W, H = 1080, 1920
CROP_W = int(round(rf.SRC_H * W / H / 2) * 2)      # 608 source px wide -> full-bleed 9:16
SAFE = {"top": 270, "bottom": 1248, "left": 64, "right": 916}   # union of IG/FB/TikTok/YT safe zones
# brand identity 2026-09-26 (brand/): Heartwood #0F1A17, Gilt #E3A93B, Linen #EEF0EA; Figtree + Literata
GOLD, WHITE, MUTED = "&H003BA9E3", "&H00EAF0EE", "&H00C9D0CA"  # ASS &HAABBGGRR: Gilt, Linen, muted Linen
GOLD_RGB, LINEN_RGB, HEARTWOOD_RGB = (227, 169, 59), (238, 240, 234), (15, 26, 23)
BRAND_FONTS = os.path.join(BRAND, "fonts")
# the logo on clips and covers: the Portion Play mark + wordmark (final 2026-09-26; the two clips of 26 Sep went out
# with "bug_wordmark_on-dark", the wordmark alone, while the mark was being redrawn)
BUG = "bug_horizontal_on-dark"
SUB_SIZE, HOOK_SIZE, LABEL_SIZE = 84, 74, 34     # Figtree sizes, calibrated on a real frame
CONTEXT_SIZE = 30                                  # the context line under the name (Figtree SemiBold)
SUB_Y = 1105                                       # subtitle line centre
SUB_TOP = SUB_Y - 60                               # top of a subtitle line (for layout above it)
STICKY = 260          # px: keep following the tracked face if one is this close, else take the largest
MODEL = "large-v3-turbo"


def load_snippet(sermon, name):
    manifest = json.load(open(os.path.join(sermon, "snippets.json"), encoding="utf-8"))
    return manifest, next(s for s in manifest["snippets"] if s["name"] == name)


# ---------- cut / transcribe ----------

def cut(sermon, name):
    _, s = load_snippet(sermon, name)
    out = os.path.join(sermon, "work", name + "_cut.mp4")
    if not vp.process_video(os.path.join(sermon, s["source"]), out, [tuple(t) for t in s["timestamps"]]):
        sys.exit("cut failed")
    speed = float(s.get("speed", 1.0))
    if speed != 1.0:   # the editor 2026-10-22: "speed up adeboye's contents. he speaks very slowly" (1.1x)
        tmp = out[:-4] + ".speed.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", out, "-filter_complex",
                        f"[0:v]setpts=PTS/{speed}[v];[0:a]atempo={speed}[a]", "-map", "[v]", "-map", "[a]",
                        *vp.VIDEO_ARGS, *vp.AUDIO_ARGS, tmp], check=True)
        os.replace(tmp, out)
    hold = float(s.get("hold", 0))
    if hold:   # no natural pause after the last line: hold the last frame in silence so it lands (2026-09-28)
        tmp, d = out[:-4] + ".hold.mp4", clip_seconds(out)
        # the room sound fades over 0.3 s into the silent hold instead of stopping dead (crowd/music beds)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", out, "-vf", f"tpad=stop_mode=clone:stop_duration={hold}",
                        "-af", f"afade=t=out:st={max(0.0, d - 0.3):.3f}:d=0.3,apad=pad_dur={hold}",
                        *vp.VIDEO_ARGS, *vp.AUDIO_ARGS, tmp], check=True)
        os.replace(tmp, out)
    print("CUT", out, clip_seconds(out), "s")
    cut_margins(sermon, s)


def cut_margins(sermon, s):
    """Warn when a range ends inside a word or catches the first sound of the next one (the editor 2026-10-07: "'homeowners'
    was cut abruptly"; 2026-10-08 a stray "He" and "Now," slipped in). Uses the section's Whisper words; Whisper's word
    edges are approximate, so a WARN means: measure the audio gap and move the cut into the silence."""
    wpath = os.path.join(sermon, s["source"])[:-4] + ".words.json"
    if not os.path.exists(wpath):
        return
    W = json.load(open(wpath, encoding="utf-8"))["words"]
    pcm = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", os.path.join(sermon, s["source"]), "-ac", "1", "-ar",
                                        "16000", "-f", "s16le", "-"], capture_output=True).stdout, np.int16).astype(np.float32)
    db = lambda t0, t1: 20 * np.log10(np.sqrt((pcm[max(0, int(t0 * 16000)):int(t1 * 16000)] ** 2).mean()) + 1e-9)
    floor = np.percentile([db(t, t + 0.05) for t in np.arange(0, len(pcm) / 16000 - 0.05, 0.05)], 10)
    for k, (a, b) in enumerate(s["timestamps"]):
        a, b = pl.seconds(a), pl.seconds(b)
        # the audio decides (Whisper's edges stretch over silences): a cut edge must sit in the room's quiet, not on a
        # syllable. A moved range opening at 116.60 caught the tail of "I mean" (2026-10-09)
        for edge, t in (("starts", a), ("ends", b)):
            level = db(t - 0.02, t + 0.02)
            if level > floor + 12:
                print(f"  WARN range {k} {edge} {t:.2f} on sound ({level - floor:.0f} dB over the room): move it into the silence")
        inside = [w for w in W if a - 0.05 <= w["start"] < b]
        if not inside:
            continue
        last = inside[-1]
        if last["end"] > b + 0.02:
            print(f"  WARN range {k} ends {b:.2f} inside '{last['text']}' ({last['start']:.2f}-{last['end']:.2f}): it starts the next sentence or clips a word")
        elif b - last["end"] < 0.10:
            print(f"  WARN range {k} ends {b - last['end']:.2f} s after '{last['text']}': check the audio gap")


def transcribe(sermon, name):
    manifest, _ = load_snippet(sermon, name)
    work = os.path.join(sermon, "work")
    xf.transcribe_all([os.path.join(work, name + "_cut.mp4")], work, manifest.get("vocabulary", ""), MODEL, context=True)


def yt_words(sermon):
    """Every word of the YouTube auto-captions with its own time (json3 segs carry tOffsetMs)."""
    path = os.path.join(sermon, "work", "yt_words.json")
    if not os.path.exists(path):
        src = glob.glob(os.path.join(sermon, "work", "yt_captions*.json3"))[0]
        words = []
        for e in json.load(open(src, encoding="utf-8"))["events"]:
            for s in e.get("segs") or []:
                t = s.get("utf8", "").strip()
                if t:
                    words.append({"text": t, "start": (e["tStartMs"] + s.get("tOffsetMs", 0)) / 1000})
        words.sort(key=lambda w: w["start"])
        json.dump(words, open(path, "w", encoding="utf-8"), indent=0, ensure_ascii=False)
    return json.load(open(path, encoding="utf-8"))


def retime(wwords, sermon, off, max_shift=3.5):
    """Whisper's text with YouTube's word times. Sermon 1: in crowd-noise passages Whisper put words up to 3 s
    early ("Keep loving" at 233.1 s; the waveform and YouTube both say 236.0 s) and the editor saw the subtitles run
    ahead. The two word sequences are aligned by text; matched words take YouTube's start, and unmatched ones
    shift with their nearest matched neighbour."""
    import difflib
    norm = lambda s: re.sub(r"[^a-z0-9']", "", s.lower())
    yt = [w for w in yt_words(sermon) if not re.fullmatch(r">>|\[.*\]", w["text"])]
    yt = [dict(w, text=re.sub(r"^>>\s*", "", w["text"])) for w in yt]
    lo, hi = wwords[0]["start"] - 5, wwords[-1]["end"] + 5
    yt = [w for w in yt if lo <= w["start"] - off <= hi]
    sm = difflib.SequenceMatcher(None, [norm(w["text"]) for w in wwords], [norm(w["text"]) for w in yt], autojunk=False)
    shift = [None] * len(wwords)
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            d = (yt[b + k]["start"] - off) - wwords[a + k]["start"]
            if abs(d) <= max_shift:
                shift[a + k] = d
    known = [i for i, s in enumerate(shift) if s is not None]
    out = []
    for i, w in enumerate(wwords):
        d = shift[i]
        if d is None and known:                       # borrow the nearest matched neighbour's shift
            d = shift[min(known, key=lambda j: abs(j - i))]
        d = d or 0.0
        out.append(dict(w, t=w["start"] + d, start=w["start"] + d, end=w["end"] + d, matched=shift[i] is not None))
    for i in range(len(out) - 1):                     # keep order, no overlaps
        out[i + 1]["t"] = out[i + 1]["start"] = max(out[i + 1]["start"], out[i]["start"] + 0.05)
        out[i]["end"] = min(out[i]["end"], out[i + 1]["start"])
    return out


def warp(t, pairs):
    """Piecewise-linear map through the anchor pairs; past the outer anchors, shift by their offset."""
    if not pairs:
        return t
    if t <= pairs[0][0]:
        return t + pairs[0][1] - pairs[0][0]
    if t >= pairs[-1][0]:
        return t + pairs[-1][1] - pairs[-1][0]
    return float(np.interp(t, [x for x, _ in pairs], [y for _, y in pairs]))


def words(sermon, name):
    """Subtitle words for a clip from YouTube's timed captions (an alternative to Whisper). Per range, optional
    "anchors" [[youtube t, true t], ...] warp YouTube's times onto checked times; unlisted ranges stay 1:1.
    (Sermon 1's "Whisper writes Arabic" was really a dubbed audio track: always download the original.)
    Writes work/<name>.words.json in clip time with "proofread": false. Claude proofreads it into .final.json."""
    _, s = load_snippet(sermon, name)
    off = s.get("source_offset", 0)
    whisper = os.path.join(sermon, s["source"])[:-4] + ".words.json"      # Whisper on the whole section, if run
    has_yt = bool(glob.glob(os.path.join(sermon, "work", "yt_captions*.json3")))
    # Whisper's own timing: no YouTube captions yet (fresh live streams), or a joined source whose clock is not the
    # sermon's (snippets.json "timing": "whisper"; T30 2 Oct 2026 joined two sections)
    if os.path.exists(whisper) and (not has_yt or s.get("timing") == "whisper"):
        source, pool = "whisper text + whisper timing", [dict(w, t=w["start"]) for w in json.load(open(whisper, encoding="utf-8"))["words"]]
    elif os.path.exists(whisper):
        source, pool = "whisper text + youtube timing", retime(json.load(open(whisper, encoding="utf-8"))["words"], sermon, off)
    else:
        source = "youtube captions + anchors"
        pool = [dict(w, t=w["start"] - off) for w in yt_words(sermon) if not re.fullmatch(r">>|\[.*\]", w["text"])]
    out, clip_t = [], 0.0
    for k, (a, b) in enumerate(s["timestamps"]):
        a, b = pl.seconds(a), pl.seconds(b)
        pairs = [] if source.startswith("whisper") else sorted(s.get("anchors", {}).get(str(k), []))
        seg = []
        for w in pool:
            t = warp(w["t"], pairs)
            if a - 0.05 <= t < b - 0.1:
                seg.append({"text": re.sub(r"^>>\s*", "", w["text"]), "start": round(clip_t + max(t, a) - a, 3),
                            "end": round(clip_t + min(warp(w["t"], pairs) + (w["end"] - w["start"]) if "end" in w else b, b) - a, 3),
                            "p": w.get("p", 1.0)})
        for i, w in enumerate(seg):
            nxt = seg[i + 1]["start"] if i + 1 < len(seg) else clip_t + b - a
            w["end"] = round(min(w["end"], nxt) if source.startswith("whisper") else min(nxt, w["start"] + 0.9), 3)
        out += seg
        clip_t += b - a
    # proofread fixes are kept in snippets.json ("fixes": [[[find words...], [replacement words...]], ...]) so a
    # recut re-applies them instead of losing them; Claude still reviews the result before .final.json
    # a replacement of another length shares the matched words' time span (2026-09-28: a longer one used to
    # overwrite the next word, "If and when we get" lost "get")
    for find, repl in s.get("fixes", []):
        i = 0
        while i <= len(out) - len(find):
            if [w["text"] for w in out[i:i + len(find)]] != find:
                i += 1
                continue
            if len(repl) == len(find):
                new = [dict(out[i + j], text=r) for j, r in enumerate(repl)]
            else:
                t0, t1, n = out[i]["start"], out[i + len(find) - 1]["end"], len(repl)
                new = [dict(out[i], text=r, start=round(t0 + (t1 - t0) * j / n, 3), end=round(t0 + (t1 - t0) * (j + 1) / n, 3))
                       for j, r in enumerate(repl)]
            out[i:i + len(find)] = new
            i += len(repl)
    speed = float(s.get("speed", 1.0))
    if speed != 1.0:   # the cut is played faster (see cut): words land earlier by the same factor
        for w in out:
            w["start"], w["end"] = round(w["start"] / speed, 3), round(w["end"] / speed, 3)
    path = os.path.join(sermon, "work", name + ".words.json")
    json.dump({"clip": name + "_cut.mp4", "proofread": False, "source": source, "words": out},
              open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"WORDS {len(out)} -> {path}")
    print(" ".join(w["text"] for w in out))


def clip_seconds(path):
    return float(pl.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]).stdout)


# ---------- framing ----------

def analyse(clip, every=3):
    """Shot-cut histograms every frame; faces every `every` frames at FULL resolution (church wide shots put
    the preacher's face at ~40 px, too small for reframe's 640x360 pass). Each face also gets the brightness
    of the torso below it, so the preacher can be told apart from volunteers by what he wears."""
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS)
    det = cv2.FaceDetectorYN.create(rf.MODEL, "", (rf.SRC_W, rf.SRC_H), 0.6, 0.3, 5000)
    hists, faces, i = [], {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hists.append(cv2.normalize(hist, hist))
        if i % every == 0:
            _, found = det.detect(frame)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fs = []
            for f in ([] if found is None else found):
                x, y, w, h = (float(v) for v in f[:4])
                tx0, tx1 = int(max(0, x - 0.3 * w)), int(min(rf.SRC_W, x + 1.3 * w))
                ty0, ty1 = int(min(rf.SRC_H - 1, y + 1.4 * h)), int(min(rf.SRC_H, y + 3.2 * h))
                torso = float(gray[ty0:ty1, tx0:tx1].mean()) if ty1 > ty0 and tx1 > tx0 else 128.0
                fs.append({"cx": x + w / 2, "cy": y + h / 2, "w": w, "h": h, "s": float(f[-1]), "torso": torso})
            faces[i] = fs
        i += 1
    cap.release()
    return {"fps": fps, "n": i, "hists": hists, "faces": faces}


def pick(fs, last, dark_cue):
    """The preacher among the faces in one frame. Stick with the face already followed if it is still near;
    otherwise, among faces at least half the size of the biggest (drops the congregation's backs of heads),
    take the darkest torso when dark_cue is on (Jerry Eze in all black; volunteers in grey/white), else the biggest."""
    near = [f for f in fs if last is not None and abs(f["cx"] - last) < STICKY]
    if near:
        return min(near, key=lambda f: abs(f["cx"] - last))
    big = max(f["w"] * f["h"] for f in fs)
    cands = [f for f in fs if f["w"] * f["h"] >= 0.5 * big]
    return min(cands, key=lambda f: f["torso"]) if dark_cue else max(cands, key=lambda f: f["w"] * f["h"])


def track(a, dark_cue=False, overrides=None, x0_range=None, cuts=None):
    """One crop x per frame, smoothed by reframe's camera operator. overrides: {"<shot index>": source x
    centre} for shots Claude checked on the contact sheet and wants framed by hand, or a list of keyframes
    [[seconds into the cut clip, x centre], ...] when the preacher walks within a long shot. x0_range: [min, max] for
    the crop's left edge, to keep the source's burned-in overlays out (sermon 1: an "OVERFLOW" lower-third at
    x<470 and the church logo at x>1600). cuts: [seconds into the cut clip, ...] extra shot boundaries the histogram
    test misses (a broadcast switching between camera and a verse slide in similar colours, Caleb Dada 2026-10-12)."""
    fps, n = a["fps"], a["n"]
    shots = rf.find_shots({"n": n, "fps": fps, "hists": a["hists"]}, [int(round(c * fps)) for c in (cuts or [])])
    xs = np.empty(n)
    for k, (start, end) in enumerate(shots):
        if overrides and str(k) in overrides:
            ov = overrides[str(k)]
            if isinstance(ov, list):                    # keyframes [[seconds into the clip, x centre], ...]:
                ts = np.array([p[0] for p in ov]) * fps  # an operator's pan, eased between keys
                cs = np.array([float(p[1]) for p in ov])
                for i in range(start, end):
                    j = int(np.clip(np.searchsorted(ts, i) - 1, 0, len(ts) - 2))
                    u = float(np.clip((i - ts[j]) / max(ts[j + 1] - ts[j], 1), 0, 1))
                    xs[i] = cs[j] + (cs[j + 1] - cs[j]) * u * u * (3 - 2 * u)
            else:
                xs[start:end] = float(ov)
            continue
        pts, last = {}, None
        for i in range(start, end):
            fs = a["faces"].get(i)
            if fs:
                f = pick(fs, last, dark_cue)
                pts[i] = last = f["cx"]
        xs[start:end] = rf.operator_track(pts, start, end, rf.SRC_W / 2, CROP_W, fps, CROP_W / 2, rf.SRC_W - CROP_W / 2)
    lo, hi = x0_range or (0, rf.SRC_W - CROP_W)
    xs = np.clip(xs, lo + CROP_W / 2, hi + CROP_W / 2)
    return (xs - CROP_W / 2).round().astype(int), shots


def audit_sheet(clip, x0, out, step=0.5, cols=8):
    """Every `step` seconds of the cut clip with the crop drawn on it. The shot sheet only shows each shot's
    middle frame; in a long shot the preacher can walk out of a fixed crop (discomfort_sign, 2026-09-26)."""
    cap = cv2.VideoCapture(clip)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for t in np.arange(0, n / fps, step):
        i = min(int(t * fps), len(x0) - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            break
        x = int(x0[i])
        cv2.rectangle(f, (x, 0), (x + CROP_W, rf.SRC_H - 1), (0, 255, 255), 8)
        cv2.putText(f, f"{t:.1f}", (24, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.6, (0, 255, 255), 8)
        tiles.append(cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA))
    cap.release()
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 80])


def audit(sermon, name):
    """Redraw work/<name>_audit.jpg from the saved crop plan (no re-analysis)."""
    work = os.path.join(sermon, "work")
    tr = np.load(os.path.join(work, name + ".track.npz"))
    out = os.path.join(work, name + "_audit.jpg")
    audit_sheet(os.path.join(work, name + "_cut.mp4"), tr["x0"], out)
    print("AUDIT", out)


def shot_sheet(clip, a, x0, shots, out):
    """One thumbnail per shot (middle frame) with the crop box drawn, numbered, to check framing by eye."""
    cap = cv2.VideoCapture(clip)
    tiles = []
    for k, (start, end) in enumerate(shots):
        mid = (start + end) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, frame = cap.read()
        if not ok:
            continue
        x = int(x0[mid])
        cv2.rectangle(frame, (x, 0), (x + CROP_W, rf.SRC_H - 1), (0, 215, 255), 8)
        cv2.rectangle(frame, (0, 0), (330, 110), (0, 0, 0), -1)
        cv2.putText(frame, f"#{k} {start / a['fps']:.1f}s", (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        tiles.append(cv2.resize(frame, (480, 270)))
    cap.release()
    while len(tiles) % 4:
        tiles.append(np.zeros((270, 480, 3), np.uint8))
    rows = [np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]
    cv2.imwrite(out, np.vstack(rows))


# ---------- overlays ----------

def font(name, size):
    return ImageFont.truetype(os.path.join(BRAND_FONTS, name), size)


def missing_glyphs(text):
    """Characters the brand fonts can't draw (Figtree for UI text, Literata for scripture)."""
    from fontTools.ttLib import TTFont
    cmaps = [TTFont(os.path.join(BRAND_FONTS, f)).getBestCmap() for f in ("Figtree-Black.ttf", "Literata-Italic.ttf")]
    return sorted({c for c in text if not c.isspace() and not any(ord(c) in cm for cm in cmaps)})


def shade_layer(path, top_shade=True):
    """Dark gradients behind the top text block and the subtitles so white text reads on any shot."""
    alpha = np.zeros(H, np.float32)
    top = np.arange(0, 760)
    if top_shade:                                   # off with "topbar": the headline sits on a solid bar instead
        alpha[top] = 0.62 * (1 - top / 760) ** 1.4
    bottom = np.arange(960, H)
    alpha[bottom] = 0.70 * ((bottom - 960) / (H - 960)) ** 1.2
    a = (np.repeat(alpha[:, None], W, axis=1) * 255).astype(np.uint8)
    Image.merge("RGBA", (*[Image.new("L", (W, H), v) for v in HEARTWOOD_RGB], Image.fromarray(a))).save(path)


def wrap(text, f, width):
    words, lines, line = text.split(), [], ""
    for w in words:
        test = (line + " " + w).strip()
        if ImageDraw.Draw(Image.new("L", (1, 1))).textlength(test, font=f) <= width:
            line = test
        else:
            lines.append(line)
            line = w
    return lines + [line] if line else lines


def face_band(clip, x0, fps, t0, t1, samples=8):
    """Vertical extent (top, bottom) of the preacher's face in OUTPUT pixels during [t0, t1], from a few frames
    of the cut clip, or None if no face is found. Used to keep scripture cards off the face."""
    cap = cv2.VideoCapture(clip)
    det = cv2.FaceDetectorYN.create(rf.MODEL, "", (CROP_W, rf.SRC_H), 0.6, 0.3, 50)
    tops, bottoms, k = [], [], H / rf.SRC_H
    for t in np.linspace(t0, t1, samples):
        i = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if not ok:
            continue
        x = int(x0[min(i, len(x0) - 1)])
        _, faces = det.detect(np.ascontiguousarray(f[:, x:x + CROP_W]))
        if faces is not None:
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])[:4]
            tops.append((fy - 0.45 * fh) * k)                  # include hair
            bottoms.append((fy + fh * 1.1) * k)                 # include chin
    cap.release()
    return (min(tops), max(bottoms)) if tops else None


def scripture_card(ref, text, path, face=None):
    """Rounded dark card, gold reference, white verse. Default slot: the top text block. If the preacher's face
    (face = (top, bottom) in output px) would be covered, it moves to the slot just above the subtitles."""
    card_w, pad = SAFE["right"] - SAFE["left"], 36
    f_ref, f_txt = font("Figtree-Bold.ttf", 30), font("Literata-MediumItalic.ttf", 42)
    lines = wrap(f"“{text}”", f_txt, card_w - 2 * pad)
    card_h = pad + 44 + 14 + len(lines) * 54 + pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    x0, top_slot = SAFE["left"], SAFE["top"] + 14
    low_slot = SUB_TOP - 28 - card_h                        # just above the subtitle line
    y0 = top_slot
    if face and top_slot + card_h > face[0] and low_slot >= face[1]:
        y0 = low_slot                                        # face is high and fits above the low slot
    elif face and top_slot + card_h > face[0]:
        # neither slot is face-free: take the one covering less of the face
        over_top = max(0, top_slot + card_h - face[0])
        over_low = max(0, face[1] - low_slot)
        y0 = low_slot if over_low < over_top else top_slot
    d.rounded_rectangle((x0, y0, x0 + card_w, y0 + card_h), 18, fill=HEARTWOOD_RGB + (228,))
    d.rectangle((x0, y0 + 22, x0 + 6, y0 + card_h - 22), fill=GOLD_RGB + (255,))
    d.text((x0 + pad, y0 + pad), ref.upper(), font=f_ref, fill=GOLD_RGB + (255,))
    for i, line in enumerate(lines):
        d.text((x0 + pad, y0 + pad + 58 + i * 54), line, font=f_txt, fill=LINEN_RGB + (255,))
    img.save(path)
    print(f"CARD {ref}: y {y0}-{y0 + card_h}" + (f" (face {face[0]:.0f}-{face[1]:.0f})" if face else " (no face found)"))
    return y0


def hook_text(s):
    """The hook as ASS text, lines joined by \\N (shared by the ASS hook and the HyperFrames hook bar)."""
    hook = xf.wrap_headline(s["headline"], max_line=20)
    if any(len(l) > 28 for l in hook.split("\\N")):
        # too long for two lines at HOOK_SIZE (~28 characters fit): the renderer re-wrapped it into 4 lines while the
        # label was placed for 2 (2026-09-28). Balance it over 3 lines instead, preferring breaks after punctuation.
        hw = s["headline"].split()                     # not "words": that name holds the subtitles
        cut = lambda i, j: [" ".join(hw[:i]), " ".join(hw[i:j]), " ".join(hw[j:])]
        best = min(((i, j) for i in range(1, len(hw) - 1) for j in range(i + 1, len(hw))),
                   key=lambda ij: max(map(len, cut(*ij))) - 3 * sum(p[-1] in ",.?!;:" for p in cut(*ij)[:2]))
        hook = "\\N".join(xf.ass_escape(p) for p in cut(*best))
    if s.get("hook_lines"):                           # hand-set line breaks (exact words, just broken by meaning)
        hook = "\\N".join(xf.ass_escape(l) for l in s["hook_lines"])
    return hook


LABEL_MIN = 26                                     # the name line never gets smaller than this
LABEL_ROOM = W - 2 * (46 + 22) - 2 * 24            # between the two short rules, with a margin to the screen's edges


def label_width(text, size):
    """The name line as hook_bar.html draws it: capitals, 0.09 em between letters."""
    t = text.upper()
    return font("Figtree-SemiBold.ttf", size).getlength(t) + 0.09 * size * len(t)


def label_size(text):
    """LABEL_SIZE, or the largest smaller size at which the whole line fits (28 Dec 2026: "YOUNG MINISTERS RETREAT
    2026 · PASTOR E.A. ADEBOYE" ran off both edges of the bar)."""
    size = LABEL_SIZE
    while size > LABEL_MIN and label_width(text, size) > LABEL_ROOM:
        size -= 1
    return size


def motion_hook(s):
    """True when the hook and name come from the HyperFrames hook bar (tools/motion) instead of ASS text: every
    topbar clip (the editor picked it on 2026-10-09), unless "hook_motion": false, or the hook has to step aside
    (scripture cards, clear_top, clear_label), which the bar does not do yet."""
    return bool((s.get("topbar") or {}).get("h")) and s.get("hook_motion", True) is not False and \
        not (s.get("scripture") or s.get("clear_top") or s.get("clear_label"))


def hook_bar(work, name, s, fps):
    """Render the animated hook bar (tools/motion/hook_bar.html) for a topbar clip with HyperFrames + GSAP:
    4 s at the clip's frame rate, then held. The hook and the name are complete from frame 0 (the editor 2026-10-09:
    previews and scrollers must see what the clip is about); the motion only decorates them. s["hook_key"] =
    ["word", ...] puts those hook words in Gilt with an underline that draws. Returns the mp4 (cached by its HTML)."""
    import html as htmlmod
    import shutil
    motion = os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion")
    h = int(s["topbar"]["h"])
    lines = [l.replace("\\\\", "\\") for l in hook_text(s).split("\\N")]
    keys = {k.lower() for k in s.get("hook_key", [])}
    def word_html(w):
        bare = re.sub(r"[^\w'’-]", "", w).lower()
        if bare in keys:
            return f'<span class="w key">{htmlmod.escape(w)}<span class="uline"></span></span>'
        return f'<span class="w">{htmlmod.escape(w)}</span>'
    hook_html = "".join('<span class="line">' + " ".join(word_html(w) for w in l.split()) + "</span>" for l in lines)
    hook_top = int(s.get("hook_y", SAFE['top'] + 62))
    line_h = round(HOOK_SIZE * 1.04)
    label_top = int(s.get("label_y", SAFE['top'] + 84 + len(lines) * 100))
    # s["context"] = {"text": one line in our own words, "y": px}: what a stranger needs to follow the clip, under the
    # name for the whole clip (25 Dec 2026: on-screen text that adds context is what makes a clip ours)
    ctx = s.get("context") or {}
    ctx_html = f'<div class="context">{htmlmod.escape(ctx["text"])}</div>' if ctx.get("text") else ""
    tokens = {"__W__": W, "__H__": h, "__CX__": W // 2, "__CY__": hook_top + len(lines) * line_h // 2,
              "__HOOK_TOP__": hook_top, "__HOOK_MID__": len(lines) * line_h // 2, "__HOOK_SIZE__": HOOK_SIZE,
              "__LINE_H__": line_h, "__LABEL_TOP__": label_top, "__LABEL_SIZE__": label_size(s["label"]),
              "__HOOK_HTML__": hook_html, "__LABEL__": htmlmod.escape(s["label"]),
              "__CONTEXT_TOP__": int(ctx.get("y", label_top + 62)), "__CONTEXT_SIZE__": CONTEXT_SIZE, "__CONTEXT_HTML__": ctx_html}
    page = open(os.path.join(motion, "hook_bar.html"), encoding="utf-8").read()
    for k, v in tokens.items():
        page = page.replace(k, str(v))
    proj = os.path.join(work, "pm_layers", f"{name}_hookbar")
    out = os.path.join(work, "pm_layers", f"{name}_hookbar.mp4")
    index = os.path.join(proj, "index.html")
    fps_i = int(round(fps))
    stamp = page + f"<!-- fps {fps_i} -->"
    if os.path.exists(out) and os.path.exists(index) and open(index, encoding="utf-8").read() == stamp:
        return out
    os.makedirs(proj, exist_ok=True)
    for f in ("Figtree-ExtraBold.ttf", "Figtree-SemiBold.ttf"):
        shutil.copy(os.path.join(BRAND_FONTS, f), proj)
    shutil.copy(os.path.join(motion, "node_modules", "gsap", "dist", "gsap.min.js"), proj)
    open(index, "w", encoding="utf-8").write(stamp)
    env = dict(os.environ, DO_NOT_TRACK="1", HYPERFRAMES_NO_TELEMETRY="1")
    npx = "npx.cmd" if os.name == "nt" else "npx"
    r = subprocess.run([npx, "hyperframes", "render", os.path.abspath(proj), "--fps", str(fps_i), "--quality", "high",
                        "--output", os.path.abspath(out)], cwd=motion, env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0 or not os.path.exists(out):
        sys.exit("hook bar render failed:\n" + (r.stdout + r.stderr)[-3000:])
    print(f"HOOK BAR {out}")
    return out


def build_ass(words, s, duration):
    hidden = [(c["start"], c["end"]) for c in s.get("scripture", [])]
    # "clear_top": [[start, end], ...] hides the hook, label and date chip over a key shot where they would cover a face
    hidden += [tuple(c) for c in s.get("clear_top", [])]
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # brand fonts (brand/fonts); sizes calibrated on a real frame
        f"Style: Sub,Figtree Black,{SUB_SIZE},{WHITE},{WHITE},&H00171A0F,&H96171A0F,0,0,0,0,100,100,0,0,1,5,2,5,70,70,0,1",
        f"Style: Hook,Figtree ExtraBold,{HOOK_SIZE},{WHITE},{WHITE},&H00171A0F,&H96171A0F,0,0,0,0,100,100,0,0,1,0,3,8,80,80,0,1",
        f"Style: Label,Figtree SemiBold,{LABEL_SIZE},{GOLD},{GOLD},&H00171A0F,&H96171A0F,0,0,0,0,100,100,3,0,1,0,2,8,80,80,0,1",
        f"Style: Credit,Figtree SemiBold,26,{MUTED},{MUTED},&H00171A0F,&H96171A0F,0,0,0,0,100,100,0,0,1,0,2,8,80,80,0,1",
        f"Style: Context,Figtree SemiBold,{CONTEXT_SIZE},{MUTED},{MUTED},&H00171A0F,&H96171A0F,0,0,0,0,100,100,0,0,1,0,2,8,80,80,0,1",
        # date chip for merged clips: Linen text on a Heartwood box (BorderStyle 3 boxes use OutlineColour)
        f"Style: Date,Figtree SemiBold,28,{WHITE},{WHITE},&H33171A0F,&H33171A0F,0,0,0,0,100,100,2,0,3,9,0,8,80,80,0,1",
        "Style: Mask,Figtree,20,&H00171A0F,&H00171A0F,&H00171A0F,&H00171A0F,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
        f"Style: Punch,Figtree Black,96,{GOLD},{GOLD},&H00171A0F,&H64171A0F,0,0,0,0,100,100,0,0,1,6,4,5,60,60,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    end = xf.ass_time(duration + 1)
    hook = hook_text(s)
    hook_lines = hook.count("\\N") + 1
    # the hook and label step aside (fade) while a scripture card holds the top block
    spans, t = [], 0.0
    for a, b in sorted(hidden) + [(duration + 1, duration + 1)]:
        if a > t:
            spans.append((t, a))
        t = max(t, b)
    # s["clear_label"] = [[clip s, clip s], ...]: only the name steps aside, e.g. on a wide shot where it would cover his
    # whole face (Jerry Eze, 2026-09-28); the hook stays
    label_off = sorted(tuple(c) for c in s.get("clear_label", []))
    for a, b in ([] if motion_hook(s) else spans):    # the HyperFrames hook bar draws the hook and name instead
        fade = "{\\fad(250,250)}" if a > 0 else ""
        lines.append(f"Dialogue: 0,{xf.ass_time(a)},{xf.ass_time(b)},Hook,,0,0,0,,{{\\pos({W // 2},{s.get('hook_y', SAFE['top'] + 62)})}}{fade}{hook}")
        # s["label_y"]: raise the name to sit right under the hook when his head fills the usual gap (wide stage shots)
        label_y = s.get("label_y", SAFE['top'] + 84 + hook_lines * 100)
        parts = [(a, b)]
        for c0, c1 in label_off:
            parts = [p for x0, x1 in parts for p in ((x0, min(x1, c0)), (max(x0, c1), x1)) if p[1] - p[0] > 0.05]
        for la, lb in parts:
            lfade = "{\\fad(250,250)}" if la > 0 else ""
            lines.append(f"Dialogue: 0,{xf.ass_time(la)},{xf.ass_time(lb)},Label,,0,0,0,,{{\\pos({W // 2},{label_y})}}{lfade}{xf.ass_escape(s['label'].upper())}")
        if (s.get("context") or {}).get("text"):      # the hook bar draws it on topbar clips; this is the plain-text twin
            lines.append(f"Dialogue: 0,{xf.ass_time(a)},{xf.ass_time(b)},Context,,0,0,0,,{{\\pos({W // 2},{s['context'].get('y', label_y + 62)})}}{fade}{xf.ass_escape(s['context']['text'])}")
        if s.get("credit"):                           # off by default since 2026-09-25: credit lives in the caption
            lines.append(f"Dialogue: 0,{xf.ass_time(a)},{xf.ass_time(b)},Credit,,0,0,0,,{{\\pos({W // 2},{label_y + 50})}}{fade}{xf.ass_escape(s['credit'])}")
    # s["punch"] = {"lines": [...], "dur": s, "y": px}: the closing line pops up big over the speaker right after he says
    # it, before the end card (the editor 2026-10-08: "our endings should not be dry"); starts 0.12 s after the last word
    pk = s.get("punch")
    if pk:
        p0 = pk.get("start", words[-1]["end"] + 0.12)
        p1 = p0 + pk.get("dur", 1.9)
        # each line must fit on one line even at the pop's 106% overshoot, or libass wraps it into a third line that
        # lands on the progress bar and logo ("quenched by seven words.", Caleb Dada 2026-10-12)
        for l in pk["lines"]:
            if font("Figtree-Black.ttf", 96).getlength(l) * 1.06 + 10 > W - 120:
                sys.exit(f"punch line too wide for one line: {l!r}; shorten it or split it into two lines")
        text = "\\N".join(xf.ass_escape(l) for l in pk["lines"])
        lines.append(f"Dialogue: 2,{xf.ass_time(p0)},{xf.ass_time(p1)},Punch,,0,0,0,,{{\\pos({W // 2},{pk.get('y', 1060)})"
                     f"\\fad(120,220)\\fscx70\\fscy70\\t(0,200,\\fscx106\\fscy106)\\t(200,340,\\fscx100\\fscy100)}}{text}")
    # bottom band: a soft Heartwood panel below the logo while the broadcast shows its own lower-thirds (offering
    # account numbers, lyric captions) that the crop would otherwise cut into fragments (2026-09-27).
    # s["masks"] = [{"start": clip s, "end": clip s, "y": top of the band in output px (default 1290)}, ...]
    for m in s.get("masks", []):
        y = m.get("y", 1290)
        lines.append(f"Dialogue: 0,{xf.ass_time(m['start'])},{xf.ass_time(m['end'])},Mask,,0,0,0,,"
                     f"{{\\an7\\pos(0,{y})\\1a&H00&\\blur24\\fad(200,200)\\p1}}m -40 0 l {W + 40} 0 {W + 40} {H - y + 60} -40 {H - y + 60}{{\\p0}}")
    # merged clips: a date chip under the name says when each part was recorded, so viewers can see what is fresh
    # (the editor, 2026-09-27). s["dates"] = [{"start": clip s, "end": clip s, "text": "TODAY · 27 SEP 2026"}, ...]
    date_y = SAFE['top'] + 84 + hook_lines * 100 + 62
    def visible(a, b):                                  # [a, b] minus the hidden spans
        spans = [(a, b)]
        for h0, h1 in sorted(hidden):
            spans = [p for x0, x1 in spans for p in ((x0, min(x1, h0)), (max(x0, h1), x1)) if p[1] - p[0] > 0.05]
        return spans
    for d in s.get("dates", []):
        for va, vb in visible(d["start"], d["end"]):
            lines.append(f"Dialogue: 2,{xf.ass_time(va)},{xf.ass_time(vb)},Date,,0,0,0,,"
                         f"{{\\pos({W // 2},{date_y})}}{{\\fad(150,150)}}{xf.ass_escape(d['text'])}")
    # the Portion Media logo sits at the bottom of every clip instead (variants() -> brand bug)

    chunks = xf.chunk_words(words)
    sub_y = SUB_Y
    for ci, chunk in enumerate(chunks):
        chunk_end = chunk[-1]["end"] + 0.25
        if ci + 1 < len(chunks):
            chunk_end = min(chunk_end, chunks[ci + 1][0]["start"])
        for wi, word in enumerate(chunk):
            start = chunk[0]["start"] if wi == 0 else word["start"]
            stop = chunk[wi + 1]["start"] if wi + 1 < len(chunk) else chunk_end
            if stop <= start:
                continue
            parts = [f"{{\\c{GOLD}}}{xf.ass_escape(xf.display_word(o['text']))}{{\\c{WHITE}}}" if wj == wi
                     else xf.ass_escape(xf.display_word(o["text"])) for wj, o in enumerate(chunk)]
            lines.append(f"Dialogue: 1,{xf.ass_time(start)},{xf.ass_time(stop)},Sub,,0,0,0,,{{\\pos({W // 2},{sub_y})}}" + " ".join(parts))
    return "\n".join(lines) + "\n"


# ---------- render ----------

def frame(sermon, name):
    """Analyse the cut clip, plan the crop, save it (work/<name>.track.npz) and draw work/<name>_shots.png."""
    _, s = load_snippet(sermon, name)
    work = os.path.join(sermon, "work")
    clip = os.path.join(work, name + "_cut.mp4")
    framing = s.get("framing", {})
    a = analyse(clip)
    x0, shots = track(a, framing.get("dark_cue", False), framing.get("overrides"), framing.get("x0_range"),
                      framing.get("cuts"))
    np.savez(os.path.join(work, name + ".track.npz"), x0=x0, n=a["n"], fps=a["fps"], shots=np.array(shots))
    sheet = os.path.join(work, name + "_shots.png")
    shot_sheet(clip, a, x0, shots, sheet)
    audit_sheet(clip, x0, os.path.join(work, name + "_audit.jpg"))
    print(f"FRAMED {name}: {len(shots)} shots, sheet {sheet}, audit {name}_audit.jpg (check every tile)")


def part_ranges(n, fps, seconds=4.0):
    """The clip's frames as equal pieces of about `seconds` each: [(first frame, one past the last), ...]."""
    k = max(1, int(round(n / fps / seconds)))
    edges = [int(round(i * n / k)) for i in range(k + 1)]
    return [(edges[i], edges[i + 1]) for i in range(k) if edges[i + 1] > edges[i]]


def part_file(work, name, f0, base=False):
    return os.path.join(work, "parts", f"{name}_{'base_' if base else ''}{f0:06d}.mp4")


def render(sermon, name, machine=None):
    """The whole clip on this machine, or with machine=(m, of) only this machine's share of it: the clip is split into
    pieces of about 4 s (part_ranges), machine m of `of` takes every of-th piece (so slow and fast stretches mix),
    and each piece goes through the SAME two encodes with the same settings as the whole clip would, picture only,
    into work/parts/. Every time-dependent thing (subtitles, hook bar, progress bar, end card, loop seam, the tail's
    push-in) is drawn from the piece's real place in the clip. `join` then puts the pieces together without
    re-encoding and adds the sound, which is always made once for the whole clip."""
    manifest, s = load_snippet(sermon, name)
    work = os.path.join(sermon, "work")
    clip = os.path.join(work, name + "_cut.mp4")
    final = os.path.join(work, name + ".final.json")
    data = json.load(open(final, encoding="utf-8"))
    if not data.get("proofread"):
        sys.exit(f"{final} is not proofread yet")
    words = [w for w in data["words"] if w["text"].strip()]
    text_all = " ".join(w["text"] for w in words) + s["headline"] + s["label"] + s.get("credit", "") + \
        "".join(c["ref"] + c["text"] for c in s.get("scripture", [])) + "".join(d["text"] for d in s.get("dates", [])) + \
        (s.get("context") or {}).get("text", "")
    missing = missing_glyphs(text_all)
    if missing:
        sys.exit(f"font is missing glyphs for {missing}")

    track_path = os.path.join(work, name + ".track.npz")
    if not os.path.exists(track_path) or os.path.getmtime(track_path) < os.path.getmtime(clip):
        frame(sermon, name)
    saved = np.load(track_path)
    x0, n, fps = saved["x0"], int(saved["n"]), float(saved["fps"])
    a = {"n": n, "fps": fps}

    layers = os.path.join(work, "pm_layers")
    os.makedirs(layers, exist_ok=True)
    shade = os.path.join(layers, "shade.png")
    tb = s.get("topbar") or {}
    topbar = int(tb.get("h", 0))
    shade_layer(shade, top_shade=not topbar)
    cards = []
    for i, c in enumerate(s.get("scripture", [])):
        p = os.path.join(layers, f"{name}_scripture{i}.png")
        scripture_card(c["ref"], c["text"], p, face_band(clip, x0, fps, c["start"], c["end"]))
        cards.append((p, c["start"], c["end"]))

    duration = a["n"] / a["fps"]
    ass_name = name + ".pm.ass"
    open(os.path.join(work, ass_name), "w", encoding="utf-8").write(build_ass(words, s, duration))

    rate = pl.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                   "-of", "csv=p=0", clip]).stdout.strip()
    fonts_rel = os.path.relpath(BRAND_FONTS, work).replace("\\", "/")
    inputs = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", rate, "-i", "-",
              "-i", os.path.abspath(clip), "-loop", "1", "-framerate", rate, "-i", os.path.abspath(shade)]
    graph = "[0:v]__HEAD__unsharp=5:5:0.4:5:5:0[s0];[s0][2:v]overlay=0:0:shortest=1[b0]"
    last = "b0"
    for i, (p, t0, t1) in enumerate(cards):
        inputs += ["-loop", "1", "-framerate", rate, "-t", f"{duration:.3f}", "-i", os.path.abspath(p)]
        graph += (f";[{3 + i}:v]format=rgba,fade=t=in:st={t0:.2f}:d=0.25:alpha=1,fade=t=out:st={t1 - 0.25:.2f}:d=0.25:alpha=1[c{i}]"
                  f";[{last}][c{i}]overlay=0:0:enable='between(t,{t0:.2f},{t1:.2f})'[b{i + 1}]")
        last = f"b{i + 1}"
    if motion_hook(s):
        # the animated hook bar covers the whole Heartwood bar (opaque); after its 4 s the overlay repeats the last frame
        hb = hook_bar(work, name, s, fps)
        inputs += ["-i", os.path.abspath(hb)]
        graph += f";[{3 + len(cards)}:v]crop={W}:{topbar}:0:0[hb];[{last}][hb]overlay=0:0:eof_action=repeat[hbo]"
        last = "hbo"
    graph += f";[{last}]subtitles={ass_name}:fontsdir={fonts_rel},format=yuv420p__TAIL__[v]"
    venc = ["-c:v", "libx264", "-preset", "medium", "-crf", "14", "-profile:v", "high"]
    base = os.path.join(work, name + "_base.mp4")          # everything but logo + progress bar, near-lossless
    log = open(os.path.join(work, name + ".pm.ffmpeg.log"), "w")

    def encoder(f0=None, count=None):
        """ffmpeg for the whole clip (with its sound), or for the piece that starts at frame f0 (picture only: its
        frames are stamped with their real time in the clip, so every filter draws what the whole render would)."""
        if f0 is None:
            g = graph.replace("__HEAD__", "").replace("__TAIL__", "") + ";" + base_audio(clip, duration)
            target = base[:-4] + ".partial.mp4"
            # exactly the planned frames: "-shortest" cut the last one when the sound ended a hair earlier (25 Dec 2026)
            tail = ["-map", "[v]", "-map", "[aout]", "-t", f"{duration:.6f}", "-frames:v", str(a["n"]), *venc, "-c:a", "aac", "-b:a", "192k"]
        else:
            g = graph.replace("__HEAD__", f"setpts=round((N+{f0})/FRAME_RATE/TB),").replace("__TAIL__", ",setpts=PTS-STARTPTS")
            # round(): setpts drops the decimals, and 409.9999 became frame 409: a subtitle came one frame late and a
            # piece could end one frame long (found by the silent proof, 29 Dec 2026)
            target = part_file(work, name, f0, base=True)[:-4] + ".partial.mp4"
            # the frame count is fixed: an overlay runs on to the end of its longest layer, so a first piece shorter than
            # the 4 s hook bar came out one frame long and the rest of the clip was one frame late (29 Dec 2026)
            tail = ["-map", "[v]", "-an", "-frames:v", str(count), *venc]
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", g, *tail,
               "-movflags", "+faststart", os.path.abspath(target)]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log, cwd=work), target

    cap = cv2.VideoCapture(clip)
    # wide room shots (framing "fit_shots"): show the whole 16:9 picture as a band over a blurred, darkened copy of
    # itself, instead of a 9:16 crop where the speaker is a tiny figure (T30 devotion, 2026-10-02)
    fit = np.zeros(a["n"], bool)
    for k in s.get("framing", {}).get("fit_shots", []):
        sa, sb = saved["shots"][int(k)]
        fit[sa:sb] = True
    band_h = int(W * rf.SRC_H / rf.SRC_W) // 2 * 2
    band_y = (H - band_h) // 2 - 40
    # "mono": [[a, b], ...] clip seconds in black and white: a cold open taken from later in the story, so the time jump
    # reads (playbooks/clip_structure.md, the editor 2026-10-05); only the picture, never the bar, text, headline or logo
    mono = np.zeros(a["n"], bool)
    for ma, mb in s.get("mono", []):
        mono[int(ma * fps):int(mb * fps)] = True
    # "topbar": {"h": px, "scale": s, "src_y": px} puts the headline on a solid Heartwood bar and the video below it, so
    # text never covers a face (the editor's layout request, 29 Sep; done 2026-10-07 after the Idowu headline sat on the
    # pastor's eyes). scale/src_y place the speaker's head just under the bar and the chin above the subtitles; source
    # rows from src_y down are drawn from y=h at that scale, and anything left below stays Heartwood (behind the logo)
    tb_scale = float(tb.get("scale", (H - topbar) / rf.SRC_H)) if topbar else 1.0
    tb_y = int(tb.get("src_y", 0))
    bar_w = int(round(W / tb_scale / 2) * 2)
    vid_h = min(H - topbar, int((rf.SRC_H - tb_y) * tb_scale))
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = HEARTWOOD_RGB[::-1]
    last_word = max(w["end"] for w in words)
    # "split": {"top": "<work file>", "top_h": px} when the broadcast never shows the speaker (Oyor 2026-10-12, the editor:
    # "split view. static image plus actual (crowd video)"): stills of the preacher from the same service on top (a
    # prepared 1080 x top_h track), the real broadcast frame underneath at full 16:9, so nothing is faked or lip-synced
    split = s.get("split")
    if split:
        split_cap = cv2.VideoCapture(os.path.join(work, split["top"]))
        split_top_h, split_bot_h, split_last = int(split.get("top_h", 520)), W * 9 // 16 // 2 * 2, None
        # "bottom_crop": [x0, y0, x1, y1] source px of the broadcast to show (16:9), e.g. to leave its corner logos out
        sb_x0, sb_y0, sb_x1, sb_y1 = split.get("bottom_crop", [0, 0, rf.SRC_W, rf.SRC_H])
    move = s.get("end_card", True) is not False
    t_card = card_start(s, last_word, duration)
    # "logo_boxes": [[x0, y0, x1, y1], ...] source px holding the broadcaster's logo: its bright pixels are inpainted
    # from the background (the wider topbar crop reached Harvesters' logo, 2026-10-07; no other channel's marks on ours)
    # The logo is a fixed overlay, so its letter shapes are learned once from "logo_mask_t" (clip s, a frame where the
    # box sits on a dark background) and only those pixels are filled on every frame (a per-frame brightness test
    # smeared whole crowd shots)
    logo_boxes = [tuple(int(v) for v in b) for b in s.get("logo_boxes", [])]
    logo_masks = []
    if logo_boxes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s.get("logo_mask_t", 0) * fps))
        ok, ref = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for bx0, by0, bx1, by1 in logo_boxes:
            patch = ref[by0:by1, bx0:bx1]
            g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            if s.get("logo_on_light"):
                # the logo sits on a light background (RCCG Europe's on a white tablecloth, 2026-10-22: "bright pixels"
                # took the whole box and filled it flat red): mark what differs from the cloth instead, i.e. pixels
                # brighter than it (white letters) or clearly coloured (the red emblem)
                sat = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[:, :, 1]
                cloth = float(np.median(g))
                m = ((g > cloth + 18) | (g < cloth - 45) | (sat > 70)).astype(np.uint8) * 255
            else:
                m = (g > 110).astype(np.uint8) * 255
            logo_masks.append(cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2))
    state = {"split_last": None}

    def picture(i, img):
        """Frame i of the finished picture (before the text layers), from source frame `img`."""
        for (bx0, by0, bx1, by1), m in zip(logo_boxes, logo_masks):
            img[by0:by1, bx0:bx1] = cv2.inpaint(img[by0:by1, bx0:bx1], m, 5, cv2.INPAINT_TELEA)
        if i < len(mono) and mono[i]:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if split:
            ok2, top = split_cap.read()
            top = top if ok2 else state["split_last"]
            state["split_last"] = top
            if i < len(mono) and mono[i]:
                top = cv2.cvtColor(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            pic = np.vstack([cv2.resize(top, (W, split_top_h), interpolation=cv2.INTER_AREA),
                             cv2.resize(img[sb_y0:sb_y1, sb_x0:sb_x1], (W, split_bot_h), interpolation=cv2.INTER_AREA)])
            if move:
                pic = tail_move(pic, i / fps, last_word, t_card, duration, split_top_h * 0.5)
            canvas[topbar:topbar + pic.shape[0]] = pic
            return canvas
        if topbar and not (i < len(fit) and fit[i]):
            x = int(min(max(int(x0[i]) + CROP_W // 2 - bar_w // 2, 0), rf.SRC_W - bar_w))
            src = img[tb_y:tb_y + int(round(vid_h / tb_scale)), x:x + bar_w]
            pic = cv2.resize(src, (W, vid_h), interpolation=cv2.INTER_LANCZOS4)
            if move:
                pic = tail_move(pic, i / fps, last_word, t_card, duration, vid_h * 0.3)
            canvas[topbar:topbar + vid_h] = pic
            return canvas
        if i < len(fit) and fit[i]:
            bg = cv2.resize(img[:, (rf.SRC_W - CROP_W) // 2:(rf.SRC_W + CROP_W) // 2], (W // 8, H // 8), interpolation=cv2.INTER_AREA)
            bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), 6), (W, H), interpolation=cv2.INTER_LINEAR)
            bg = (bg * 0.45).astype(np.uint8)
            bg[band_y:band_y + band_h] = cv2.resize(img, (W, band_h), interpolation=cv2.INTER_AREA)
            if move:
                bg = tail_move(bg, i / fps, last_word, t_card, duration, H * 0.4)
            return bg
        x = int(x0[i])
        out = cv2.resize(img[:, x:x + CROP_W], (W, H), interpolation=cv2.INTER_LANCZOS4)
        if move:
            out = tail_move(out, i / fps, last_word, t_card, duration, H * 0.35)
        return out

    def run(f0, f1, pos, enc_f0):
        """Frames f0..f1 through one encoder; `pos` = the next source frame the reader will give. Returns the file."""
        proc, target = encoder(enc_f0, f1 - f0)
        while pos < f0:                                  # frames of other pieces: decoded and dropped, never drawn
            cap.grab()
            if split:
                split_cap.grab()
            pos += 1
        for i in range(f0, f1):
            ok, img = cap.read()
            if not ok:
                break
            proc.stdin.write(picture(i, img).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            sys.exit("ffmpeg failed, see " + log.name)
        return target

    if machine is None:
        partial = run(0, a["n"], 0, None)
        cap.release()
        log.close()
        os.replace(partial, base)
        variants(sermon, name)
        return
    m, of = machine
    parts = part_ranges(a["n"], fps)
    mine = [p for k, p in enumerate(parts) if k % of == m]
    os.makedirs(os.path.join(work, "parts"), exist_ok=True)
    # the loop seam fades the clip's very first finished frame in over its last 0.6 s: a machine that holds that
    # stretch makes the first piece's base too (the same encode the first piece's own machine does), to take it from
    seam = s.get("loop_seam", True) and any(f1 / fps > duration - 0.6 for _, f1 in mine)
    todo = sorted(set(mine) | ({parts[0]} if seam else set()))
    pos, made = 0, {}
    for f0, f1 in todo:
        partial = run(f0, f1, pos, f0)
        pos = f1
        made[f0] = part_file(work, name, f0, base=True)
        os.replace(partial, made[f0])
    cap.release()
    log.close()
    first = os.path.join(work, name + "_first.png")
    if seam:
        pl.run(["ffmpeg", "-y", "-v", "error", "-i", made[parts[0][0]], "-frames:v", "1", first])
    for f0, f1 in mine:
        variants(sermon, name, part=(f0, f1, a["n"], fps))
    print(f"PARTS {name}: machine {m + 1} of {of} made {len(mine)} of {len(parts)} pieces")


def base_audio(clip, duration):
    """The clip's sound as the base render makes it: loudness set to -14 LUFS from a measured first pass, the tail
    faded over its last second. One filter chain ("[1:a]...[aout]") used by the whole render and by `join`."""
    loud = xf.measure_loudness(clip)
    loudnorm = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={loud['input_i']}:measured_TP={loud['input_tp']}:"
                f"measured_LRA={loud['input_lra']}:measured_thresh={loud['input_thresh']}:"
                f"offset={loud['target_offset']}:linear=true")
    # soft-loop ending (decisions.md): the last line lands, a short natural pause, then a 0.3 s audio fade
    # let it land (the editor, 2026-09-27): the tail holds the pause / the congregation's response, faded over 1 s
    fade = f"afade=t=out:st={max(0.0, duration - 1.0):.3f}:d=1.0"
    return f"[1:a]{loudnorm},{fade},aresample=48000[aout]"


END_CTA = "Follow for a daily portion of the Word."


def card_start(s, last, dur):
    """When the end card begins: as the punch line dissolves (its 0.22 s fade overlaps the card's first moments), so
    there is no empty frozen beat between them (the editor 2026-10-08: "make it seamless"); at most the last 3 s."""
    pk = s.get("punch")
    after = (0.12 + pk.get("dur", 1.9) - 0.25) if pk else 0.15
    return max(last + after, dur - 3.0)


def tail_move(img, t, t0, tc, t1, cy):
    """The seamless ending (the editor 2026-10-08: the static picture and the logo felt disconnected). From the last word
    the picture keeps moving: one slow push-in (quicker at the start, so the camera is already moving when the live
    footage ends and the hold freezes) that keeps drifting under the end card to the last frame, and from the card's start a soft blur grows so
    the speaker melts into the background as the logo forms. Picture only: subtitles, punch and headline stay sharp."""
    if t < t0:
        return img
    h, w = img.shape[:2]
    p = max(0.0, min(1.0, (t - t0) / max(0.1, t1 - t0)))
    k = 1 + 0.12 * (0.55 * p + 0.45 * (1 - (1 - p) ** 2))   # never stops: a steady drift under the settled logo
    m = np.float32([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * cy]])
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b = max(0.0, min(1.0, (t - tc) / 0.9))
    if b > 0:
        out = cv2.GaussianBlur(out, (0, 0), 0.1 + 9 * (1 - (1 - b) ** 3))
    return out


def end_card(work, name, start, dur, fps, opts=None):
    """Branded end card over the closing pause (the editor 2026-10-07: "always end our content with a motion graphics of
    portion media logo and name coming together and a follow for more"). Adds no length: it plays inside the pause
    after the last word (end cards that add seconds cost completion rate). The mark slides in from the left and the
    wordmark from the right, they glide together and settle, a Gilt rule draws, then the CTA fades in.
    Writes RGBA frames to work/pm_layers/endcard_<name>/ and returns that folder."""
    folder = os.path.join(work, "pm_layers", f"endcard_{name}")
    os.makedirs(folder, exist_ok=True)
    for f in glob.glob(os.path.join(folder, "*.png")):
        os.remove(f)
    logo_dir = os.path.join(BRAND, "assets", "logo")
    mark = Image.open(os.path.join(logo_dir, "symbol", "portion-media_symbol_full-colour_on-dark@512w.png")).convert("RGBA")
    word = Image.open(os.path.join(logo_dir, "wordmark", "portion-media_wordmark_full-colour_on-dark@1600w.png")).convert("RGBA")
    mark = mark.resize((230, int(mark.height * 230 / mark.width)), Image.LANCZOS)
    word = word.resize((600, int(word.height * 600 / word.width)), Image.LANCZOS)
    gap = 34
    x_mark = (W - (mark.width + gap + word.width)) // 2
    x_word = x_mark + mark.width + gap
    cy = 860                                                   # lockup centre line, inside every platform's safe zone
    opts = opts if isinstance(opts, dict) else {}
    veil = int(opts.get("veil", 150))                 # light: the speaker stays visible, so it does not feel "over" (standard 2026-10-08)
    follow = opts.get("follow", END_CTA)             # always the brand line (the editor 2026-10-08: no topic-specific follow lines)
    question = opts.get("question")                  # one take-away question in our voice (never "comment below")
    qfont = font("Literata-SemiBoldItalic.ttf", 60)
    # the line stays inside the side safe zones (2026-10-12: 1047 px ran to the edges): a long line is set a little
    # smaller (down to 50 px) rather than wrapped, which would run into the name label above
    qsize = 60
    while question and qfont.getlength(question) > W - 160 and qsize > 50:
        qsize -= 1
        qfont = font("Literata-SemiBoldItalic.ttf", qsize)
    if question and qfont.getlength(question) > W - 160:
        sys.exit(f"end-card line too wide even at {qsize}px ({qfont.getlength(question):.0f} px > {W - 160}): {question!r}")
    cta = font("Figtree-SemiBold.ttf", 50)
    ease = lambda p: 1 - (1 - p) ** 3
    glide = lambda p: 1 - (1 - p) ** 4                          # fast in, long soft landing: the two halves meet and settle
    clamp = lambda v: max(0.0, min(1.0, v))
    n = max(1, int(round(dur * fps)))
    for i in range(n):
        t = i / fps
        img = Image.new("RGBA", (W, H), HEARTWOOD_RGB + (int(veil * ease(clamp(t / 0.7))),))
        bg, img = img, Image.new("RGBA", (W, H), (0, 0, 0, 0))   # the lockup is drawn on its own layer, then breathes
        p = clamp((t - 0.15) / 1.0)
        if p > 0:
            a = int(255 * ease(clamp(p / 0.45)))
            # 2026-10-08 seamless: 150 px of travel, fading in as they meet (flying in from the screen edges felt
            # like a second, separate event after the speaker froze)
            for im, x_end, x_from in ((mark, x_mark, x_mark - 150), (word, x_word, x_word + 150)):
                layer = im.copy()
                layer.putalpha(layer.getchannel("A").point(lambda v: v * a // 255))
                x = int(x_from + (x_end - x_from) * glide(p))
                img.alpha_composite(layer, (x, cy - im.height // 2))
        d = ImageDraw.Draw(img)
        q = clamp((t - 0.95) / 0.35)
        if q > 0:
            half = int(130 * ease(q))
            d.line((W // 2 - half, cy + 120, W // 2 + half, cy + 120), fill=GOLD_RGB + (255,), width=4)
        r = clamp((t - 1.1) / 0.4)
        if r > 0:
            d.text((W // 2, cy + 160), follow, font=cta, fill=LINEN_RGB + (int(255 * ease(r)),), anchor="ma")
        u = clamp((t - 0.25) / 0.45)
        if question and u > 0:
            d.text((W // 2, cy - 205), question, font=qfont, fill=GOLD_RGB + (int(255 * ease(u)),), anchor="ma")
        # once it has settled the lockup keeps a slow 3% grow to the last frame, so nothing on screen ever freezes
        # (2026-10-08 seamless ending; under the blur the push-in alone no longer reads as movement)
        k = 1 + 0.03 * clamp((t - 0.6) / max(0.1, dur - 0.6))
        if k > 1:
            img = img.transform((W, H), Image.AFFINE, (1 / k, 0, W / 2 * (1 - 1 / k), 0, 1 / k, cy * (1 - 1 / k)), Image.BICUBIC)
        bg.alpha_composite(img)
        img = bg
        img.save(os.path.join(folder, f"{i:04d}.png"))
    return folder


def variants(sermon, name, part=None):
    """The finished clip: base render + progress bar + the Portion Media logo at the bottom, one file for every
    platform (the editor, 2026-09-26: one branded file instead of per-platform handle rows).
    part=(f0, f1, n, fps): the same for one piece of a clip rendered over several machines (see render): picture
    only, every timed layer placed by the piece's real time in the clip; `join` adds the sound."""
    work = os.path.join(sermon, "work")
    base, clip = os.path.join(work, name + "_base.mp4"), os.path.join(work, name + "_cut.mp4")
    out_dir = os.path.join(sermon, "clips")
    os.makedirs(out_dir, exist_ok=True)
    if part:
        f0, f1, n_all, fps_all = part
        src, dur = part_file(work, name, f0, base=True), n_all / fps_all
        t_end = f1 / fps_all
        count = f1 - f0
        head = f"[0:v]setpts=round(PTS+{f0 / fps_all:.9f}/TB),split[pa][pb]"
    else:
        # the length every timed layer is placed by comes from the planned frames, as in a shared render (the file's own
        # length can differ by a frame, which moved the progress bar, the end card and the loop seam)
        tr = os.path.join(work, name + ".track.npz")
        dur, count = clip_seconds(base), None
        if os.path.exists(tr):
            z = np.load(tr)
            count = int(z["n"])
            dur = count / float(z["fps"])
        src, t_end, head = base, None, "[0:v]split[pa][pb]"
    # progress bar between subtitles and logo: faint Linen track, Gilt fill growing with time
    # (the editor 2026-09-25: the hook plays twice, so show that the clip is moving on, not looping)
    bw, bh, bx, by = SAFE["right"] - SAFE["left"], 6, SAFE["left"], 1164
    progress = (f"{head};[pb]crop={bw}:{bh}:{bx}:{by},drawbox=0:0:{bw}:{bh}:0xEEF0EA@0.26:fill,"
                f"format=rgba[track];color=c=0xE3A93B:s={bw}x{bh}:r=30,format=rgba[fill];"
                f"[track][fill]overlay=x='-{bw}+{bw}*t/{dur:.3f}':y=0:shortest=1[bar];[pa][bar]overlay={bx}:{by}[pv]")
    logo = Image.open(os.path.join(BRAND, "assets", "video",
                                   f"{BUG}@{300 if BUG.startswith('bug_wordmark') else 360}w.png")).convert("RGBA")
    # a soft Heartwood pill behind the logo keeps it legible on light clothing (Oyedepo in white, 2026-09-27)
    px, py = 22, 10
    pill = Image.new("RGBA", (logo.width + 2 * px, logo.height + 2 * py), (0, 0, 0, 0))
    ImageDraw.Draw(pill).rounded_rectangle((0, 0, pill.width - 1, pill.height - 1), radius=pill.height // 2,
                                           fill=HEARTWOOD_RGB + (150,))
    pill.alpha_composite(logo, (px, py))
    bug = os.path.join(work, name + "_bug.png")
    pill.save(bug)
    bw_px, bh_px = pill.size
    bug_x, bug_y = (W - bw_px) // 2, SAFE["bottom"] - bh_px - 2
    out = part_file(work, name, part[0]) if part else os.path.join(out_dir, f"{name}.mp4")
    graph = f"{progress};[pv][1:v]overlay={bug_x}:{bug_y}:shortest=1[bv]"
    extra, top, n_in = [], "bv", 2
    audio = ["-an"] if part else ["-map", "0:a", "-c:a", "copy"]
    _, s = load_snippet(sermon, name)
    if s.get("end_card", True):
        # starts just after the last spoken word, never over speech; at most the last 3 s
        fps = float(eval(pl.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                                 "-of", "csv=p=0", src]).stdout.strip()))
        last = max(w["end"] for w in json.load(open(os.path.join(work, name + ".final.json"), encoding="utf-8"))["words"])
        start = card_start(s, last, dur)
        if dur - start < 1.2 and not part:
            print(f"END CARD: only {dur - start:.2f}s of pause after the last word; add \"hold\" for a full card")
        if dur - start > 0.5:
            graph = graph.replace("[pv][1:v]overlay", f"[1:v]format=rgba,fade=t=out:st={start + 0.3:.3f}:d=0.6:alpha=1[bug];[pv][bug]overlay")
            if not part or t_end > start:             # a piece that ends before the card has nothing of it to draw
                folder = end_card(work, name, start, dur - start, fps, s.get("end_card"))
                extra = ["-framerate", f"{fps:g}", "-i", os.path.join(folder, "%04d.png")]
                graph += f";[{n_in}:v]setpts=PTS+{start:.3f}/TB[ec];[bv][ec]overlay=0:0:eof_action=pass[be]"
                top, n_in = "be", n_in + 1
            # the sonic logo (tools/sonic_logo.py) is timed to the card: whoosh as the halves glide, chime at the lock
            sonic = os.path.join(BRAND, "assets", "audio", "portion_sonic_logo.wav")
            if os.path.exists(sonic) and not part:
                extra += ["-i", sonic]
                graph += ";" + sonic_mix(n_in, 0, start)
                n_in += 1
                audio = ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    # s["loop_seam"]: the clip's own first frame fades in over the last 0.6 s, so the platform's replay looks continuous
    # (rewatches are a strong ranking signal; the editor 2026-10-08 asked for endings that make people stay)
    if s.get("loop_seam", True) and (not part or t_end > dur - 0.6):
        first = os.path.join(work, name + "_first.png")
        if not part:
            pl.run(["ffmpeg", "-y", "-v", "error", "-i", base, "-frames:v", "1", first])
        extra += ["-loop", "1", "-t", f"{dur:.3f}", "-i", first]
        graph += (f";[{n_in}:v]format=rgba,fade=t=in:st={dur - 0.6:.3f}:d=0.6:alpha=1[ls];"
                  f"[{top}][ls]overlay=0:0:enable='gte(t,{dur - 0.6:.3f})'[bl]")
        top = "bl"
    graph += f";[{top}]format=yuv420p{',setpts=PTS-STARTPTS' if part else ''}[o]"
    r = pl.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", os.path.abspath(src), "-loop", "1",
                "-i", os.path.abspath(bug), *extra, "-filter_complex", graph, "-map", "[o]", *audio[:2], *(["-frames:v", str(count)] if count else []), "-c:v", "libx264",
                "-preset", "medium", "-crf", "18", "-profile:v", "high", *audio[2:], "-movflags", "+faststart",
                os.path.abspath(out)])
    if part:
        if not os.path.exists(out) or os.path.getsize(out) < 1000:
            sys.exit(f"piece {part[0]} failed: " + ((getattr(r, "stderr", "") or "")[-600:]))
        return
    r = pl.verify(sermon, out, clip)
    print(("DONE " if r["ok"] else "CHECK ") + f"{out} | {r['size']} | {r['duration']}s | {r['mb']}MB | {r['lufs']} LUFS | sheet: {r['sheet']}")


def sonic_mix(k, a, start):
    """Filter chain: input k (the sonic logo) laid over audio input a from `start` s, as "[a]"."""
    ms = int(start * 1000)
    return (f"[{k}:a]aresample=48000,adelay={ms}|{ms}[sl];[{a}:a]aresample=48000[da];"
            f"[da][sl]amix=inputs=2:duration=first:normalize=0[a]")


def setup(sermon, name):
    """What a split render needs made once, on the machine that has the motion tools: the animated hook bar."""
    _, s = load_snippet(sermon, name)
    work = os.path.join(sermon, "work")
    saved = np.load(os.path.join(work, name + ".track.npz"))
    n, fps = int(saved["n"]), float(saved["fps"])
    os.makedirs(os.path.join(work, "pm_layers"), exist_ok=True)
    if motion_hook(s):
        hook_bar(work, name, s, fps)
    print(f"SETUP {name}: {n} frames at {fps:g} fps, {len(part_ranges(n, fps))} pieces")


def join(sermon, name):
    """The pieces every machine made (work/parts/) put together without re-encoding, plus the clip's sound, made
    here once for the whole clip by the same two steps the whole render uses (base sound, then the sonic logo)."""
    _, s = load_snippet(sermon, name)
    work = os.path.join(sermon, "work")
    clip = os.path.join(work, name + "_cut.mp4")
    saved = np.load(os.path.join(work, name + ".track.npz"))
    n, fps = int(saved["n"]), float(saved["fps"])
    dur = n / fps
    parts = part_ranges(n, fps)
    files = [part_file(work, name, f0) for f0, _ in parts]
    gone = [f for f in files if not os.path.exists(f)]
    if gone:
        sys.exit(f"{len(gone)} of {len(parts)} pieces are missing (first: {os.path.basename(gone[0])})")
    for f, (f0, f1) in zip(files, parts):
        got = pl.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", f]).stdout.strip()
        if got.strip(",") != str(f1 - f0):
            sys.exit(f"piece {f0} has {got} frames, not {f1 - f0}")
    lst = os.path.join(work, "parts", name + ".txt")
    open(lst, "w", encoding="utf-8").write("".join("file '" + os.path.abspath(f).replace("\\", "/") + "'\n" for f in files))
    snd = os.path.join(work, name + "_base_audio.mp4")
    pl.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", clip, "-i", clip, "-filter_complex",
            base_audio(clip, dur), "-map", "[aout]", "-t", f"{dur:.6f}", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", snd])
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", snd]
    audio = ["-map", "1:a", "-c:a", "copy"]
    if s.get("end_card", True):
        last = max(w["end"] for w in json.load(open(os.path.join(work, name + ".final.json"), encoding="utf-8"))["words"])
        start = card_start(s, last, dur)
        sonic = os.path.join(BRAND, "assets", "audio", "portion_sonic_logo.wav")
        if dur - start > 0.5 and os.path.exists(sonic):
            cmd += ["-i", sonic, "-filter_complex", sonic_mix(2, 1, start)]
            audio = ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    out_dir = os.path.join(sermon, "clips")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.mp4")
    pl.run(cmd + ["-map", "0:v", "-c:v", "copy", *audio, "-t", f"{dur:.6f}", "-movflags", "+faststart", os.path.abspath(out)])
    r = pl.verify(sermon, out, clip)
    print(("DONE " if r["ok"] else "CHECK ") + f"{out} | {r['size']} | {r['duration']}s | {r['mb']}MB | {r['lufs']} LUFS | sheet: {r['sheet']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["cut", "transcribe", "words", "frame", "audit", "render", "variants", "setup", "parts", "join"])
    ap.add_argument("sermon")
    ap.add_argument("name")
    ap.add_argument("--machine", type=int, default=0, help="parts: this machine's number, from 0")
    ap.add_argument("--of", type=int, default=1, help="parts: how many machines share the clip")
    a = ap.parse_args()
    if a.cmd == "parts":
        render(a.sermon, a.name, machine=(a.machine, a.of))
    else:
        {"cut": cut, "transcribe": transcribe, "words": words, "frame": frame, "audit": audit, "render": render,
         "variants": variants, "setup": setup, "join": join}[a.cmd](a.sermon, a.name)
