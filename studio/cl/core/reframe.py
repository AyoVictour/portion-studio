"""Face-tracking vertical reframe (1080x1920) in the Studio X brand system.

  python reframe.py --episode 'podcasts/<Title>' --name <Name> [--out file.mp4] [--analyse-only]

1. analyse  every frame: colour histogram (shot cuts); every 2nd frame: split-screen divider + faces (YuNet)
2. shots    cuts from histogram jumps, plus the known jump-cut joins from snippets.json
3. layout   per shot: "split" (two cameras side by side) -> two stacked cards, one face each; else "single"
4. track    per shot, like a camera operator: hold still while the face stays inside a dead zone,
            glide (eased, speed-limited) to re-centre only when it drifts out, then hold again.
5. render   compose frames in Python, pipe to ffmpeg: full-bleed video + centred logo pill (or, with
            CL_VERTICAL_LOOK=card, wordmark + X pill), the proofread subtitles, -14 LUFS

Input is the same work/<Name>_cut.mp4 and work/<Name>.final.json the 4:5 render uses.
"""
import os
import sys
import json
import argparse
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import brand_theme as bt
import x_formatter as xf

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(ROOT, "assets", "models", "face_detection_yunet_2023mar.onnx")

W, H = 1080, 1920
# "full" (the standard, approved by the editor 2026-09-27): full-bleed video, no card or header, the Studio X logo in a
# pill centred under the subtitles (like Portion Media's). CL_VERTICAL_LOOK=card gives the old look (brand header +
# rounded video card + "Follow @handle on X" pill).
LOOK = os.environ.get("CL_VERTICAL_LOOK", "full")
if LOOK == "full":
    HEADER, FOOTER = 0, H
    MARGIN, GAP, RADIUS = 0, 0, 0
else:
    HEADER, FOOTER = 300, 1790              # the video "stage" sits between these
    MARGIN, GAP, RADIUS = 20, 14, 26
SW, SH = W - 2 * MARGIN, FOOTER - HEADER    # stage 1040 x 1490 (full: 1080 x 1920)
PH = (SH - GAP) // 2                        # split: two cards of 1040 x 738 (full: 1080 x 960)
SRC_W, SRC_H = 1920, 1080
HALF = SRC_W // 2
SINGLE_CW = int(round(SRC_H * SW / SH / 2) * 2)   # source crop width for a single card (754; full: 608)
if LOOK == "full":
    # subtitles on the chest, logo pill just below them; in a split the pill sits on the join between the two panels
    SUB_Y = {"single": 1105, "split": 870}
    LOGO_Y = {"single": 1215, "split": PH}  # pill centre
    # "splitb" (2026-09-28): a split whose top face would sit under the headline (people seated high in a wide shot,
    # e.g. Shekel Mobility) stacks both panels below a brand band that holds the headline instead
    BAND_TOP = 440
    PHB = (H - BAND_TOP) // 2               # two 1080 x 740 panels
    SUB_Y["splitb"], LOGO_Y["splitb"] = BAND_TOP + PHB - 90, BAND_TOP + PHB
    FACE_CLEAR_Y = 520                      # a top-panel face centre above this line would be covered by the text zone
else:
    SUB_Y = {"single": HEADER + int(SH * 0.80), "split": HEADER + PH + GAP // 2}

DET_W, DET_H = 640, 360
SEAM_THRESHOLD = 4.0          # divider edge strength vs neighbouring columns (real dividers score ~7)
SEAM_BAND = (560, 1360)       # look for a split-screen divider in the middle of the frame
CUT_THRESHOLD = 0.35          # Bhattacharyya distance between consecutive frame histograms
MIN_SHOT = 0.3                # seconds
DEADZONE = 0.12               # face may drift this fraction of the crop size before the "operator" reframes
SETTLE = 0.25                 # ...then glides until the face is back within this fraction of the dead zone
EASE = 0.08                   # glide easing per frame
MAX_PAN = 320                 # source pixels per second, never faster
HEAD_TOP = 0.85               # top of the head is ~0.85 face-heights above the face centre
HEADROOM = 0.07               # gap between the card edge and the top of the head
# full look: the headline sits over the top panel, so frame that head lower (clamped by what the source allows)
PANEL_HEADROOM = {"top": 0.50, "bottom": HEADROOM} if LOOK == "full" else {"top": HEADROOM, "bottom": HEADROOM}
TWO_SHOT_GAP = 0.30           # two faces this far apart (fraction of frame width) can't share one 9:16 crop
TWO_SHOT_SHARE = 0.5          # ...in at least this share of the shot's sampled frames
# full look, single shots: a face centred above this output line has its eyes under the headline shade (Opeyemi Awoyemi,
# 2026-10-21, framed high in a tight close-up), so the picture slides down by up to MAX_DROP px, the top filled by the
# brand background behind the headline
FACE_LINE = 640
MAX_DROP = 380


def fit(frame):
    """Every source frame as SRC_W x SRC_H, aspect kept (scale to cover, centre crop): all crop maths assume 1920x1080,
    and a 720p download (2026-10-21) or a 1920x1012 stream (Adeniyi) otherwise came out squeezed and off-centre."""
    h, w = frame.shape[:2]
    if (w, h) == (SRC_W, SRC_H):
        return frame
    s = max(SRC_W / w, SRC_H / h)
    big = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_CUBIC)
    y, x = (big.shape[0] - SRC_H) // 2, (big.shape[1] - SRC_W) // 2
    return big[y:y + SRC_H, x:x + SRC_W]


# ---------- 1. analyse ----------

def analyse(clip):
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS)
    det = cv2.FaceDetectorYN.create(MODEL, "", (DET_W, DET_H), 0.6, 0.3, 5000)
    scale = SRC_W / DET_W
    hists, seams, faces = [], [], {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = fit(frame)
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hist = cv2.calcHist([cv2.cvtColor(small, cv2.COLOR_BGR2HSV)], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hists.append(cv2.normalize(hist, hist))
        if i % 2 == 0:
            g = cv2.cvtColor(frame[::4, SEAM_BAND[0]:SEAM_BAND[1]], cv2.COLOR_BGR2GRAY).astype(np.float32)
            step = np.abs(np.diff(g, axis=1)).mean(axis=0)
            ratio = step / (np.convolve(step, np.ones(15) / 15, mode='same') + 1.0)
            x = int(np.argmax(ratio))
            seams.append((i, SEAM_BAND[0] + x + 1, float(ratio[x])))   # divider sits between column x and x+1
            _, found = det.detect(cv2.resize(frame, (DET_W, DET_H), interpolation=cv2.INTER_AREA))
            faces[i] = [] if found is None else [
                {"cx": float((f[0] + f[2] / 2) * scale), "cy": float((f[1] + f[3] / 2) * scale),
                 "w": float(f[2] * scale), "h": float(f[3] * scale), "s": float(f[-1])} for f in found]
        i += 1
    cap.release()
    return {"fps": fps, "n": i, "hists": hists, "seams": seams, "faces": faces}


# ---------- 2. shots ----------

def find_shots(a, forced_frames):
    n, fps = a["n"], a["fps"]
    cuts = {0} | {f for f in forced_frames if 0 < f < n}
    for i in range(1, n):
        if cv2.compareHist(a["hists"][i - 1], a["hists"][i], cv2.HISTCMP_BHATTACHARYYA) > CUT_THRESHOLD:
            cuts.add(i)
    merged = []
    for c in sorted(cuts):
        if not merged or c - merged[-1] >= MIN_SHOT * fps:
            merged.append(c)
    if len(merged) > 1 and n - merged[-1] < MIN_SHOT * fps:     # a flash of a few frames at the end: keep the previous shot
        merged.pop()
    return list(zip(merged, merged[1:] + [n]))


# ---------- 3. layout ----------

def two_shot_middle(sampled):
    """One wide camera holding two people, with no split-screen divider (episode 2 is shot this way).
    A 9:16 crop cannot keep both, and tracking the larger face swings between them and parks on the
    background in between, so the frame is halved and the two halves are stacked like a split screen."""
    middles = [(a["cx"] + b["cx"]) / 2
               for fs in sampled if len(fs) >= 2
               for a, b in [sorted(fs, key=lambda f: f["w"] * f["h"], reverse=True)[:2]]
               if abs(a["cx"] - b["cx"]) >= TWO_SHOT_GAP * SRC_W]
    if not sampled or len(middles) / len(sampled) < TWO_SHOT_SHARE:
        return None
    middle = int(np.median(middles))
    return middle if 0.3 * SRC_W <= middle <= 0.7 * SRC_W else None


def classify(a, start, end):
    sampled = [a["faces"][i] for i in range(start, end) if i in a["faces"]]
    s = [(x, r) for i, x, r in a["seams"] if start <= i < end]
    if not s:
        middle = two_shot_middle(sampled)
        return ("split", 0.0, 0.0, middle) if middle else ("single", 0.0, 0.0, HALF)
    xs, rs = np.array([v[0] for v in s]), np.array([v[1] for v in s])
    sx, strength = int(np.median(xs)), float(np.median(rs))
    steady = np.mean(np.abs(xs - sx) <= 3)                         # same divider position all shot long
    both = float(np.mean([any(f["cx"] < sx for f in fs) and any(f["cx"] >= sx for f in fs) for fs in sampled])) if sampled else 0.0
    if strength > SEAM_THRESHOLD and steady > 0.8 and both >= 0.3:
        return "split", strength, both, sx
    middle = two_shot_middle(sampled)
    return ("split", strength, both, middle) if middle else ("single", strength, both, sx)


# ---------- 4. track ----------

def operator_track(points, start, end, default, crop_size, fps, lo, hi):
    """Camera-operator tracking. points: {frame: face centre}. Returns one crop centre per frame.

    Hold perfectly still while the face stays inside the dead zone; when it drifts out, glide (eased,
    speed-limited) until it is re-centred, then hold again. No constant micro-drift, no whip pans.
    """
    frames = np.arange(start, end)
    keys = sorted(k for k in points if start <= k < end)
    target = np.interp(frames, keys, [points[k] for k in keys]) if keys else np.full(len(frames), float(default))
    sigma = max(1.0, 0.25 * fps)                                  # remove detector wobble
    k = np.arange(-int(3 * sigma), int(3 * sigma) + 1)
    kernel = np.exp(-k ** 2 / (2 * sigma ** 2)); kernel /= kernel.sum()
    target = np.clip(np.convolve(np.pad(target, len(k) // 2, mode="edge"), kernel, mode="valid"), lo, hi)

    dead, settle, step = DEADZONE * crop_size, SETTLE * DEADZONE * crop_size, MAX_PAN / fps
    cam = np.empty_like(target)
    c = float(np.median(target[:max(1, int(fps))]))             # frame the first second, then hold
    moving = False
    for i, goal in enumerate(target):
        if not moving and abs(goal - c) > dead:
            moving = True
        if moving:
            c += float(np.clip((goal - c) * EASE, -step, step))
            if abs(goal - c) < settle:
                moving = False
        cam[i] = c
    return np.clip(cam, lo, hi)


def plan(a, shots):
    fps, plans = a["fps"], []
    for start, end in shots:
        layout, seam, both, sx = classify(a, start, end)
        base = {"start": start, "end": end, "layout": layout, "seam": seam, "both": both}
        if layout == "single":
            pts = {i: max(fs, key=lambda f: f["w"] * f["h"])["cx"]         # primary = largest face
                   for i, fs in a["faces"].items() if start <= i < end and fs}
            cx = operator_track(pts, start, end, SRC_W / 2, SINGLE_CW, fps, SINGLE_CW / 2, SRC_W - SINGLE_CW / 2)
            ys = [max(fs, key=lambda f: f["w"] * f["h"])["cy"] for i, fs in a["faces"].items() if start <= i < end and fs]
            drop = int(np.clip(FACE_LINE - np.median(ys) * SH / SRC_H, 0, MAX_DROP)) if LOOK == "full" and ys else 0
            plans.append({**base, "x0": (cx - SINGLE_CW / 2).round().astype(int), "faces_found": len(pts), "drop": drop})
            continue
        # split screen: each camera panel becomes its own card, left panel on top
        entry = {**base, "divider": sx}
        panels, top_faces = split_panels(a, start, end, sx, PH, PANEL_HEADROOM)
        if LOOK == "full" and top_faces and np.median(top_faces) < FACE_CLEAR_Y:
            panels, _ = split_panels(a, start, end, sx, PHB, {"top": HEADROOM, "bottom": HEADROOM})
            entry["layout"] = "splitb"
        entry.update(panels)
        plans.append(entry)
    if LOOK == "full" and any(p["layout"] == "splitb" for p in plans):
        for p in plans:                     # one split look per clip: no jumping between band and no band
            if p["layout"] == "split":
                panels, _ = split_panels(a, p["start"], p["end"], p["divider"], PHB, {"top": HEADROOM, "bottom": HEADROOM})
                p.update(panels)
                p["layout"] = "splitb"
    return plans


def split_panels(a, start, end, sx, ph, headroom):
    """Crop plan for the two panels of a split shot, each ph tall. Also returns where the top panel's face centres
    land in the output (y within the panel), to tell whether the headline would cover them."""
    out, top_faces = {}, []
    for side, (x0, x1) in {"top": (0, sx - 2), "bottom": (sx + 2, SRC_W)}.items():
        ch = min(SRC_H, int(round((x1 - x0) * ph / SW)))
        pts, centres = {}, {}
        for i, fs in a["faces"].items():
            inside = [f for f in fs if x0 <= f["cx"] < x1] if start <= i < end else []
            if inside:
                f = max(inside, key=lambda f: f["w"] * f["h"])
                head_top = f["cy"] - HEAD_TOP * f["h"]                     # hair sits above the face box
                pts[i] = head_top - headroom[side] * ch                    # frame the head just below the card edge
                centres[i] = f["cy"]
        y0 = operator_track(pts, start, end, (SRC_H - ch) / 2, ch, a["fps"], 0, SRC_H - ch)
        out[side] = {"x0": x0, "x1": x1, "h": ch, "y0": y0.round().astype(int)}
        if side == "top":
            top_faces = [(c - y0[i - start]) * ph / ch for i, c in centres.items()]
    return out, top_faces


# ---------- 5. render ----------

def gradient(w, h):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    top, bottom = np.array(bt.TOP, np.float32), np.array(bt.BOTTOM, np.float32)
    rgb = (top + (bottom - top) * t[..., None]).repeat(w, axis=1)
    return Image.fromarray(rgb.astype(np.uint8), "RGB").convert("RGBA")


def build_background(layout):
    bg = gradient(W, H)
    mark = bt.fit_height(Image.open(os.path.join(bt.BRAND, "studiox_mark_white.png")).convert("RGBA"), 2100)
    mark.putalpha(mark.getchannel("A").point(lambda v: v * 0.06))
    bg.alpha_composite(mark, ((W - mark.width) // 2 + 160, (H - mark.height) // 2))
    shadow = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(shadow)
    for x0, y0, w, h in cards(layout):
        draw.rounded_rectangle((x0, y0 + 14, x0 + w, y0 + h + 14), RADIUS, fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(24))
    bg.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (W, H), 0)] * 3, shadow)))
    return cv2.cvtColor(np.array(bg.convert("RGB")), cv2.COLOR_RGB2BGR)


def build_full_foreground():
    """Full look: only a soft navy shade at the top so the headline and label read over the video."""
    # solid enough behind the text (to y 420) to read on a white office wall, then a short fade, so eyes in a tightly
    # framed close-up (head high in the source, e.g. ProForce 2026-09-28) are not darkened
    alpha = np.zeros((H, W), np.uint8)
    alpha[:420] = 195
    alpha[420:530] = (195 * (1 - np.linspace(0, 1, 110, dtype=np.float32)) ** 1.5)[:, None].astype(np.uint8)
    shade = Image.new("RGBA", (W, H), (10, 20, 44, 0))
    shade.putalpha(Image.fromarray(alpha, "L"))
    return shade


CHIP_Y = 432                                # top of the time-cue chip, just under the label
END_FADE = 1.0                              # seconds of audio fade at the end of every vertical


def watermark_pill(handle):
    """Watermark (the editor, 2026-09-28): "Follow us on [X logo] @handle" for the whole video, no logo, so a downloaded or
    reshared copy still says where to find us."""
    semi = ImageFont.truetype(os.path.join(bt.FONTS, "Poppins-SemiBold.ttf"), 38)
    bold = ImageFont.truetype(os.path.join(bt.FONTS, "Poppins-ExtraBold.ttf"), 38)
    return pill_arrays([("Follow us on ", semi), bt.x_logo(34, (255, 255, 255)), (handle, bold)])


def pill_arrays(parts, h=72, pad=28, gap=12):
    """A translucent navy pill with images and (text, font) parts laid out left to right, as BGR + alpha arrays."""
    measure = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    widths = [p.width + gap if isinstance(p, Image.Image) else measure.textlength(p[0], font=p[1]) for p in parts]
    if isinstance(parts[-1], Image.Image):
        widths[-1] -= gap
    w = round(2 * pad + sum(widths))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=bt.TOP + (175,))
    x = pad
    for p, pw in zip(parts, widths):
        if isinstance(p, Image.Image):
            img.alpha_composite(p, (round(x), (h - p.height) // 2))
        else:
            draw.text((x, h // 2), p[0], font=p[1], fill=(255, 255, 255, 255), anchor="lm")
        x += pw
    arr = np.array(img, np.float32)
    return cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), arr[..., 3:] / 255.0


def stamp(canvas, pill, cy):
    rgb, alpha = pill
    h, w = alpha.shape[:2]
    x0, y0 = (W - w) // 2, cy - h // 2
    region = canvas[y0:y0 + h, x0:x0 + w].astype(np.float32)
    canvas[y0:y0 + h, x0:x0 + w] = (rgb * alpha + region * (1 - alpha)).astype(np.uint8)


def cards(layout):
    if layout == "splitb":
        return [(MARGIN, BAND_TOP, SW, PHB), (MARGIN, BAND_TOP + PHB, SW, PHB)]
    if layout == "single":
        return [(MARGIN, HEADER, SW, SH)]
    return [(MARGIN, HEADER, SW, PH), (MARGIN, HEADER + PH + GAP, SW, PH)]


def corner_masks(w, h):
    m = np.array(bt.rounded_mask(w, h, RADIUS), np.float32)[..., None] / 255.0
    r = RADIUS + 2
    return {(y, x): m[y:y + r, x:x + r] for y in (0, h - r) for x in (0, w - r)}


def paste(canvas, card, x0, y0, masks):
    h, w = card.shape[:2]
    region = canvas[y0:y0 + h, x0:x0 + w]
    under = {k: region[k[0]:k[0] + m.shape[0], k[1]:k[1] + m.shape[1]].astype(np.float32) for k, m in masks.items()}
    region[:] = card
    for (y, x), m in masks.items():
        patch = region[y:y + m.shape[0], x:x + m.shape[1]]
        patch[:] = (patch.astype(np.float32) * m + under[(y, x)] * (1 - m)).astype(np.uint8)


def render(episode, name, out, plans, a):
    manifest = json.load(open(os.path.join(episode, "snippets.json"), encoding="utf-8"))
    snippet = next(s for s in manifest["snippets"] if s["name"] == name)
    work = os.path.join(episode, "work")
    clip = os.path.join(work, name + "_cut.mp4")
    words = [w for w in json.load(open(os.path.join(work, name + ".final.json"), encoding="utf-8"))["words"] if w["text"].strip()]
    fps = a["fps"]

    layout_at = np.empty(a["n"], dtype=object)
    for p in plans:
        layout_at[p["start"]:p["end"]] = p["layout"]
    ass_name = name + ".vertical.ass"
    duration = a["n"] / fps
    theme = "vertical_full" if LOOK == "full" else "vertical"
    ass = xf.build_ass(words, snippet["headline"], manifest.get("label", ""), None, duration, theme=theme,
                       sub_y_at=lambda t: SUB_Y[layout_at[min(int(t * fps), a["n"] - 1)]])
    # time cues (playbooks/clip_structure.md): snippets.json "cards": [{"start", "end", "text"}], e.g. "YEARS EARLIER" when
    # the story jumps back after a hook taken from later in the story; a gold chip in a navy box under the label
    # snippets.json "mono": [[start, end], ...] clip seconds shown in black and white (the editor, 2026-10-05: a flash-forward
    # hook in black and white, normal colour when the story starts); subtitles, headline and watermark stay in colour
    mono = [(int(round(a * fps)), int(round(b * fps))) for a, b in snippet.get("mono", [])]
    fade = float(snippet.get("end_fade", END_FADE))
    cards = snippet.get("cards") or []
    if cards:
        chip = (f"Style: Chip,Poppins ExtraBold,34,{xf.HIGHLIGHT},{xf.HIGHLIGHT},&H002C160A,&H002C160A,0,0,0,0,100,100,3,0,"
                f"3,12,0,8,70,70,0,1")
        ass = ass.replace("\n\n[Events]", "\n" + chip + "\n\n[Events]", 1)
        ass += "".join(f"Dialogue: 2,{xf.ass_time(c['start'])},{xf.ass_time(c['end'])},Chip,,0,0,0,,"
                       f"{{\\pos({W // 2},{CHIP_Y})\\fad(250,250)}}{xf.ass_escape(c['text'])}\n" for c in cards)
    open(os.path.join(work, ass_name), "w", encoding="utf-8").write(ass)

    fg_path = os.path.join(work, "brand_layers", f"vertical_{LOOK}_foreground.png")
    os.makedirs(os.path.dirname(fg_path), exist_ok=True)
    if LOOK == "full":
        build_full_foreground().save(fg_path)
    else:
        bt.build_foreground(manifest.get("watermark") or "@handle", size=(W, H), wordmark_top=40, wordmark_h=44,
                            cta_center_y=FOOTER + (H - FOOTER) // 2).save(fg_path)
    pill = watermark_pill(manifest.get("watermark") or "@handle") if LOOK == "full" else None

    layouts = ("single", "split", "splitb") if LOOK == "full" else ("single", "split")
    backgrounds = {k: build_background(k) for k in layouts}
    masks = ({k: {} for k in layouts} if RADIUS == 0
             else {"single": corner_masks(SW, SH), "split": corner_masks(SW, PH)})
    loud = xf.measure_loudness(clip)
    loudnorm = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={loud['input_i']}:measured_TP={loud['input_tp']}:"
                f"measured_LRA={loud['input_lra']}:measured_thresh={loud['input_thresh']}:"
                f"offset={loud['target_offset']}:linear=true")
    rate = xf.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                   "-of", "csv=p=0", clip]).stdout.strip()
    fonts_rel = os.path.relpath(xf.FONTS_DIR, work).replace("\\", "/")
    graph = (f"[0:v]unsharp=5:5:0.45:5:5:0[s];[s][2:v]overlay=0:0:shortest=1,"
             f"subtitles={ass_name}:fontsdir={fonts_rel},format=yuv420p[v];[1:a]{loudnorm},aresample=48000"
             # let the ending land (playbooks/clip_structure.md): the sound fades over the last second, never a dead stop;
             # snippets.json "end_fade" shortens it when the speaker never pauses, so the fade doesn't eat the last words
             f",afade=t=out:st={max(0.0, duration - fade):.3f}:d={fade}[aout]")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", rate, "-i", "-",
           "-i", os.path.abspath(clip), "-loop", "1", "-framerate", rate, "-i", os.path.abspath(fg_path),
           "-filter_complex", graph, "-map", "[v]", "-map", "[aout]", "-shortest",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", os.path.abspath(out)]
    log = open(os.path.join(work, name + ".vertical.ffmpeg.log"), "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log, cwd=work)

    cap = cv2.VideoCapture(clip)
    shot = iter(plans)
    p = next(shot)
    for i in range(a["n"]):
        ok, frame = cap.read()
        if not ok:
            break
        frame = fit(frame)
        while i >= p["end"]:
            p = next(shot)
        k = i - p["start"]
        canvas = backgrounds[p["layout"]].copy()
        if p["layout"] == "single":
            x0 = int(p["x0"][k])
            card = cv2.resize(frame[:, x0:x0 + SINGLE_CW], (SW, SH), interpolation=cv2.INTER_CUBIC)
            drop = p.get("drop", 0)
            paste(canvas, card[:SH - drop], MARGIN, HEADER + drop, masks["single"] if not drop else {})
        else:
            ph, ys = (PHB, (BAND_TOP, BAND_TOP + PHB)) if p["layout"] == "splitb" else (PH, (HEADER, HEADER + PH + GAP))
            for side, y in zip(("top", "bottom"), ys):
                c = p[side]
                y0 = int(c["y0"][k])
                card = cv2.resize(frame[y0:y0 + c["h"], c["x0"]:c["x1"]], (SW, ph), interpolation=cv2.INTER_CUBIC)
                paste(canvas, card, MARGIN, y, masks[p["layout"]])
        if any(a <= i < b for a, b in mono):        # black and white (e.g. a hook taken from later in the story)
            canvas = cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if pill:
            stamp(canvas, pill, LOGO_Y[p["layout"]])
        proc.stdin.write(canvas.tobytes())
    cap.release()
    proc.stdin.close()
    if proc.wait() != 0:
        log.close()
        sys.exit("ffmpeg failed, see " + log.name)
    log.close()
    print("Rendered", out)


def forced_cuts(episode, name, fps):
    snippet = next(s for s in json.load(open(os.path.join(episode, "snippets.json"), encoding="utf-8"))["snippets"]
                   if s["name"] == name)
    t, frames = 0.0, []
    for start, end in snippet["timestamps"][:-1]:
        t += video_seconds(end) - video_seconds(start)
        frames.append(int(round(t * fps)))
    return frames


def video_seconds(ts):
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def report(plans, fps):
    rows = []
    for p in plans:
        row = {"from": round(p["start"] / fps, 2), "to": round(p["end"] / fps, 2), "layout": p["layout"],
               "seam": round(p["seam"], 2), "faces_both_sides": round(p["both"], 2)}
        if p["layout"] == "single":
            row["pan_px"] = int(p["x0"].max() - p["x0"].min())
            row["drop_px"] = p.get("drop", 0)
        else:
            row["divider_x"] = p["divider"]
            row["pan_px"] = int(max(np.ptp(p["top"]["y0"]), np.ptp(p["bottom"]["y0"])))
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out")
    ap.add_argument("--analyse-only", action="store_true")
    args = ap.parse_args()
    clip = os.path.join(args.episode, "work", args.name + "_cut.mp4")
    data = analyse(clip)
    shots = find_shots(data, forced_cuts(args.episode, args.name, data["fps"]))
    plans = plan(data, shots)
    rows = report(plans, data["fps"])
    json.dump(rows, open(os.path.join(args.episode, "work", args.name + ".reframe.json"), "w"), indent=1)
    for r in rows:
        print(r)
    if not args.analyse_only:
        render(args.episode, args.name, args.out or os.path.join(args.episode, args.name + "_VERTICAL.mp4"), plans, data)
