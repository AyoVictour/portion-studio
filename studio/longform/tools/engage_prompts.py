"""Animated Like and Subscribe prompts for long-form videos (the editor 2026-10-15: "creatively put the subscription and like
prompts at intelligent points"; "let the subscribe and like be inteligently and creatively animated"; no em dashes).

Each prompt is a short motion piece in the brand palette: a glass pill pops in, a hand pointer taps, the icon reacts
(gold fill, spring, spark burst / button morph, ringing bell), then it tucks away. Icons: Google Material Icons
(Apache 2.0, core/assets/fonts/icons). Output: RGBA PNG frames + a matching WAV of soft taps, for overlay at chosen
moments (never in the first 30 s, never over a key line; see research/gist_longform_study_2026-10-15.md).

  python projects/portion_media/tools/engage_prompts.py preview      # 10 s preview MP4 in the scratch folder
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
BRAND = os.path.join(HERE, "..", "brand")
FONTS = os.path.join(BRAND, "fonts")
ICONS = os.path.join(HERE, "..", "..", "..", "core", "assets", "fonts", "icons", "MaterialIconsRound-Regular.otf")
FPS, SS = 30, 2                                   # supersample for smooth edges
SPEED, SCALE = 0.66, 1.35                         # the editor 2026-10-15: "too fast and too small"
YT_RED = (230, 33, 23)                            # only the Subscribe button, before the tap: instant recognition
HEARTWOOD, GOLD, LINEN, TEAL = (15, 26, 23), (227, 169, 59), (238, 240, 234), (31, 122, 122)
THUMB, BELL, BELL_ON, CHECK, HAND = 0xe8dc, 0xe7f4, 0xe7f7, 0xe5ca, 0xe913


def font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name), size * SS)


def icon(code, size, color):
    f = ImageFont.truetype(ICONS, size * SS)
    im = Image.new("RGBA", (size * SS * 2, size * SS * 2), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((size * SS, size * SS), chr(code), font=f, fill=color + (255,), anchor="mm")
    return im.crop(im.getbbox())


def outline(im, width, color):
    a = np.array(im.getchannel("A"))
    import cv2
    k = np.ones((width * 2 + 1, width * 2 + 1), np.uint8)
    edge = cv2.dilate(a, k) - a
    out = Image.new("RGBA", im.size, color + (0,))
    out.putalpha(Image.fromarray(edge))
    return out


ease_out = lambda p: 1 - (1 - p) ** 3
def back(p, s=1.7):
    p -= 1
    return 1 + (s + 1) * p ** 3 + s * p ** 2
def spring(t, f=3.2, d=5.0):                      # 0 -> settles at 1 with a bounce
    return 1 - math.exp(-d * t) * math.cos(2 * math.pi * f * t)
clamp = lambda v: max(0.0, min(1.0, v))


def pill(w, h, alpha=0.9):
    im = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * SS - 1, h * SS - 1), radius=h * SS // 2, fill=HEARTWOOD + (int(255 * alpha),),
                        outline=GOLD + (230,), width=3 * SS)
    return im


def place(canvas, im, cx, cy, scale=1.0, alpha=1.0, rot=0.0):
    if scale <= 0.01 or alpha <= 0.01:
        return
    w, h = im.size
    im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    if rot:
        im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 1:
        im.putalpha(im.getchannel("A").point(lambda v: int(v * alpha)))
    canvas.alpha_composite(im, (int(cx - im.width / 2), int(cy - im.height / 2)))


def text(s, f, color, alpha=1.0):
    bbox = f.getbbox(s)
    im = Image.new("RGBA", (bbox[2] + 8 * SS, bbox[3] + 8 * SS), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((4 * SS, 4 * SS), s, font=f, fill=color + (int(255 * alpha),))
    return im


def hand_at(canvas, x, y, press=0.0):
    h = icon(HAND, 70, (255, 255, 255))
    ol = outline(h, 5 * SS, HEARTWOOD)              # a firm dark edge so it reads on white shirts and bright stages
    shadow = Image.new("RGBA", ol.size, (0, 0, 0, 0))
    shadow.putalpha(ol.getchannel("A").point(lambda v: int(v * 0.55)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(6 * SS))
    shadow.alpha_composite(ol)
    shadow.alpha_composite(h)
    place(canvas, shadow, x + 22 * SS, y + 34 * SS, scale=1 - 0.12 * press)


def like_frames(W=760, H=200):
    """3.6 s. Returns a list of RGBA frames (W x H) and the tap times (s) for the sound."""
    n = int(3.6 / SPEED * FPS)
    big_f, small_f = font("Figtree-SemiBold.ttf", 34), font("Figtree-Bold.ttf", 34)
    pw, ph = 600, 110
    base = pill(pw, ph)
    thumb_line = icon(THUMB, 52, LINEN)
    thumb_line.putalpha(thumb_line.getchannel("A").point(lambda v: int(v * 0.75)))   # soft linen until tapped
    thumb_gold = icon(THUMB, 52, GOLD)
    t1, t2 = text("Tap like if this blessed you", big_f, LINEN), text("Thank you.", small_f, GOLD)
    rng = np.random.default_rng(7)
    sparks = [(a, rng.uniform(70, 150), rng.uniform(4, 9)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False) + rng.uniform(0, .4, 12)]
    tap = 1.35
    frames = []
    for i in range(n):
        t = i / FPS * SPEED
        c = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        cx, cy = 60 * SS + pw * SS // 2, H * SS // 2
        if t < 0.4:
            s = back(clamp(t / 0.4))
        elif t > 3.0:
            s = 1 - ease_out(clamp((t - 3.0) / 0.6))
        else:
            s = 1.0
        place(c, base, cx, cy, scale=max(0, s))
        if 0.3 < t < 3.05:
            ix, iy = 60 * SS + 70 * SS, cy
            d = ImageDraw.Draw(c)
            if t >= tap:                                       # ripple
                r = (40 + 110 * ease_out(clamp((t - tap) / 0.6))) * SS
                a = int(220 * (1 - clamp((t - tap) / 0.6)))
                if a > 0:
                    d.ellipse((ix - r, iy - r, ix + r, iy + r), outline=GOLD + (a,), width=4 * SS)
                for ang, dist, size in sparks:                 # spark burst with a little gravity
                    p = clamp((t - tap) / 0.7)
                    if 0 < p < 1:
                        sx = ix + math.cos(ang) * dist * SS * ease_out(p)
                        sy = iy + math.sin(ang) * dist * SS * ease_out(p) + 60 * SS * p * p
                        rr = size * SS * (1 - p)
                        d.ellipse((sx - rr, sy - rr, sx + rr, sy + rr), fill=GOLD + (int(255 * (1 - p)),))
            pop = 1 + 0.35 * (1 - spring(t - tap)) * (t >= tap) if t >= tap else 1 - 0.1 * clamp((t - (tap - 0.12)) / 0.12) * (t >= tap - 0.12)
            place(c, thumb_gold if t >= tap else thumb_line, ix, iy, scale=pop * (1 if s >= 1 else s))
            ta = clamp((t - 0.45) / 0.3) * (1 - clamp((t - 2.85) / 0.2))
            if t < tap + 0.15:
                place(c, t1, ix + 70 * SS + t1.width / 2, iy, alpha=ta * (1 - clamp((t - tap) / 0.15)))
            if t >= tap:
                place(c, t2, ix + 70 * SS + t2.width / 2 + 20 * SS * (1 - ease_out(clamp((t - tap) / 0.3))), iy,
                      alpha=ta * clamp((t - tap - 0.05) / 0.25))
            if 0.8 < t < 2.1:                                  # the pointer glides in on a curve, taps, leaves
                if t < tap:
                    p = ease_out(clamp((t - 0.8) / (tap - 0.8)))
                    hx = ix + (420 * SS) * (1 - p) ** 1.3
                    hy = iy + (140 * SS) * (1 - p) - 40 * SS * math.sin(math.pi * p)
                    press = clamp((t - (tap - 0.1)) / 0.1)
                else:
                    p = ease_out(clamp((t - tap - 0.25) / 0.5))
                    hx, hy, press = ix + 260 * SS * p, iy + 160 * SS * p, 1 - clamp((t - tap) / 0.15)
                hand_at(c, hx, hy, press)
        frames.append(c.resize((int(W * SCALE), int(H * SCALE)), Image.LANCZOS))
    return frames, [tap / SPEED]


def subscribe_frames(W=980, H=200):
    """4.4 s: logo + name + promise + gold Subscribe button; tap -> Subscribed with check; bell pops, rings, is tapped."""
    n = int(4.4 / SPEED * FPS)
    pw, ph = 880, 120                             # 80 px wider for the longer promise line (2026-10-15)
    base = pill(pw, ph)
    logo = Image.open(os.path.join(BRAND, "assets", "logo", "symbol", "portion-media_symbol_full-colour_on-dark@512w.png")).convert("RGBA")
    logo = logo.resize((84 * SS, int(logo.height * 84 * SS / logo.width)), Image.LANCZOS)
    name = text("Portion Media", font("Figtree-Bold.ttf", 32), LINEN)
    promise = text("Never miss a moment like this.", font("Literata-SemiBoldItalic.ttf", 26), GOLD)
    lab1 = text("SUBSCRIBE", font("Figtree-Black.ttf", 30), (255, 255, 255))
    lab2 = text("SUBSCRIBED", font("Figtree-Black.ttf", 30), LINEN)
    chk = icon(CHECK, 30, GOLD)
    bell, bell_on = icon(BELL, 46, LINEN), icon(BELL_ON, 50, GOLD)
    tap1, tap2 = 1.4, 2.35
    frames = []
    for i in range(n):
        t = i / FPS * SPEED
        c = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        cx, cy = 50 * SS + pw * SS // 2, H * SS // 2
        s = back(clamp(t / 0.45)) if t < 0.45 else (1 - ease_out(clamp((t - 3.8) / 0.6)) if t > 3.8 else 1.0)
        place(c, base, cx, cy, scale=max(0, s))
        if 0.3 < t < 3.85:
            a = clamp((t - 0.35) / 0.3)
            lx = 50 * SS + 62 * SS
            place(c, logo, lx, cy, scale=0.6 + 0.4 * back(clamp((t - 0.3) / 0.4)), alpha=a)
            place(c, name, lx + 60 * SS + name.width / 2, cy - 18 * SS, alpha=a)
            place(c, promise, lx + 60 * SS + promise.width / 2, cy + 22 * SS, alpha=clamp((t - 0.6) / 0.3))
            # the button: gold Subscribe -> dark Subscribed + check
            bx, by = 50 * SS + 640 * SS, cy
            on = t >= tap1
            bw = (230 if not on else 250 + 0 * 0) * SS
            morph = ease_out(clamp((t - tap1) / 0.3)) if on else 0
            press = 0.08 * clamp((t - (tap1 - 0.1)) / 0.1) if tap1 - 0.1 < t < tap1 + 0.12 else 0
            btn = Image.new("RGBA", (bw + 8 * SS, 74 * SS), (0, 0, 0, 0))
            bd = ImageDraw.Draw(btn)
            col = tuple(int(YT_RED[k] + (HEARTWOOD[k] + 25 - YT_RED[k]) * morph) for k in range(3))
            edge = tuple(int(YT_RED[k] + (GOLD[k] - YT_RED[k]) * morph) for k in range(3))
            bd.rounded_rectangle((0, 0, bw, 72 * SS), radius=36 * SS, fill=col + (255,), outline=edge + (255,), width=3 * SS)
            place(c, btn, bx, by, scale=(1 - press) * (0.8 + 0.2 * back(clamp((t - 0.5) / 0.4))), alpha=clamp((t - 0.5) / 0.25))
            if not on or morph < 1:
                place(c, lab1, bx, by, alpha=(1 - morph) * clamp((t - 0.55) / 0.25))
            if on:
                place(c, lab2, bx + 16 * SS, by, alpha=morph)
                place(c, chk, bx - 100 * SS, by, scale=back(clamp((t - tap1 - 0.1) / 0.35)) if t > tap1 + 0.1 else 0.01, alpha=morph)
                r = (36 + 150 * ease_out(clamp((t - tap1) / 0.6))) * SS
                ra = int(200 * (1 - clamp((t - tap1) / 0.6)))
                if ra > 0:
                    ImageDraw.Draw(c).rounded_rectangle((bx - bw / 2 - r / 3, by - r / 2, bx + bw / 2 + r / 3, by + r / 2),
                                                         radius=int(r / 2), outline=GOLD + (ra,), width=3 * SS)
            # the bell pops in after the subscribe, rings, gets tapped
            if t > tap1 + 0.35:
                ex = bx + 180 * SS
                pop = back(clamp((t - tap1 - 0.35) / 0.35))
                ring = 25 * math.exp(-3 * max(0, t - tap1 - 0.6)) * math.sin(2 * math.pi * 3.5 * max(0, t - tap1 - 0.6))
                if t >= tap2:
                    ring = 22 * math.exp(-3.5 * (t - tap2)) * math.sin(2 * math.pi * 4 * (t - tap2))
                place(c, bell_on if t >= tap2 else bell, ex, by, scale=pop, rot=ring)
            # the pointer: in to the button, tap, over to the bell, tap, out
            if 0.9 < t < 3.0:
                bxh, ex = bx, bx + 180 * SS
                if t < tap1:
                    p = ease_out(clamp((t - 0.9) / (tap1 - 0.9)))
                    hx, hy, pr = bxh + 320 * SS * (1 - p), by + 150 * SS * (1 - p), clamp((t - (tap1 - 0.1)) / 0.1)
                elif t < tap2:
                    p = ease_out(clamp((t - tap1 - 0.2) / (tap2 - tap1 - 0.25)))
                    hx, hy = bxh + (ex - bxh) * p, by - 30 * SS * math.sin(math.pi * p)
                    pr = clamp((t - (tap2 - 0.1)) / 0.1) if t > tap2 - 0.1 else 1 - clamp((t - tap1) / 0.15)
                else:
                    p = ease_out(clamp((t - tap2 - 0.2) / 0.45))
                    hx, hy, pr = ex + 200 * SS * p, by + 160 * SS * p, 1 - clamp((t - tap2) / 0.15)
                hand_at(c, hx, hy, pr)
        frames.append(c.resize((int(W * SCALE), int(H * SCALE)), Image.LANCZOS))
    return frames, [tap1 / SPEED, tap2 / SPEED]


def taps_wav(path, dur, taps, sr=48000):
    """Soft tap (filtered click) + a small two-note sparkle per tap, quiet so it sits under speech."""
    out = np.zeros(int(dur * sr))
    rng = np.random.default_rng(3)
    for k, t in enumerate(taps):
        i = int(t * sr)
        click = rng.normal(0, 1, int(0.012 * sr)) * np.exp(-np.linspace(0, 8, int(0.012 * sr)))
        click = np.convolve(click, np.ones(6) / 6, "same")
        out[i:i + len(click)] += 0.35 * click
        for j, f in enumerate((1318.5, 1975.5) if k % 2 == 0 else (1568.0, 2349.3)):   # E6-B6 / G6-D7
            n = int(0.35 * sr)
            tt = np.arange(n) / sr
            s = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 9) * 0.12
            st = i + int((0.03 + 0.07 * j) * sr)
            out[st:st + n] += s[:max(0, len(out) - st)]
    out = np.clip(out, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((out * 32767 * 0.5).astype(np.int16).tobytes())


def write_seq(frames, folder):
    os.makedirs(folder, exist_ok=True)
    for i, f in enumerate(frames):
        f.save(os.path.join(folder, f"{i:04d}.png"))


def preview():
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "core"))
    out = os.environ.get("PREVIEW_DIR", os.path.join(os.environ.get("TEMP", "."), "engage_preview"))
    os.makedirs(out, exist_ok=True)
    lf, lt = like_frames()
    sf, st = subscribe_frames()
    write_seq(lf, os.path.join(out, "like"))
    write_seq(sf, os.path.join(out, "sub"))
    bg = os.environ.get("PREVIEW_BG")
    like_at, sub_at = 1.0, 7.4
    taps_wav(os.path.join(out, "taps.wav"), 14.5, [like_at + x for x in lt] + [sub_at + x for x in st])
    mp4 = os.path.join(out, "engage_preview.mp4")
    cmd = ["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "14.5", "-i", bg,
           "-framerate", str(FPS), "-i", os.path.join(out, "like", "%04d.png"),
           "-framerate", str(FPS), "-i", os.path.join(out, "sub", "%04d.png"), "-i", os.path.join(out, "taps.wav"),
           "-filter_complex",
           f"[0:v]scale=1920:1080,zoompan=z='1+0.0004*on':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s=1920x1080:fps={FPS}[b];"
           f"[1:v]setpts=PTS+{like_at}/TB[l];[2:v]setpts=PTS+{sub_at}/TB[s];"
           f"[b][l]overlay=40:700:eof_action=pass[b1];[b1][s]overlay=40:700:eof_action=pass,format=yuv420p[v]",
           "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-crf", "20", "-t", "14.5", "-c:a", "aac", mp4]
    subprocess.run(cmd, check=True)
    print("PREVIEW", mp4)


if __name__ == "__main__":
    {"preview": preview}[sys.argv[1] if len(sys.argv) > 1 else "preview"]()
