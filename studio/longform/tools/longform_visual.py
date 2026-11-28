"""YouTube long-form visual for a prayer track: 1920x1080 poster + a slow seamless "breathing" background loop with
soft gilt light specks drifting upward and a glow travelling round the portrait ring (the editor 2026-10-04: more life than
a still, still calm for prayer). Every motion completes whole cycles per loop, so the loop repeats with no jump. Muxed with the audio (video loop repeated with -stream_loop, no re-encode), plus a 1280x720 thumbnail.

  python projects/portion_media/tools/longform_visual.py <project dir> <frame.png> <audio.wav> <label> <out name>
  e.g. label "1 HOUR PRAYER SONG" / "30 MINUTES PRAYER SONG"
"""
import os
import sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

PM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FONTS = os.path.join(PM, "brand", "fonts")
LOGO = os.path.join(PM, "brand", "assets", "logo", "primary-horizontal", "portion-media_horizontal_full-colour_on-dark@1600w.png")
HEARTWOOD, LINEN, GILT, MIST = (15, 26, 23), (238, 240, 234), (227, 169, 59), (190, 198, 192)
W, H, FPS, LOOP_S = 1920, 1080, 30, 40
TITLE, HOOK, NAME, NOTE = "Prayer No Dey Kill", "If you pray, you no go die oh", "Pastor Sophia Richie", "Let it play while you pray."
PORTRAIT_BOX = (120, 350, 960, 1190)       # square crop of the 1080x1920 frame: clear of the meme text and watermark
P, PX, PY = 640, 150, (1080 - 640) // 2    # portrait size and position (ring centre 470, 540)


def font(n, s):
    return ImageFont.truetype(os.path.join(FONTS, n), s)


def spaced(d, xy, text, f, fill, track):
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill)
        x += d.textlength(ch, font=f) + track


def background(frame):
    """Big blurred, darkened, warm-tinted copy of the frame (oversized so it can drift and zoom)."""
    bw, bh = int(W * 1.12), int(H * 1.12)
    s = max(bw / frame.width, bh / frame.height)
    b = frame.resize((int(frame.width * s), int(frame.height * s)), Image.LANCZOS)
    b = b.crop(((b.width - bw) // 2, (b.height - bh) // 2, (b.width - bw) // 2 + bw, (b.height - bh) // 2 + bh))
    b = b.filter(ImageFilter.GaussianBlur(38))
    b = ImageEnhance.Brightness(b).enhance(0.42)
    tint = Image.new("RGB", b.size, HEARTWOOD)
    return Image.blend(b, tint, 0.35)


def foreground(frame, label):
    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(fg)
    # left-to-right shade so the text side reads cleanly
    shade = Image.new("L", (W, H), 0)
    sd = ImageDraw.Draw(shade)
    for x in range(W):
        sd.line([(x, 0), (x, H)], fill=int(150 * max(0, (x - 700) / (W - 700)) ** 1.2))
    fg.paste(Image.new("RGBA", (W, H), HEARTWOOD + (255,)), (0, 0), shade)
    # portrait
    por = frame.crop(PORTRAIT_BOX).resize((P, P), Image.LANCZOS)
    mask = Image.new("L", (P * 4, P * 4), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, P * 4 - 1, P * 4 - 1), fill=255)
    mask = mask.resize((P, P), Image.LANCZOS)
    px, py = PX, PY
    glow = Image.new("RGBA", (P + 160, P + 160), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((40, 40, P + 120, P + 120), fill=GILT + (70,))
    fg.alpha_composite(glow.filter(ImageFilter.GaussianBlur(30)), (px - 80, py - 80))
    fg.paste(por, (px, py), mask)
    ring = Image.new("RGBA", (P + 24, P + 24), (0, 0, 0, 0))
    ImageDraw.Draw(ring).ellipse((2, 2, P + 21, P + 21), outline=GILT + (255,), width=6)
    fg.alpha_composite(ring, (px - 12, py - 12))
    # text block
    x0 = 900
    spaced(d, (x0, 268), label, font("Figtree-SemiBold.ttf", 34), GILT + (255,), 6)
    d.line((x0, 326, x0 + 120, 326), fill=GILT + (255,), width=4)
    y = 360
    tf = font("Figtree-ExtraBold.ttf", 118)
    for line in ("Prayer No", "Dey Kill"):
        d.text((x0, y), line, font=tf, fill=LINEN + (255,))
        y += 132
    d.text((x0, y + 26), HOOK, font=font("Literata-Italic.ttf", 48), fill=GILT + (255,))
    d.text((x0, y + 112), NAME, font=font("Figtree-SemiBold.ttf", 40), fill=LINEN + (255,))
    d.text((x0, y + 166), NOTE, font=font("Figtree-Regular.ttf", 34), fill=MIST + (255,))
    logo = Image.open(LOGO).convert("RGBA")
    logo = logo.resize((300, int(logo.height * 300 / logo.width)), Image.LANCZOS)
    fg.alpha_composite(logo, (W - 300 - 70, H - logo.height - 60))
    return fg


class Specks:
    """Soft light specks rising slowly behind the portrait and text. Each rises a whole number of screen heights per
    loop and sways/twinkles a whole number of times, so frame n == frame 0."""
    def __init__(self, n, count=140, seed=7):
        r = np.random.default_rng(seed)
        self.n, self.span = n, H + 80
        self.x = r.uniform(0, W, count); self.y0 = r.uniform(0, self.span, count)
        self.rise = r.choice([1, 1, 1, 2], count)                     # screen heights per loop (27 or 55 px/s at 40 s)
        self.sway, self.amp = r.choice([1, 2], count), r.uniform(6, 26, count)
        self.tw, self.ph = r.choice([1, 2, 3], count), r.uniform(0, 2 * np.pi, count)
        self.a = r.uniform(0.25, 0.75, count)
        self.size = r.choice([0, 0, 0, 1, 1, 2], count)
        self.col = np.where(r.random(count) < 0.75, 0, 1)               # mostly gilt, some linen
        cols = np.array([GILT, LINEN], np.float32)
        self.sprites = []
        for rad in (3, 5, 9):                                          # soft round sprites: small, medium, out-of-focus
            k = 4 * rad + 1
            yy, xx = np.mgrid[:k, :k] - 2 * rad
            g = np.exp(-(xx ** 2 + yy ** 2) / (2 * (rad * 0.55) ** 2)).astype(np.float32)
            self.sprites.append([g[..., None] * c / 255.0 for c in cols])

    def draw(self, img, i):
        t = i / self.n
        ys = (self.y0 - self.rise * self.span * t) % self.span - 40
        xs = self.x + self.amp * np.sin(2 * np.pi * self.sway * t + self.ph)
        al = self.a * (0.55 + 0.45 * np.sin(2 * np.pi * self.tw * t + self.ph * 1.7))
        for x, y, a, sz, c in zip(xs, ys, al, self.size, self.col):
            sp = self.sprites[sz][c]
            k = sp.shape[0]
            x0, y0 = int(x) - k // 2, int(y) - k // 2
            ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + k), min(H, y0 + k)
            if ax0 >= ax1 or ay0 >= ay1:
                continue
            img[ay0:ay1, ax0:ax1] += sp[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] * (255 * a)   # additive light


def ring_glow():
    """Bright arc of light on the gilt ring (sprite centred on the ring); rotated once per loop."""
    S = P + 160
    yy, xx = np.mgrid[:S, :S] - (S - 1) / 2
    r, th = np.hypot(xx, yy), np.arctan2(yy, xx)
    radial = np.exp(-((r - (P + 19) / 2) ** 2) / (2 * 9.0 ** 2)) + 0.35 * np.exp(-((r - (P + 19) / 2) ** 2) / (2 * 30.0 ** 2))
    arc = np.exp(-(np.angle(np.exp(1j * th)) ** 2) / (2 * 0.38 ** 2))      # ~45 degree arc centred at angle 0
    g = (radial * arc).astype(np.float32)
    return Image.fromarray((g / g.max() * 255).astype(np.uint8))


def thumbnail(frame, label, out):
    T = Image.new("RGB", (1280, 720), HEARTWOOD)
    bg = background(frame).resize((int(1280 * 1.12), int(720 * 1.12)))
    T.paste(bg.crop((76, 43, 76 + 1280, 43 + 720)))
    d = ImageDraw.Draw(T)
    P = 520
    por = frame.crop(PORTRAIT_BOX).resize((P, P), Image.LANCZOS)
    mask = Image.new("L", (P * 4, P * 4), 0); ImageDraw.Draw(mask).ellipse((0, 0, P * 4 - 1, P * 4 - 1), fill=255)
    T.paste(por, (40, (720 - P) // 2), mask.resize((P, P), Image.LANCZOS))
    d.ellipse((34, (720 - P) // 2 - 6, 46 + P, (720 - P) // 2 + P + 6), outline=GILT, width=7)
    x0 = 600
    big = label.split(" PRAYER")[0]                     # "1 HOUR" / "30 MINUTES"
    d.text((x0, 120), big, font=font("Figtree-Black.ttf", 120 if len(big) < 8 else 96), fill=GILT)
    d.text((x0, 270), "Prayer No", font=font("Figtree-ExtraBold.ttf", 96), fill=LINEN)
    d.text((x0, 376), "Dey Kill", font=font("Figtree-ExtraBold.ttf", 96), fill=LINEN)
    d.text((x0, 504), "Pray in the Spirit with this chant", font=font("Figtree-SemiBold.ttf", 34), fill=MIST)
    T.save(out, quality=95)


def main(proj, frame_path, audio, label, name):
    frame = Image.open(frame_path).convert("RGB")
    out_dir = os.path.join(proj, "out")
    bg, fg = background(frame), foreground(frame, label)
    fg.save(os.path.join(out_dir, name + "_poster.png"))
    # seamless breathing loop: zoom 1.00 -> 1.035 -> 1.00 with a slow sideways drift, cosine-eased
    loop = os.path.join(proj, "work", name + "_loop.mp4")
    n = FPS * LOOP_S
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
                           "-g", str(n), "-keyint_min", str(n), "-sc_threshold", "0", loop], stdin=subprocess.PIPE)
    fga = np.asarray(fg).astype(np.float32)
    alpha = fga[..., 3:4] / 255.0
    specks, glow = Specks(n), ring_glow()
    gc = np.array(GILT, np.float32) / 255.0 * 0.5 + 0.5                    # warm white-gold highlight
    gs = glow.width
    gx, gy = PX + P // 2 - gs // 2, PY + P // 2 - gs // 2
    for i in range(n):
        ph = (1 - np.cos(2 * np.pi * i / n)) / 2
        z = 1.0 + 0.035 * ph
        cw, ch = int(bg.width / (1.12 * z)), int(bg.height / (1.12 * z))
        dx = int((bg.width - cw) / 2 + 18 * np.sin(2 * np.pi * i / n))
        dy = int((bg.height - ch) / 2)
        f = np.asarray(bg.crop((dx, dy, dx + cw, dy + ch)).resize((W, H), Image.BILINEAR)).astype(np.float32)
        specks.draw(f, i)                                              # light behind portrait and text
        out = f * (1 - alpha) + fga[..., :3] * alpha
        gl = np.asarray(glow.rotate(-360.0 * i / n - 90, resample=Image.BICUBIC), np.float32)[..., None] / 255.0
        out[gy:gy + gs, gx:gx + gs] += gl * gc * 210 * (0.8 + 0.2 * np.cos(4 * np.pi * i / n))
        ff.stdin.write(out.clip(0, 255).astype(np.uint8).tobytes())
    ff.stdin.close(); ff.wait()
    mp4 = os.path.join(out_dir, name + ".mp4")
    # -shortest alone can overshoot by up to a GOP with a copied video stream (30-min render ran 2 s long): cut at the audio length
    dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio],
                         capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-stream_loop", "-1", "-i", loop, "-i", audio, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-shortest", "-t", dur, "-movflags", "+faststart", mp4], check=True)
    thumbnail(frame, label, os.path.join(out_dir, name + "_thumbnail.jpg"))
    print("VIDEO", mp4)


if __name__ == "__main__":
    main(*sys.argv[1:6])
