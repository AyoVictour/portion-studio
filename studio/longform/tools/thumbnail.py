"""YouTube thumbnails, 1280x720 (the editor 2026-10-15: "our thumbnail should be better" than StayOn / BuildYourSpiritTv).

Their look: crowded red/yellow collages. Ours: one big sharp, emotional speaker cut-out with a white and gold edge,
2-3 punchy lines (one key word in gold, heavy outline), a small inset of the key moment with an arrow, our logo.
Three layouts per video for the editor to pick. No em dashes.

  python projects/portion_media/tools/thumbnail.py '<video>' <face_s> <inset_s> "Line one|Line *two*" <out_prefix>
  (*word* = gold)
"""
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "core"))
import reframe as rf                                            # noqa: E402

BRAND = os.path.join(HERE, "..", "brand")
FONTS = os.path.join(BRAND, "fonts")
W, H = 1280, 720
HEARTWOOD, GOLD, LINEN = (15, 26, 23), (227, 169, 59), (238, 240, 234)


def frame(video, t):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", video, "-frames:v", "1", "-vf", "scale=1920:1080",
                        "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR)


def biggest_face(img):
    det = cv2.FaceDetectorYN.create(rf.MODEL, "", (img.shape[1], img.shape[0]), 0.6, 0.3, 5000)
    _, f = det.detect(img)
    if f is None:
        return None
    x, y, w, h = max(f, key=lambda r: r[2] * r[3])[:4]
    return int(x), int(y), int(w), int(h)


def cutout(img, face):
    """The speaker from head to chest, background removed (rembg u2net_human_seg / u2netp)."""
    from rembg import new_session, remove
    x, y, w, h = face
    cx = x + w // 2
    x0, x1 = max(0, cx - int(2.2 * w)), min(img.shape[1], cx + int(2.2 * w))
    y0, y1 = max(0, y - int(1.0 * h)), min(img.shape[0], y + int(4.2 * h))
    crop = Image.fromarray(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    sess = new_session(os.environ.get("REMBG_MODEL", "u2netp"))   # 5 MB on the editor's data; "u2net_human_seg" (176 MB) is sharper
    cut = remove(crop, session=sess).convert("RGBA")
    a = np.array(cut.getchannel("A"))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((a > 60).astype(np.uint8), 8)
    if n > 1:                                      # keep the speaker only: drop stray specks from the matte
        keep = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        keep = cv2.dilate(keep, np.ones((5, 5), np.uint8))
        a = (a * keep).astype(np.uint8)
        # small holes inside the body are matte errors (2026-10-16: a hole on Adeboye's lapel got a white edge); real
        # gaps, like between an arm and the body, are bigger and stay open
        inv = (a <= 60).astype(np.uint8)
        nh, hl, hs, _ = cv2.connectedComponentsWithStats(inv, 4)
        border = set(np.unique(np.concatenate([hl[0], hl[-1], hl[:, 0], hl[:, -1]])))
        for k in range(1, nh):
            if k not in border and hs[k, cv2.CC_STAT_AREA] < 0.02 * int((a > 60).sum()):
                a[hl == k] = 255
        a[a > 60] = 255                            # half-transparent patches let the white edge show through as specks
        cut = crop.convert("RGBA")                 # the original pixels: the matte blanks the colour where it cut
        cut.putalpha(Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.8)))
    cut = ImageEnhance.Sharpness(ImageEnhance.Contrast(ImageEnhance.Color(cut).enhance(1.15)).enhance(1.08)).enhance(1.6)
    return cut, (x - x0, y - y0, w, h)


def edge(cut, white=10, gold=4):
    a = np.array(cut.getchannel("A"))
    a = (a > 40).astype(np.uint8) * 255
    k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    outer = cv2.dilate(a, k(white + gold)); mid = cv2.dilate(a, k(white))
    im = Image.new("RGBA", cut.size, (0, 0, 0, 0))
    im.paste(Image.new("RGBA", cut.size, GOLD + (255,)), (0, 0), Image.fromarray(outer))
    im.paste(Image.new("RGBA", cut.size, (255, 255, 255, 255)), (0, 0), Image.fromarray(mid))
    sh = Image.new("RGBA", cut.size, (0, 0, 0, 0)); sh.putalpha(Image.fromarray(outer).filter(ImageFilter.GaussianBlur(14)).point(lambda v: v * 0.6))
    out = Image.new("RGBA", cut.size, (0, 0, 0, 0)); out.alpha_composite(sh, (8, 10)); out.alpha_composite(im); out.alpha_composite(cut)
    return out


def text_block(lines, size, maxw):
    f = ImageFont.truetype(os.path.join(FONTS, "Figtree-Black.ttf"), size)
    # a line starting with "~" is the smaller promise line under the hook
    big = [l for l in lines if not l.startswith("~")]
    while max(f.getlength(l.replace("*", "")) for l in big) > maxw and size > 50:
        size -= 4; f = ImageFont.truetype(os.path.join(FONTS, "Figtree-Black.ttf"), size)
    fs = ImageFont.truetype(os.path.join(FONTS, "Figtree-ExtraBold.ttf"), int(size * 0.5))
    lh = int(size * 1.08)
    im = Image.new("RGBA", (int(maxw) + 200, lh * len(lines) + 80), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    y = 20
    for l in lines:
        small = l.startswith("~")
        ff = fs if small else f
        x = 20
        if small:                                   # promise line: Linen on a gold-edged Heartwood tag
            t = l[1:].replace("*", "")
            w_ = ff.getlength(t)
            y += 14
            d.rounded_rectangle((x, y, x + w_ + 36, y + int(size * 0.5) + 30), radius=14, fill=HEARTWOOD + (235,), outline=GOLD + (255,), width=4)
            d.text((x + 18, y + 12), t, font=ff, fill=GOLD + (255,))
            y += int(size * 0.5) + 40
            continue
        for part, gold in ((p, i % 2 == 1) for i, p in enumerate(l.split("*"))):
            if not part:
                continue
            d.text((x, y), part, font=ff, fill=(GOLD if gold else (255, 255, 255)) + (255,), stroke_width=max(6, size // 11), stroke_fill=(10, 10, 10, 255))
            x += ff.getlength(part)
        y += lh
    return im.crop(im.getbbox())


def inset(img, t_img):
    i = Image.fromarray(cv2.cvtColor(t_img, cv2.COLOR_BGR2RGB)).resize((400, 225), Image.LANCZOS)
    i = ImageEnhance.Contrast(i).enhance(1.1)
    b = Image.new("RGBA", (412, 237), GOLD + (255,)); b.paste(i, (6, 6))
    return b


def arrow(d, a, b, width=14):
    d.line((a, b), fill=GOLD + (255,), width=width)
    ang = np.arctan2(b[1] - a[1], b[0] - a[0])
    for s in (-0.5, 0.5):
        d.line((b, (b[0] - 46 * np.cos(ang + s), b[1] - 46 * np.sin(ang + s))), fill=GOLD + (255,), width=width)


def logo():
    lg = Image.open(os.path.join(BRAND, "assets", "video", "bug_horizontal_on-dark@360w.png")).convert("RGBA")
    return lg.resize((220, int(lg.height * 220 / lg.width)), Image.LANCZOS)


def delogo(img, box):
    x, y, w, h = box                               # the broadcaster's mark: no other channel's logo on ours
    m = np.zeros(img.shape[:2], np.uint8); m[y:y + h, x:x + w] = 255
    return cv2.inpaint(img, m, 7, cv2.INPAINT_TELEA)


def place_cut(canvas, c, face, face_h, cx, top):
    """Scale the cut-out so the face is face_h px tall, face centre at x=cx, top of the face at y=top."""
    fx, fy, fw, fh = face
    sc = max(face_h / fh, (H - top + 10) / max(1, c.height - fy))   # always reach the bottom edge: no floating crop line
    c = c.resize((int(c.width * sc), int(c.height * sc)), Image.LANCZOS)
    x = int(cx - (fx + fw / 2) * sc)
    x = min(x, W - c.width + 20) if x + c.width < W else x       # a cropped right side sits on the frame edge
    canvas.alpha_composite(c, (max(x, W - c.width) if x + c.width < W else x, int(top - fy * sc)))


def build(video, face_t, inset_t, text, out_prefix, stack=None, box=None):
    img, ins = frame(video, face_t), frame(video, inset_t)
    if box:
        img, ins = delogo(img, box), delogo(ins, box)
    photo = os.environ.get("THUMB_PHOTO")      # the editor 2026-10-15: always a sharp official photo of the preacher
    scene = img
    if photo:
        img = cv2.imread(photo)
        img = cv2.resize(img, (1920, int(img.shape[0] * 1920 / img.shape[1])), interpolation=cv2.INTER_LANCZOS4)
    face = biggest_face(img)
    if face is None:
        sys.exit("no face found at that time; pick another moment")
    cut, cface = cutout(img, face)
    lines = text.split("|")
    slines = (stack or text).split("|")
    bg = Image.fromarray(cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)).resize((W, H), Image.LANCZOS)
    outs = []

    # A: blurred scene, speaker cut-out right, text left, inset bottom-left with arrow
    a = bg.filter(ImageFilter.GaussianBlur(14)).convert("RGBA")
    grad = Image.new("L", (W, 1)); grad.putdata([int(235 * max(0, 1 - x / (W * 0.75))) for x in range(W)])
    a.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (W, H), c) for c in HEARTWOOD], grad.resize((W, H)))))
    place_cut(a, edge(cut), cface, 210, W - 300, 90)
    tb = text_block(slines, 112, 680)
    room = H - 237 - 40 - 30 - 40                  # the text must end above the inset
    if tb.height > room:
        tb = tb.resize((int(tb.width * room / tb.height), room), Image.LANCZOS)
    a.alpha_composite(tb, (40, 40))
    i = inset(scene, ins)
    a.alpha_composite(i, (40, H - 237 - 40))
    arrow(ImageDraw.Draw(a), (500, H - 140), (460, H - 140))
    a.alpha_composite(logo(), (W - 240, 22))
    outs.append(a)

    # B: full scene with the speaker large, text across the bottom on a dark band, inset top-right
    b = ImageEnhance.Contrast(bg).enhance(1.1).convert("RGBA")
    if photo:
        b = bg.filter(ImageFilter.GaussianBlur(10)).convert("RGBA")
        place_cut(b, edge(cut), cface, 220, W // 2 + 40, 40)
    band = Image.new("L", (1, H)); band.putdata([int(240 * max(0, (y - H * 0.45) / (H * 0.55))) for y in range(H)])
    b.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (W, H), c_) for c_ in HEARTWOOD], band.resize((W, H)))))
    tb = text_block(lines, 96, 1180)
    b.alpha_composite(tb, ((W - tb.width) // 2, H - tb.height - 30))
    i = inset(scene, ins).resize((330, 195), Image.LANCZOS)
    b.alpha_composite(i, (40, 96))                    # left of the speaker, under our logo
    b.alpha_composite(logo(), (30, 26))
    outs.append(b)

    # C: solid Heartwood, speaker cut-out left, big text stack right
    cc = Image.new("RGBA", (W, H), HEARTWOOD + (255,))
    glow = Image.new("L", (W, H), 0); ImageDraw.Draw(glow).ellipse((-200, 60, 760, 900), fill=120)
    cc.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (W, H), v) for v in (31, 122, 122)], glow.filter(ImageFilter.GaussianBlur(120)))))
    place_cut(cc, edge(cut), cface, 230, W - 320, 80)
    tb = text_block(slines, 116, 640)
    cc.alpha_composite(tb, (40, (H - tb.height) // 2 - 20))
    cc.alpha_composite(logo(), (40, H - 70))
    outs.append(cc)

    paths = []
    for k, im in zip("ABC", outs):
        p = f"{out_prefix}_thumb_{k}.jpg"
        im.convert("RGB").save(p, quality=92); paths.append(p)
    sheet = Image.new("RGB", (W, H * 3 // 2), (30, 30, 30))
    for k, im in enumerate(outs):
        sheet.paste(im.convert("RGB").resize((W // 2, H // 2)), ((k % 2) * W // 2, (k // 2) * H // 2))
    sheet.save(f"{out_prefix}_thumbs.jpg", quality=88)
    print("THUMBS", *paths)


if __name__ == "__main__":
    box = [int(v) for v in os.environ["THUMB_DELOGO"].split(",")] if os.environ.get("THUMB_DELOGO") else None
    build(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else None, box)
