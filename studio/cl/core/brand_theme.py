"""Studio X brand layers for the 1080x1350 X video template.

Builds three PNGs that x_formatter.py composites around the video:
  background.png  brand ombre (blue top -> green bottom, like the logo), oversized faint N mark, card shadow
  card_mask.png   rounded-corner alpha mask for the video card
  foreground.png  white Studio X wordmark (top) and the "Follow @handle on X" pill (bottom)

Brand colours sampled from the official logo (example.com/logo.png): blue #2B4A8A -> green #10684F.
"""
import os
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
BRAND = os.environ.get("CL_BRAND_DIR") or os.path.join(ROOT, "..", "projects", "studiox", "brand")
FONTS = os.path.join(ROOT, "assets", "fonts")

W, H = 1080, 1350
CARD_W, CARD_H = 1016, 572                 # 16:9 video card
CARD_X, CARD_Y = (W - CARD_W) // 2, 360
CARD_RADIUS = 28

LAYOUT = {
    "wordmark_top": 38, "wordmark_h": 52,
    "headline_bottom": 272,                # ASS \an2 anchor
    "label_top": 286,                      # ASS \an8 anchor
    "sub_y": CARD_Y + CARD_H + 140,        # ASS \an5 centre
    "cta_center_y": 1252,
}

TOP, BOTTOM = (22, 44, 96), (8, 78, 60)   # deepened brand blue / green so white text reads
X_BLACK = (15, 20, 25)

# Official X logo path (24x24 viewBox), all straight segments
X_PATH = [
    [(18.244, 2.25), (21.552, 2.25), (14.325, 10.51), (22.827, 21.75), (16.17, 21.75), (10.956, 14.933),
     (4.99, 21.75), (1.68, 21.75), (9.41, 12.915), (1.254, 2.25), (8.08, 2.25), (12.793, 8.481)],
    [(17.083, 19.77), (18.916, 19.77), (7.084, 4.126), (5.117, 4.126)],
]


def lerp(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def x_logo(size, colour):
    scale = size * 4 / 24                  # draw 4x then downsample for smooth edges
    mask = Image.new("L", (size * 4, size * 4), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon([(x * scale, y * scale) for x, y in X_PATH[0]], fill=255)
    draw.polygon([(x * scale, y * scale) for x, y in X_PATH[1]], fill=0)   # the hollow stroke
    mask = mask.resize((size, size), Image.LANCZOS)
    logo = Image.new("RGBA", (size, size), colour + (255,))
    logo.putalpha(mask)
    return logo


def fit_height(img, height):
    return img.resize((round(img.width * height / img.height), height), Image.LANCZOS)


def rounded_mask(w, h, r, scale=4):
    m = Image.new("L", (w * scale, h * scale), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * scale - 1, h * scale - 1), r * scale, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def build_background(card=True):
    bg = Image.new("RGB", (W, H))
    px = bg.load()
    for y in range(H):
        c = lerp(TOP, BOTTOM, y / (H - 1))
        for x in range(W):
            px[x, y] = c
    bg = bg.convert("RGBA")

    # soft light behind the card for depth
    glow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(glow).ellipse((-140, CARD_Y - 220, W + 140, CARD_Y + CARD_H + 220), fill=24)
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    bg.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (W, H), 255)] * 3, glow)))

    # oversized N mark as a faint background texture
    mark = fit_height(Image.open(os.path.join(BRAND, "studiox_mark_white.png")).convert("RGBA"), 1500)
    alpha = mark.getchannel("A").point(lambda v: v * 0.06)
    mark.putalpha(alpha)
    bg.alpha_composite(mark, (W - int(mark.width * 0.62), (H - mark.height) // 2))

    if not card:
        return bg.convert("RGB")

    # card shadow
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((CARD_X, CARD_Y + 16, CARD_X + CARD_W, CARD_Y + CARD_H + 16), CARD_RADIUS, fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(26))
    bg.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (W, H), 0)] * 3, shadow)))
    return bg.convert("RGB")


def build_foreground(handle="@handle", size=(W, H), wordmark_top=None, wordmark_h=None, cta_center_y=None):
    cw, ch = size
    wordmark_top = LAYOUT["wordmark_top"] if wordmark_top is None else wordmark_top
    wordmark_h = LAYOUT["wordmark_h"] if wordmark_h is None else wordmark_h
    cta_y = LAYOUT["cta_center_y"] if cta_center_y is None else cta_center_y
    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    wordmark = fit_height(Image.open(os.path.join(BRAND, "studiox_logo_white.png")).convert("RGBA"), wordmark_h)
    fg.alpha_composite(wordmark, ((cw - wordmark.width) // 2, wordmark_top))

    # "Follow @handle on X" pill
    font = ImageFont.truetype(os.path.join(FONTS, "Poppins-SemiBold.ttf"), 34)
    bold = ImageFont.truetype(os.path.join(FONTS, "Poppins-ExtraBold.ttf"), 34)
    parts = [("Follow ", font), (handle, bold), (" on", font)]
    icon = x_logo(38, X_BLACK)
    pad_x, gap, pill_h = 34, 14, 78
    text_w = sum(ImageDraw.Draw(fg).textlength(t, font=f) for t, f in parts)
    pill_w = round(pad_x + text_w + gap + icon.width + pad_x)
    x0, y0 = (cw - pill_w) // 2, cta_y - pill_h // 2

    pill = Image.new("RGBA", (pill_w, pill_h), (255, 255, 255, 0))
    pill.putalpha(rounded_mask(pill_w, pill_h, pill_h // 2))
    pill_rgb = Image.new("RGBA", (pill_w, pill_h), (255, 255, 255, 245))
    pill_rgb.putalpha(Image.eval(pill.getchannel("A"), lambda v: v * 245 // 255))
    shadow = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((x0, y0 + 8, x0 + pill_w, y0 + pill_h + 8), pill_h // 2, fill=110)
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    fg.alpha_composite(Image.merge("RGBA", (*[Image.new("L", (cw, ch), 0)] * 3, shadow)))
    fg.alpha_composite(pill_rgb, (x0, y0))

    draw = ImageDraw.Draw(fg)
    x = x0 + pad_x
    for text, f in parts:
        draw.text((x, cta_y), text, font=f, fill=X_BLACK + (255,), anchor="lm")
        x += draw.textlength(text, font=f)
    fg.alpha_composite(icon, (round(x + gap), cta_y - icon.height // 2))
    return fg


def build_layers(out_dir, handle="@handle"):
    os.makedirs(out_dir, exist_ok=True)
    paths = {name: os.path.join(out_dir, name) for name in ("background.png", "card_mask.png", "foreground.png")}
    build_background().save(paths["background.png"])
    rounded_mask(CARD_W, CARD_H, CARD_RADIUS).save(paths["card_mask.png"])
    build_foreground(handle).save(paths["foreground.png"])
    return paths


if __name__ == "__main__":
    out = build_layers(os.path.join(BRAND, "build"))
    preview = Image.open(out["background.png"]).convert("RGBA")
    preview.alpha_composite(Image.open(out["foreground.png"]))
    preview.save(os.path.join(BRAND, "build", "preview.png"))
    print("built", out)
