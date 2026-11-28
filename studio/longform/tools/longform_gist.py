"""Fast long-form "gist" videos for YouTube (the editor 2026-10-15: be first, value first, better thumbnails; 4-5 a week).

One ffmpeg pass at 1280x720 (the upload size on the editor's hotspot): black-and-white cold open, word-by-word captions,
speaker name, chapter tags, broadcaster logo removed (delogo), animated Like/Subscribe prompts (engage_prompts.py)
at chosen moments, and a 12 s branded outro laid out for YouTube's end-screen elements, ending on a blessing.
No em dashes in any on-screen text.

  python projects/portion_media/tools/longform_gist.py cut    '<sermon folder>' <name>
  python projects/portion_media/tools/longform_gist.py words  '<sermon folder>' <name>   # Whisper on the cut -> work/<name>.lf.pass2.json
  python projects/portion_media/tools/longform_gist.py render '<sermon folder>' <name>   # needs work/<name>.lf.final.json (proofread)

Spec: '<sermon folder>/longform.json' {"<name>": {"source", "hook": [a, b], "ranges": [[a, b], ...] (section seconds),
"title", "label", "chapters": [[section s, "Chapter"]...], "prompts": [["like"|"subscribe", section s], ...],
"delogo": [x, y, w, h] (source px at 1920x1080), "blessing"}}.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "core"))
import video_processor as vp                                    # noqa: E402
import engage_prompts as ep                                     # noqa: E402

W, H, FPS = 1280, 720, 30
BRAND = os.path.join(HERE, "..", "brand")
FONTS = os.path.join(BRAND, "fonts")
HEARTWOOD, GOLD, LINEN = (15, 26, 23), (227, 169, 59), (238, 240, 234)
OUTRO = 12.0


def spec(sermon, name):
    s = json.load(open(os.path.join(sermon, "longform.json"), encoding="utf-8"))[name]
    s["name"] = name
    return s


def hook_parts(s):
    h = s["hook"]
    return [tuple(h)] if isinstance(h[0], (int, float)) else [tuple(x) for x in h]


def hook_len(s):
    return sum(b - a for a, b in hook_parts(s))


def segments(s):
    return hook_parts(s) + [tuple(r) for r in s["ranges"]]


def to_clip(s, t):
    """Section second -> output second (body ranges only; the hook comes first)."""
    off = hook_len(s)
    for a, b in s["ranges"]:
        if a <= t <= b:
            return off + (t - a)
        off += b - a
    raise ValueError(f"{t} is not inside a body range")


def font(name, size):
    return ImageFont.truetype(os.path.join(FONTS, name), size)


def cut(sermon, name):
    s = spec(sermon, name)
    out = os.path.join(sermon, "work", f"{name}.lf_cut.mp4")
    ts = [(f"{a // 3600:02.0f}:{a % 3600 // 60:02.0f}:{a % 60:05.2f}", f"{b // 3600:02.0f}:{b % 3600 // 60:02.0f}:{b % 60:05.2f}") for a, b in segments(s)]
    if not vp.process_video(os.path.join(sermon, s["source"]), out, ts):
        sys.exit("cut failed")
    print("CUT", out)


def words(sermon, name):
    import x_formatter as xf
    from faster_whisper import WhisperModel
    s = spec(sermon, name)
    model = WhisperModel(xf.local_model("large-v3-turbo"), device="cpu", compute_type="int8")
    out = os.path.join(sermon, "work", f"{name}.lf.pass2.json")
    xf.transcribe(model, os.path.join(sermon, "work", f"{name}.lf_cut.mp4"), out, s.get("vocabulary", ""), context=True)
    print("WORDS", out)


def ass_time(t):
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def captions_ass(words, path, hook_end, extra_keep=()):
    """Word-by-word: a phrase of up to ~6 words / 38 characters stays up; the spoken word turns gold."""
    lines, cur = [], []
    for w in words:
        cur.append(w)
        text = " ".join(x["text"] for x in cur)
        if len(cur) >= 6 or len(text) > 34 or w["text"][-1:] in ".?!" or (w is not words[-1] and words[words.index(w) + 1]["start"] - w["end"] > 0.6):
            lines.append(cur); cur = []
    if cur:
        lines.append(cur)
    out = ["[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "", "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
           "Style: Cap,Figtree ExtraBold,46,&H00EAF0EE,&H00EAF0EE,&H00171A0F,&H96000000,0,0,0,0,100,100,0,0,1,4,2,2,80,80,44,1",
           "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    keep = {"I", "I'm", "I've", "I'll", "I'd", "God", "Jesus", "Bible", "Lord", "Peter", "Christ", "Holy", "Spirit", "Amen", "Hallelujah",
            "Nkechi", "Ikoyi", "Qatar", "Lagos", "Abuja", "Nigeria", "Kai"} | set(extra_keep)   # + longform.json "keep": names
    for ln in lines:                               # sentence case: Whisper capitalises random segment starts
        for k, w in enumerate(ln):
            core = w["text"].strip(".,?!:;\"'")
            if k == 0 and (ln is lines[0] or lines[lines.index(ln) - 1][-1]["text"].rstrip("\"'")[-1:] in ".?!:"):
                w["text"] = w["text"][:1].upper() + w["text"][1:]     # a line that starts a sentence
            elif core and core[0].isupper() and core not in keep and not core.isupper():
                w["text"] = w["text"][:1].lower() + w["text"][1:]
    for ln in lines:
        for i, w in enumerate(ln):
            st = w["start"]
            en = ln[i + 1]["start"] if i + 1 < len(ln) else max(w["end"], w["start"] + 0.25) + 0.25
            nxt = lines[lines.index(ln) + 1][0]["start"] if lines.index(ln) + 1 < len(lines) else None
            if nxt is not None:
                en = min(en, nxt)                     # never two caption lines on screen at once
            txt = " ".join(("{\\c&H3BA9E3&}" + x["text"] + "{\\c&HEAF0EE&}") if j == i else x["text"] for j, x in enumerate(ln))
            out.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Cap,,0,0,0,,{txt}")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")


def tag_png(text, path, small=None):
    """Chapter / name tag: a Heartwood glass pill with a gold rule; no em dashes."""
    f, f2 = font("Figtree-Bold.ttf", 30 * 2), font("Figtree-SemiBold.ttf", 22 * 2)
    tw = int(max(f.getlength(text), f2.getlength(small) if small else 0)) + 70 * 2
    th = (66 if not small else 96) * 2
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, tw - 1, th - 1), radius=18 * 2, fill=HEARTWOOD + (225,), outline=GOLD + (220,), width=3 * 2)
    d.rectangle((24 * 2, 18 * 2, 30 * 2, th - 18 * 2), fill=GOLD + (255,))
    if small:
        d.text((46 * 2, 14 * 2), small, font=f2, fill=GOLD + (255,))
        d.text((46 * 2, 44 * 2), text, font=f, fill=LINEN + (255,))
    else:
        d.text((46 * 2, th // 2), text, font=f, fill=LINEN + (255,), anchor="lm")
    im.resize((tw // 2, th // 2), Image.LANCZOS).save(path)


def outro_frames(folder, still, blessing):
    """12 s: the last frame blurred and slowly pushing in; logo + blessing on the left; right half kept clear for
    YouTube's end-screen elements (subscribe + next video)."""
    os.makedirs(folder, exist_ok=True)
    bg0 = Image.open(still).convert("RGB").resize((W, H)).filter(ImageFilter.GaussianBlur(18))
    bg0 = Image.blend(bg0, Image.new("RGB", (W, H), HEARTWOOD), 0.62)
    mark = Image.open(os.path.join(BRAND, "assets", "logo", "symbol", "portion-media_symbol_full-colour_on-dark@512w.png")).convert("RGBA").resize((120, 120), Image.LANCZOS)
    word = Image.open(os.path.join(BRAND, "assets", "logo", "wordmark", "portion-media_wordmark_full-colour_on-dark@1600w.png")).convert("RGBA")
    word = word.resize((360, int(word.height * 360 / word.width)), Image.LANCZOS)
    fs = font("Figtree-SemiBold.ttf", 28)
    # wrap the blessing to the left half, at most 5 lines: a longer blessing gets a smaller size (2026-10-16: 6 lines
    # pushed the Subscribe line onto the bottom edge)
    for size in range(40, 29, -2):
        fb = font("Literata-SemiBoldItalic.ttf", size)
        lines, cur = [], ""
        for wd in blessing.split():
            if fb.getlength((cur + " " + wd).strip()) > 520:
                lines.append(cur); cur = wd
            else:
                cur = (cur + " " + wd).strip()
        lines.append(cur)
        if len(lines) <= 5:
            break
    lh = int(size * 1.35)
    # the editor 2026-10-15: "Animate this" + the call to action reworded from "Subscribe. We catch these first."
    # Motion: the symbol springs in with ripples (its rings, timed to the sonic logo), the wordmark wipes on, the rule
    # draws, the blessing arrives word by word and a light sweeps it, then a red Subscribe pill and a ringing bell.
    import math
    import random
    n = int(OUTRO * FPS)
    ease = lambda p: 1 - (1 - p) ** 3
    cl = lambda v: max(0.0, min(1.0, v))
    x0, sy = 90, 130                             # lifted 40 px: the call to action sits clear of the player bar
    scx, scy = x0 + 60, sy + 60
    by0, ry = sy + 190, sy + 160
    # each blessing word: (line, x offset, start time); reading pace, a beat at each line
    wt, t0 = [], 1.5
    for k, ln in enumerate(lines):
        x = 0
        for wd in ln.split():
            wt.append((k, x, wd, t0))
            x += fb.getlength(wd + " ")
            t0 += 0.17
        t0 += 0.12
    cta_t = max(6.2, t0 + 0.3)
    cy = by0 + 38 + len(lines) * lh
    pill_f, cta_f = font("Figtree-Black.ttf", 24), font("Figtree-SemiBold.ttf", 28)
    pw = int(pill_f.getlength("SUBSCRIBE")) + 36
    pill = Image.new("RGBA", (pw * 2, 46 * 2), (0, 0, 0, 0))
    pd = ImageDraw.Draw(pill)
    pd.rounded_rectangle((0, 0, pw * 2 - 1, 46 * 2 - 1), radius=46, fill=ep.YT_RED + (255,))
    pd.text((pw, 46), "SUBSCRIBE", font=font("Figtree-Black.ttf", 48), fill=(255, 255, 255, 255), anchor="mm")
    pill = pill.resize((pw, 46), Image.LANCZOS)
    rest = "so you never miss a moment like this."      # not "message": we post testimonies, Q&A and gist too (the editor 2026-10-15)
    rest_w = cta_f.getlength(rest)
    bell = ep.icon(ep.BELL_ON, 30, GOLD)
    bell = bell.resize((bell.width // ep.SS, bell.height // ep.SS), Image.LANCZOS)
    # a soft gold-dust sprite, drifting slowly up the left side
    dot = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    ImageDraw.Draw(dot).ellipse((8, 8, 16, 16), fill=GOLD + (255,))
    dot = dot.filter(ImageFilter.GaussianBlur(3))
    rnd = random.Random(7)
    dust = [(rnd.uniform(20, 680), rnd.uniform(0, H), rnd.uniform(6, 18), rnd.uniform(0.3, 1.0), rnd.uniform(0, 6.3)) for _ in range(34)]
    shimmer_t = cta_t + 1.4
    for i in range(n):
        t = i / FPS
        z = 1 + 0.05 * t / OUTRO
        bg = bg0.resize((int(W * z), int(H * z)), Image.LANCZOS).crop((int((W * z - W) / 2), int((H * z - H) / 2), int((W * z - W) / 2) + W, int((H * z - H) / 2) + H)).convert("RGBA")
        for x, y, v, s, ph in dust:
            a = cl(t / 1.2) * (0.25 + 0.2 * math.sin(ph + t * 1.7)) * s
            dd = dot.resize((max(2, int(24 * s)), max(2, int(24 * s))))
            dd.putalpha(dd.getchannel("A").point(lambda q, a=a: int(q * a)))
            bg.alpha_composite(dd, (int(x), int((y - v * t) % H)))
        d = ImageDraw.Draw(bg)
        # ripples out of the symbol: on arrival, then a slow pulse every 3 s
        for r0 in (0.25, 0.45, 0.65, 3.5, 6.5, 9.5):
            p = (t - r0) / 1.4
            if 0 < p < 1:                        # small and soft: they never reach the rule or the words
                r = 56 + 22 * ease(p)
                d.ellipse((scx - r, scy - r, scx + r, scy + r), outline=GOLD + (int(120 * (1 - p) ** 2),), width=2)
        # the symbol: springs in from small and turned, then breathes
        if t > 0.1:
            sp = ep.spring(t - 0.1, f=1.6, d=4.5)
            sc = max(0.05, sp) * (1 + 0.025 * math.sin(2 * math.pi * max(0, t - 1.5) / 3.0))
            ep.place(bg, mark, scx, scy, scale=sc, alpha=cl((t - 0.1) / 0.3), rot=-80 * (1 - cl(sp)) if t < 1.5 else 0)
        # the wordmark wipes on from the left
        wp = ease(cl((t - 0.45) / 0.7))
        if wp > 0:
            wm = word.crop((0, 0, max(1, int(word.width * wp)), word.height))
            bg.alpha_composite(wm, (x0 + 140 + int(24 * (1 - wp)), sy + (120 - word.height) // 2))
        # the rule draws, then a glint runs along it
        r = ease(cl((t - 1.0) / 0.5))
        d.line((x0, ry, x0 + int(200 * r), ry), fill=GOLD + (255,), width=4)
        g = (t - 1.6) / 0.6
        if 0 < g < 1:
            gx = x0 + 200 * g
            d.line((max(x0, gx - 30), ry, min(x0 + 200, gx + 30), ry), fill=LINEN + (230,), width=4)
        # the blessing, word by word: each word fades up 12 px into place
        txt = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt)
        for k, x, wd, ws in wt:
            q = ease(cl((t - ws) / 0.45))
            if q > 0:
                td.text((x0 + x, by0 + k * lh + int(12 * (1 - q))), wd, font=fb, fill=GOLD + (int(255 * q),))
        # once read, a soft band of light sweeps across it
        sp = (t - shimmer_t) / 1.6
        if 0 < sp < 1:
            band = np.zeros((H, W), np.float32)
            cx_ = x0 - 150 + (620 + 300) * sp
            xs = np.arange(W)[None, :] + 0.35 * np.arange(H)[:, None]
            band = np.clip(1 - np.abs(xs - cx_ - 130) / 110, 0, 1) * 0.8
            alpha = np.asarray(txt.getchannel("A"), np.float32) / 255 * band
            hi = Image.new("RGBA", (W, H), (255, 236, 190, 0))
            hi.putalpha(Image.fromarray((alpha * 255).astype(np.uint8)))
            txt.alpha_composite(hi)
        bg.alpha_composite(txt)
        # the call to action: the red pill pops, the line slides in, the bell rings (and again later)
        if t > cta_t:
            pp = ep.back(cl((t - cta_t) / 0.4))
            ep.place(bg, pill, x0 + pw / 2, cy + 20, scale=max(0.05, pp), alpha=cl((t - cta_t) / 0.2))
            q = ease(cl((t - cta_t - 0.3) / 0.5))
            d = ImageDraw.Draw(bg)
            d.text((x0 + pw + 12 + int(30 * (1 - q)), cy + 20), rest, font=cta_f, fill=LINEN + (int(255 * q),), anchor="lm")
            bt = t - cta_t - 0.9
            if bt > 0:
                ring = 0.0
                for rt in (0.25, 3.0):
                    if bt > rt:
                        ring = 24 * math.exp(-3.2 * (bt - rt)) * math.sin(2 * math.pi * 3.5 * (bt - rt))
                ep.place(bg, bell, x0 + pw + 12 + rest_w + 28, cy + 20, scale=max(0.05, ep.back(cl(bt / 0.35))), rot=ring)
        # the last half second dims to black, so the video ends calmly
        fade = cl((t - (OUTRO - 0.5)) / 0.5)
        out = bg.convert("RGB")
        if fade > 0:
            out = Image.blend(out, Image.new("RGB", (W, H), (0, 0, 0)), fade)
        out.save(os.path.join(folder, f"{i:04d}.png"))


def pad_wav(path, dur, sr=48000):
    """A soft warm pad for the outro (no third-party music, so no claims), with the sonic logo on top."""
    t = np.arange(int(dur * sr)) / sr
    env = np.minimum(1, t / 1.5) * np.minimum(1, (dur - t) / 2.0)
    sig = sum(np.sin(2 * np.pi * f * t + p) * a for f, p, a in ((146.83, 0, .5), (220.0, 1, .35), (293.66, 2, .3), (369.99, 3, .18)))
    sig = sig * env * 0.08
    sonic = os.path.join(BRAND, "assets", "audio", "portion_sonic_logo.wav")
    if os.path.exists(sonic):                   # the logo is 24-bit stereo: decode with ffmpeg (reading it as int16 = harsh noise, 2026-10-15)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", sonic, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout
        raw = np.frombuffer(pcm, np.float32)
        sig[: len(raw)] += raw[: len(sig)] * 0.9
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(sig, -1, 1) * 32767).astype(np.int16).tobytes())


def render(sermon, name):
    s = spec(sermon, name)
    sermon = os.path.abspath(sermon)              # ffmpeg runs from the work folder: every path absolute
    work = os.path.join(sermon, "work")
    lay = os.path.join(work, f"lf_{name}")
    os.makedirs(lay, exist_ok=True)
    cut_mp4 = os.path.join(work, f"{name}.lf_cut.mp4")
    words_ = json.load(open(os.path.join(work, f"{name}.lf.final.json"), encoding="utf-8"))["words"]
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", cut_mp4], capture_output=True, text=True).stdout)
    hook_end = hook_len(s)
    captions_ass(words_, os.path.join(lay, "captions.ass"), hook_end, s.get("keep", []))
    # tags: speaker name as the body starts, chapter tags
    tags = [(os.path.join(lay, "name.png"), hook_end + 0.5, hook_end + 6.0)]
    tag_png(s["label"], tags[0][0], small=s.get("label_small"))
    for k, (t, title) in enumerate(s.get("chapters", [])):
        p = os.path.join(lay, f"ch{k}.png")
        tag_png(title, p)
        ct = to_clip(s, t)
        tags.append((p, ct, ct + 4.5))
    # prompts
    lf, lt = ep.like_frames()
    sf, st = ep.subscribe_frames()
    ep.write_seq(lf, os.path.join(lay, "like")); ep.write_seq(sf, os.path.join(lay, "sub"))
    prompts, taps = [], []
    for kind, t in s.get("prompts", []):
        ct = to_clip(s, t)
        prompts.append((kind, ct))
        taps += [ct + x for x in (lt if kind == "like" else st)]
    ep.taps_wav(os.path.join(lay, "taps.wav"), dur, taps)
    # outro
    still = os.path.join(lay, "last.png")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.5", "-i", cut_mp4, "-frames:v", "1", still], check=True)
    outro_frames(os.path.join(lay, "outro"), still, s["blessing"])
    pad_wav(os.path.join(lay, "outro.wav"), OUTRO)

    inputs = ["-i", cut_mp4]
    for p, a, b in tags:
        inputs += ["-loop", "1", "-t", f"{dur:.2f}", "-i", p]
    for kind, _ in prompts:
        inputs += ["-framerate", str(FPS), "-i", os.path.join(lay, "like" if kind == "like" else "sub", "%04d.png")]
    inputs += ["-i", os.path.join(lay, "taps.wav"), "-framerate", str(FPS), "-i", os.path.join(lay, "outro", "%04d.png"), "-i", os.path.join(lay, "outro.wav")]
    k_tags, k_pr = 1, 1 + len(tags)
    k_taps = k_pr + len(prompts)
    k_ov, k_oa = k_taps + 1, k_taps + 2
    g = []
    v = "[0:v]scale=1920:1080"
    if s.get("delogo"):
        x, y, w_, h_ = s["delogo"]
        v += f",delogo=x={x}:y={y}:w={w_}:h={h_}"
    v += f",scale={W}:{H}:flags=lanczos,fps={FPS},hue=s=0:enable='lt(t,{hook_end:.2f})'[v0]"
    g.append(v)
    last = "v0"
    if s.get("punch_in"):                         # one steady camera + silence trims = jump cuts: every other segment is
        z = float(s["punch_in"])                  # framed a little tighter, so each cut reads as a camera change
        t, on = 0.0, []
        for k, (a, b) in enumerate(segments(s)):
            if k % 2:
                on.append(f"between(t,{t:.3f},{t + b - a:.3f})")
            t += b - a
        g.append(f"[v0]split[va][vb];[vb]scale={int(W * z) // 2 * 2}:{int(H * z) // 2 * 2},crop={W}:{H}[vz];"
                 f"[va][vz]overlay=0:0:enable='{'+'.join(on)}'[v0z]")
        last = "v0z"
    for j, (p, a, b) in enumerate(tags):
        g.append(f"[{k_tags + j}:v]format=rgba,fade=t=in:st={a:.2f}:d=0.3:alpha=1,fade=t=out:st={b - 0.3:.2f}:d=0.3:alpha=1[t{j}]")
        pos = "40:H-h-120" if j == 0 else "40:36"   # name tag lower left; chapter tags top left
        g.append(f"[{last}][t{j}]overlay={pos}:enable='between(t,{a:.2f},{b:.2f})'[vt{j}]")
        last = f"vt{j}"
    for j, (kind, ct) in enumerate(prompts):
        g.append(f"[{k_pr + j}:v]scale=iw*2/3:ih*2/3,setpts=PTS+{ct:.3f}/TB[p{j}]")
        g.append(f"[{last}][p{j}]overlay=26:H-h-150:eof_action=pass[vp{j}]")
        last = f"vp{j}"
    ass = os.path.relpath(os.path.join(lay, "captions.ass"), work).replace("\\", "/")
    fonts = os.path.relpath(FONTS, work).replace("\\", "/")
    g.append(f"[{last}]subtitles={ass}:fontsdir={fonts},format=yuv420p,setsar=1[body]")
    g.append(f"[{k_ov}:v]format=yuv420p,setsar=1[ov]")
    g.append(f"[0:a]aresample=48000,loudnorm=I=-14:TP=-1.5:LRA=11[a0];[{k_taps}:a]aresample=48000,volume=0.6[ta];[a0][ta]amix=inputs=2:duration=first:normalize=0[ab];[{k_oa}:a]aresample=48000[ao]")
    g.append("[body][ab][ov][ao]concat=n=2:v=1:a=1[v][a]")
    out = os.path.join(sermon, "clips", f"{name}_longform.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex", ";".join(g), "-map", "[v]", "-map", "[a]",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-profile:v", "high", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True, cwd=work)
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out], capture_output=True, text=True).stdout.strip()
    print("DONE", out, d, "s")
    # YouTube chapters for the description (first must be 0:00)
    chap = ["0:00 " + s.get("cold_open_label", "The moment")] + [f"{int(to_clip(s, t) // 60)}:{int(to_clip(s, t) % 60):02d} {title}" for t, title in s.get("chapters", [])]
    open(os.path.join(sermon, "clips", f"{name}_chapters.txt"), "w", encoding="utf-8").write("\n".join(chap) + "\n")


if __name__ == "__main__":
    {"cut": cut, "words": words, "render": render}[sys.argv[1]](sys.argv[2], sys.argv[3])
