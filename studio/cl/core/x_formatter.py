"""Turn a cut 16:9 clip into an X-ready 4:5 video with burned-in, word-highlighted subtitles.

Two steps, with a human/Claude proofread in between:

  1. transcribe  clips -> <name>.words.json  (Whisper word timestamps; model loads once per batch)
  2. (proofread) edit the "text" of each word in the JSON against transcript.md; timings stay
  3. render      clip + words.json -> final 1080x1350 mp4 (theme "blur": blurred fill; theme "brand": Studio X ombre card, see brand_theme.py)

Run from the repo root. See CLAUDE.md > Phase D.
"""
import os
import re
import sys
import json
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = os.path.join(ROOT, "assets", "fonts")
MODELS_DIR = os.path.join(ROOT, "assets", "models")


def local_model(name):
    """Whisper model to load: the copy kept in core/assets/models/faster-whisper-<name> when it is there (works offline,
    safe from cache clean-ups: the Hugging Face cache copy vanished between 3 and 6 Oct 2026), else the name (downloads)."""
    d = os.path.join(MODELS_DIR, "faster-whisper-" + name)
    return d if os.path.exists(os.path.join(d, "model.bin")) else name

W, H = 1080, 1350                  # 4:5 frame
VIDEO_H = 608                      # 1920x1080 scaled to 1080 wide
VIDEO_TOP = (H - VIDEO_H) // 2     # 371
BAND = VIDEO_TOP                   # height of the top and bottom bands

WHITE, HIGHLIGHT, MUTED = "&H00FFFFFF", "&H0000D7FF", "&H00C8C8C8"   # ASS colours are &HAABBGGRR
MAX_WORDS, MAX_CHARS, MAX_GAP = 4, 22, 0.6


# ---------- transcribe ----------

def transcribe_all(clips, out_dir, vocabulary, model_name, context=False):
    # context=True is the second-opinion pass: different decoding, better punctuation, own output file
    from faster_whisper import WhisperModel
    model = WhisperModel(local_model(model_name), device="cpu", compute_type="int8")
    suffix = ".pass2.json" if context else ".words.json"
    for clip in clips:
        stem = os.path.splitext(os.path.basename(clip))[0].removesuffix("_cut")
        transcribe(model, clip, os.path.join(out_dir, stem + suffix), vocabulary, context)


def transcribe(model, clip, out_json, vocabulary, context=False):
    segments, _ = model.transcribe(
        clip, language="en", word_timestamps=True, beam_size=5,
        initial_prompt=vocabulary, vad_filter=False, condition_on_previous_text=context,
    )
    words = []
    for segment in segments:
        for word in segment.words:
            words.append({"text": word.word.strip(), "start": round(word.start, 3),
                          "end": round(word.end, 3), "p": round(word.probability, 3)})
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"clip": os.path.basename(clip), "proofread": False, "words": words}, f, indent=1, ensure_ascii=False)
    print(f"{len(words)} words -> {out_json}")
    print(" ".join(w["text"] for w in words))


# ---------- subtitles ----------

def ass_time(t):
    t = max(t, 0)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def ass_escape(text):
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def display_word(text):
    # Keep ? and ! and quotes; drop trailing commas / full stops / ellipses for a cleaner look
    return re.sub(r"[,.;:]+$", "", text) or text


def chars(group):
    return len(" ".join(display_word(w["text"]) for w in group))


def chunk_words(words):
    # 1. Phrases: break at sentence ends, pauses, and commas (once a phrase has 2+ words)
    phrases, current = [], []
    for word in words:
        if current:
            gap = word["start"] - current[-1]["end"]
            prev = current[-1]["text"]
            if re.search(r"[.?!]$", prev) or gap > MAX_GAP or (prev.endswith(",") and len(current) >= 2):
                phrases.append(current)
                current = []
        current.append(word)
    if current:
        phrases.append(current)

    # 2. Split long phrases into balanced groups so no word is left alone on screen
    chunks = []
    for phrase in phrases:
        k = max(1, -(-len(phrase) // MAX_WORDS), -(-chars(phrase) // MAX_CHARS))
        while True:
            size, extra = divmod(len(phrase), k)
            groups, i = [], 0
            for g in range(k):
                n = size + (1 if g < extra else 0)
                groups.append(phrase[i:i + n])
                i += n
            if all(chars(g) <= MAX_CHARS + 4 for g in groups) or k >= len(phrase):
                break
            k += 1
        chunks.extend(g for g in groups if g)
    return chunks


def naira(text):
    # Poppins has no ₦, so libass fell back to a font that drew it oversized (the editor, 2026-10-19: "the naira symbol at the
    # headline is too big"); draw just that glyph in Arial Bold, scaled to Poppins' cap height (85/72 matched the digits
    # in a test render), then switch back
    return text.replace("₦", "{\\fnArial\\b1\\fscx85\\fscy72}₦{\\fnPoppins ExtraBold\\b0\\fscx100\\fscy100}")


def wrap_headline(headline, max_line=24):
    # Two balanced lines for long headlines, preferring a sentence break
    if len(headline) <= max_line:
        return naira(ass_escape(headline))
    sentences = re.split(r"(?<=[.?!])\s+", headline)
    if len(sentences) == 2:
        return naira(ass_escape(sentences[0]) + "\\N" + ass_escape(sentences[1]))
    words = headline.split()
    best = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return naira(ass_escape(" ".join(words[:best])) + "\\N" + ass_escape(" ".join(words[best:])))


def layouts():
    import brand_theme as bt
    return {
        # blurred-video background, text watermark
        "blur": {"headline_y": BAND - 84, "headline_size": 74, "label_y": BAND - 72,
                 "sub_y": VIDEO_TOP + VIDEO_H + 125, "watermark_y": H - 40,
                 "outline": {"Sub": (6, 3), "Headline": (4, 3), "Label": (2, 2)}},
        # Studio X ombre + rounded video card; the X call-to-action is baked into the foreground layer
        "brand": {"headline_y": bt.LAYOUT["headline_bottom"], "headline_size": 66, "label_y": bt.LAYOUT["label_top"],
                  "sub_y": bt.LAYOUT["sub_y"], "watermark_y": None,
                  # clean type on a solid brand background: thin outline, soft shadow
                  "outline": {"Sub": (3, 3), "Headline": (0, 3), "Label": (0, 2)}},
        # 9:16 face-tracked reframe (reframe.py): subtitles sit over video, so a slightly heavier outline
        "vertical": {"size": (1080, 1920), "headline_y": 226, "headline_size": 58, "label_y": 240,
                     "sub_y": 1480, "watermark_y": None,
                     "outline": {"Sub": (5, 3), "Headline": (0, 3), "Label": (0, 2)}},
        # reframe.py with CL_VERTICAL_LOOK=full: full-bleed video, headline over a soft top shade (pilot 2026-09-27)
        "vertical_full": {"size": (1080, 1920), "headline_y": 350, "headline_size": 72, "label_y": 364,
                          "label_size": 36,
                          "sub_y": 1105, "watermark_y": None,
                          "outline": {"Sub": (5, 3), "Headline": (2, 3), "Label": (1, 2)}},
    }


def build_ass(words, headline, label, watermark, duration, theme="brand", sub_y_at=None):
    # sub_y_at: optional function(time) -> subtitle y, for layouts that change per shot
    layout = layouts()[theme]
    sub_y = layout["sub_y"]
    cw, chh = layout.get("size", (W, H))
    o = layout["outline"]
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {cw}", f"PlayResY: {chh}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Sub,Poppins ExtraBold,80,{WHITE},{WHITE},&H00000000,&H96000000,0,0,0,0,100,100,1,0,1,{o['Sub'][0]},{o['Sub'][1]},5,50,50,0,1",
        f"Style: Headline,Poppins ExtraBold,{layout['headline_size']},{WHITE},{WHITE},&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,{o['Headline'][0]},{o['Headline'][1]},2,70,70,0,1",
        f"Style: Label,Poppins SemiBold,{layout.get('label_size', 32)},{HIGHLIGHT},{HIGHLIGHT},&H00000000,&H96000000,0,0,0,0,100,100,2,0,1,{o['Label'][0]},{o['Label'][1]},8,70,70,0,1",
        f"Style: Mark,Poppins SemiBold,26,{MUTED},{MUTED},&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,2,1,5,40,40,0,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    end = ass_time(duration + 1)
    lines.append(f"Dialogue: 0,0:00:00.00,{end},Headline,,0,0,0,,{{\\pos({cw // 2},{layout['headline_y']})}}{wrap_headline(headline)}")
    lines.append(f"Dialogue: 0,0:00:00.00,{end},Label,,0,0,0,,{{\\pos({cw // 2},{layout['label_y']})}}{ass_escape(label.upper())}")
    if watermark and layout["watermark_y"]:
        lines.append(f"Dialogue: 0,0:00:00.00,{end},Mark,,0,0,0,,{{\\pos({cw // 2},{layout['watermark_y']})}}{ass_escape(watermark)}")

    chunks = chunk_words(words)
    for ci, chunk in enumerate(chunks):
        chunk_end = chunk[-1]["end"] + 0.25
        if ci + 1 < len(chunks):
            chunk_end = min(chunk_end, chunks[ci + 1][0]["start"])
        for wi, word in enumerate(chunk):
            start = chunk[0]["start"] if wi == 0 else word["start"]
            stop = chunk[wi + 1]["start"] if wi + 1 < len(chunk) else chunk_end
            if stop <= start:
                continue
            parts = []
            for wj, other in enumerate(chunk):
                text = ass_escape(display_word(other["text"]))
                parts.append(f"{{\\c{HIGHLIGHT}}}{text}{{\\c{WHITE}}}" if wj == wi else text)
            y = sub_y_at(start) if sub_y_at else sub_y
            lines.append(f"Dialogue: 1,{ass_time(start)},{ass_time(stop)},Sub,,0,0,0,,{{\\pos({cw // 2},{y})}}" + " ".join(parts))
    return "\n".join(lines) + "\n"


def missing_glyphs(text):
    from fontTools.ttLib import TTFont
    cmaps = [TTFont(os.path.join(FONTS_DIR, f)).getBestCmap() for f in os.listdir(FONTS_DIR) if f.endswith(".ttf")]
    return sorted({c for c in text if not c.isspace() and not all(ord(c) in cm for cm in cmaps)})


# ---------- render ----------

def run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{result.stderr[-2000:]}")
    return result


def measure_loudness(clip):
    result = run(["ffmpeg", "-hide_banner", "-i", clip, "-vn", "-af",
                  "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"])
    return json.loads(result.stderr[result.stderr.rindex("{"):result.stderr.rindex("}") + 1])


def render(clip, words_json, out, headline, label, watermark, allow_unproofread=False, theme="brand"):
    data = json.load(open(words_json, encoding="utf-8"))
    if not data.get("proofread") and not allow_unproofread:
        sys.exit(f"{words_json} has not been proofread. Proofread it, set \"proofread\": true, then render.")
    words = [w for w in data["words"] if w["text"].strip()]

    all_text = " ".join(w["text"] for w in words) + headline + label + (watermark or "")
    missing = missing_glyphs(all_text)
    if missing:
        sys.exit(f"Font is missing glyphs for: {missing}. Rewrite those characters before rendering.")

    duration = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", clip]).stdout.strip())
    work_dir = os.path.dirname(os.path.abspath(words_json))
    ass_name = os.path.splitext(os.path.basename(words_json))[0].replace(".words", "") + ".ass"
    with open(os.path.join(work_dir, ass_name), "w", encoding="utf-8") as f:
        f.write(build_ass(words, headline, label, watermark, duration, theme))

    loud = measure_loudness(clip)
    loudnorm = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={loud['input_i']}:measured_TP={loud['input_tp']}:"
                f"measured_LRA={loud['input_lra']}:measured_thresh={loud['input_thresh']}:"
                f"offset={loud['target_offset']}:linear=true")

    # Relative paths keep drive-letter colons out of the filter graph
    fonts_rel = os.path.relpath(FONTS_DIR, work_dir).replace("\\", "/")
    subs = f"subtitles={ass_name}:fontsdir={fonts_rel},format=yuv420p"
    inputs = ["-i", os.path.abspath(clip)]
    if theme == "brand":
        import brand_theme as bt
        layers = bt.build_layers(os.path.join(work_dir, "brand_layers"), handle=watermark or "@handle")
        fps = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                   "-of", "csv=p=0", clip]).stdout.strip()
        for name in ("background.png", "card_mask.png", "foreground.png"):
            inputs += ["-loop", "1", "-framerate", fps, "-i", os.path.abspath(layers[name])]
        graph = (
            f"[0:v]scale={bt.CARD_W}:{bt.CARD_H},format=rgba[vid];"
            f"[2:v]format=gray[mask];"
            f"[vid][mask]alphamerge[card];"
            f"[1:v][card]overlay={bt.CARD_X}:{bt.CARD_Y}:shortest=1[base];"
            f"[base][3:v]overlay=0:0:shortest=1,{subs}[v];"
            f"[0:a]{loudnorm},aresample=48000[aout]"
        )
    else:
        graph = (
            f"[0:v]split[a][b];"
            f"[a]scale=-2:{H},crop={W}:{H},scale=270:338,boxblur=20:3,scale={W}:{H},eq=brightness=-0.32:saturation=0.9,vignette=PI/4[bg];"
            f"[b]scale={W}:{VIDEO_H}[fg];"
            f"[bg][fg]overlay=0:{VIDEO_TOP},{subs}[v];"
            f"[0:a]{loudnorm},aresample=48000[aout]"
        )
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *inputs,
           "-filter_complex", graph, "-map", "[v]", "-map", "[aout]", "-shortest",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high",
           "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", os.path.abspath(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=work_dir, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{result.stderr[-2000:]}")
    print(f"Rendered {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transcribe")
    t.add_argument("--clips", nargs="+", required=True)
    t.add_argument("--out-dir", required=True)
    t.add_argument("--vocabulary", default="")
    t.add_argument("--model", default="large-v3-turbo")
    t.add_argument("--context", action="store_true", help="second-opinion pass, writes <name>.pass2.json")
    r = sub.add_parser("render")
    r.add_argument("--clip", required=True)
    r.add_argument("--words", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--headline", required=True)
    r.add_argument("--label", default="")
    r.add_argument("--watermark", default="")
    r.add_argument("--allow-unproofread", action="store_true")
    r.add_argument("--theme", choices=["blur", "brand"], default="brand")
    s = sub.add_parser("render-snippet", help="render one snippet using the episode's snippets.json (avoids shell encoding issues)")
    s.add_argument("--episode", required=True, help="podcasts/<Title> folder")
    s.add_argument("--name", required=True)
    s.add_argument("--theme", choices=["blur", "brand"], default="brand", help="brand is the approved standard (2026-09-21)")
    s.add_argument("--out", help="output path (default: <episode>/<name>.mp4)")
    a = parser.parse_args()
    if a.cmd == "transcribe":
        transcribe_all(a.clips, a.out_dir, a.vocabulary, a.model, a.context)
    elif a.cmd == "render":
        render(a.clip, a.words, a.out, a.headline, a.label, a.watermark, a.allow_unproofread, a.theme)
    else:
        manifest = json.load(open(os.path.join(a.episode, "snippets.json"), encoding="utf-8"))
        snippet = next(x for x in manifest["snippets"] if x["name"] == a.name)
        work = os.path.join(a.episode, "work")
        render(os.path.join(work, a.name + "_cut.mp4"), os.path.join(work, a.name + ".final.json"),
               a.out or os.path.join(a.episode, a.name + ".mp4"), snippet["headline"], manifest.get("label", ""),
               manifest.get("watermark", ""), theme=a.theme)
