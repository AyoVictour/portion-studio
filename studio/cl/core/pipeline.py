"""One-link assembly line for Studio X X clips. Claude runs it when the user pastes a YouTube link
(CLAUDE.md > Full Run). The mechanical steps live here; clip picking, captions, fact-checks and subtitle
proofreading are Claude's judgment steps in between.

  python pipeline.py ingest <youtube-url>            download (best H.264 + AAC), episode.json, pause map,
                                                     YouTube captions if YouTube allows, full-episode Whisper words
  python pipeline.py words  <episode> <from> <to>    word timings + pauses in a range, to choose exact cut points
  python pipeline.py cut    <episode>                cut every snippet in snippets.json (skips unchanged ones)
  python pipeline.py transcribe <episode>            per clip: pass 1 sliced from the episode words, pass 2 Whisper
  python pipeline.py render <episode> [--format both|4x5|vertical] [--force]
  python pipeline.py status <episode>

<episode> is the podcasts/<Title> folder. Times are seconds or HH:MM:SS(.ss).
"""
import os
import re
import sys
import json
import glob
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PODCASTS = os.environ.get("CL_EPISODES_DIR") or os.path.join(ROOT, "..", "projects", "studiox", "podcasts")
MODEL = "large-v3-turbo"


def say(*parts):
    print(*parts, flush=True)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{r.stderr[-1500:]}")
    return r


def seconds(t):
    t = str(t)
    if ":" not in t:
        return float(t)
    parts = [float(p) for p in t.split(":")]
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def clock(s):
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{sec:05.2f}"


def load(path, default=None):
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else default


def save(path, data):
    json.dump(data, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# ---------- ingest ----------

def folder_name(title):
    return re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|]', "", title)).strip()


def pick_formats(formats):
    video = [f for f in formats if str(f.get("vcodec", "")).startswith("avc1") and f.get("acodec") in (None, "none")]
    audio = [f for f in formats if str(f.get("acodec", "")).startswith("mp4a") and f.get("vcodec") in (None, "none")
             and "drc" not in str(f.get("format_id", ""))]
    # Videos with YouTube auto-dubs carry one track per language at the same bitrate; keep the original only
    # (2026-09-25: "140-0" was an Arabic dub and ended up in a Portion Media clip).
    original = [f for f in audio if "original" in str(f.get("format_note", "")).lower()
                or (f.get("language_preference") or -1) > 0]
    audio = original or audio
    if not video or not audio:
        return "bv*+ba/b"
    v = max(video, key=lambda f: (f.get("height") or 0, f.get("tbr") or 0))
    a = max(audio, key=lambda f: f.get("abr") or f.get("tbr") or 0)
    return f"{v['format_id']}+{a['format_id']}"


def ingest(url):
    say("Reading video details...")
    meta = json.loads(run(["yt-dlp", "--js-runtimes", "node", "-J", url]).stdout)
    ep = os.path.join(PODCASTS, folder_name(meta["title"]))
    work = os.path.join(ep, "work")
    os.makedirs(work, exist_ok=True)
    info = {k: meta.get(k) for k in ("id", "title", "channel", "duration", "upload_date", "description", "webpage_url")}
    save(os.path.join(ep, "episode.json"), info)
    say(f"TITLE: {meta['title']}\nFOLDER: {ep}\nDURATION: {meta.get('duration')}s  UPLOADED: {meta.get('upload_date')}")

    video = os.path.join(ep, "full_video.mp4")
    if os.path.exists(video):
        say("Video already downloaded.")
    else:
        fmt = pick_formats(meta.get("formats", []))
        say(f"Downloading format {fmt} (best H.264 + AAC)...")
        run(["yt-dlp", "--js-runtimes", "node", "-f", fmt, "--merge-output-format", "mp4", "--no-part",
             "-o", video, url])
    probe = run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height", "-show_entries",
                 "format=duration,size", "-of", "compact", video]).stdout.strip()
    say("VIDEO:", probe.replace("\n", " | "))

    pauses = os.path.join(work, "pauses.json")
    if not os.path.exists(pauses):
        say("Mapping pauses in the audio...")
        err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", video, "-vn", "-af",
                              "silencedetect=noise=-28dB:d=0.18", "-f", "null", "-"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stderr
        ends = re.findall(r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", err)
        save(pauses, [[round(float(e) - float(d), 2), round(float(e), 2)] for e, d in ends])
    say(f"PAUSES: {len(load(pauses))}")

    youtube_captions(url, ep)
    episode_words(ep, video, meta)
    say(f"INGEST DONE: {ep}")
    return ep


def youtube_captions(url, ep):
    out = os.path.join(ep, "transcript_youtube.json")
    if os.path.exists(out):
        return
    tmp = os.path.join(ep, "work", "yt_captions")
    try:
        run(["yt-dlp", "--js-runtimes", "node", "--impersonate", "chrome", "--skip-download", "--write-auto-subs",
             "--sub-langs", "en", "--sub-format", "json3", "-o", tmp + ".%(ext)s", url])
        path = glob.glob(tmp + "*.json3")[0]
        events = json.load(open(path, encoding="utf-8")).get("events", [])
        lines = [{"start": e["tStartMs"] / 1000, "text": "".join(s.get("utf8", "") for s in e["segs"]).strip()}
                 for e in events if e.get("segs")]
        save(out, [l for l in lines if l["text"]])
        say(f"YOUTUBE CAPTIONS: {len(lines)} lines (third opinion available)")
    except Exception as e:
        say("YOUTUBE CAPTIONS: blocked by YouTube (" + str(e).splitlines()[-1][:120] + "). Continuing with Whisper only.")


def episode_words(ep, video, meta):
    out = os.path.join(ep, "work", "episode.words.json")
    if os.path.exists(out):
        say("Episode words already transcribed.")
        return
    import x_formatter as xf
    from faster_whisper import WhisperModel
    say(f"Transcribing the full episode with Whisper {MODEL} (about 2.7x the episode length on this laptop)...")
    model = WhisperModel(xf.local_model(MODEL), device="cpu", compute_type="int8")
    prompt = f"{meta.get('title', '')}. {meta.get('channel', '')}. Studio X."
    segments, _ = model.transcribe(video, language="en", word_timestamps=True, beam_size=5, initial_prompt=prompt,
                                   vad_filter=True, condition_on_previous_text=True)
    words, lines = [], []
    for seg in segments:
        lines.append(f"{int(seg.start // 60)}:{int(seg.start % 60):02d}\n{seg.text.strip()}")
        for w in seg.words:
            words.append({"text": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3), "p": round(w.probability, 3)})
        say(f"  {clock(seg.start)}  {seg.text.strip()[:90]}")
    save(out, {"source": os.path.basename(video), "model": MODEL, "words": words})
    open(os.path.join(ep, "transcript_whisper.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    say(f"EPISODE WORDS: {len(words)} words")


# ---------- helpers for choosing cut points ----------

def words_in(ep, start, end):
    data = load(os.path.join(ep, "work", "episode.words.json"))
    if not data:
        sys.exit("No work/episode.words.json yet. Run ingest first.")
    pauses = load(os.path.join(ep, "work", "pauses.json"), [])
    s, e = seconds(start), seconds(end)
    for w in data["words"]:
        if s <= w["start"] <= e:
            gap = [p for p in pauses if w["start"] - 0.8 < p[1] <= w["start"] + 0.05]
            mark = f"   [pause {clock(gap[-1][0])}-{clock(gap[-1][1])}]" if gap else ""
            low = "  (?)" if w["p"] < 0.5 else ""
            say(f"{clock(w['start'])}-{clock(w['end'])}  {w['text']}{low}{mark}")


# ---------- cut ----------

def manifest(ep):
    m = load(os.path.join(ep, "snippets.json"))
    if not m:
        sys.exit(f"No snippets.json in {ep}. Claude writes it after picking snippets.")
    return m


def cut(ep):
    import video_processor as vp
    work = os.path.join(ep, "work")
    m = manifest(ep)
    # "source": a downloaded section instead of the whole episode (timestamps are then relative to that file)
    source = os.path.join(ep, m.get("source", "full_video.mp4"))
    for s in m["snippets"]:
        sig_path = os.path.join(work, s["name"] + ".cut.json")
        clip = os.path.join(work, s["name"] + "_cut.mp4")
        if os.path.exists(clip) and load(sig_path) == s["timestamps"]:
            say(f"CUT {s['name']}: unchanged, skipped")
            continue
        if not vp.process_video(source, clip, [tuple(t) for t in s["timestamps"]]):
            sys.exit(f"Cut failed for {s['name']}")
        save(sig_path, s["timestamps"])
        say(f"CUT {s['name']}: {clip}")


# ---------- transcribe ----------

def slice_words(ep, snippet):
    data = load(os.path.join(ep, "work", "episode.words.json"))
    if not data:
        return None
    out, offset = [], 0.0
    for start, end in snippet["timestamps"]:
        s, e = seconds(start), seconds(end)
        for w in data["words"]:
            if s <= w["start"] < e:
                out.append({**w, "start": round(offset + w["start"] - s, 3), "end": round(offset + min(w["end"], e) - s, 3)})
        offset += e - s
    return out


def transcribe(ep):
    import x_formatter as xf
    m = manifest(ep)
    work = os.path.join(ep, "work")
    pending = []
    for s in m["snippets"]:
        clip = os.path.join(work, s["name"] + "_cut.mp4")
        if not os.path.exists(clip):
            sys.exit(f"{s['name']} has not been cut yet. Run cut first.")
        sliced = slice_words(ep, s)
        if sliced is not None:
            save(os.path.join(work, s["name"] + ".words.json"), {"clip": os.path.basename(clip), "proofread": False,
                                                               "source": "episode.words.json", "words": sliced})
        p2 = os.path.join(work, s["name"] + ".pass2.json")
        if not os.path.exists(p2) or os.path.getmtime(p2) < os.path.getmtime(clip):
            pending.append(clip)
    say(f"PASS 1: sliced from the episode words for {len(m['snippets'])} clips")
    if pending:
        say(f"PASS 2: Whisper on {len(pending)} clips...")
        xf.transcribe_all(pending, work, m.get("vocabulary", ""), MODEL, context=True)
    say("TRANSCRIBE DONE")


# ---------- render ----------

def newer(out, *inputs):
    return os.path.exists(out) and all(os.path.getmtime(out) > os.path.getmtime(i) for i in inputs if os.path.exists(i))


def verify(ep, out, clip, final_name=None):
    import x_formatter as xf
    probe = json.loads(run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
                            "-show_entries", "format=duration,size", "-of", "json", out]).stdout)
    v = next(s for s in probe["streams"] if s.get("width"))
    dur, size = float(probe["format"]["duration"]), int(probe["format"]["size"])
    want = float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", clip]).stdout)
    loud = re.findall(r"I:\s+(-?[\d.]+) LUFS", subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", out, "-af", "ebur128",
                                                              "-f", "null", "-"], capture_output=True, text=True,
                                                             encoding="utf-8", errors="replace").stderr)
    sheet = os.path.join(ep, "work", os.path.splitext(os.path.basename(final_name or out))[0] + "_sheet.png")
    tiles = []
    for i, f in enumerate((0.08, 0.35, 0.62, 0.95)):
        tile = sheet.replace("_sheet.png", f"_t{i}.png")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{dur * f:.2f}", "-i", out, "-frames:v", "1",
             "-vf", "scale=300:-1", tile])
        tiles.append(tile)
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *sum([["-i", t] for t in tiles], []),
         "-filter_complex", f"hstack={len(tiles)}", sheet])
    for t in tiles:
        os.remove(t)
    ok = v["codec_name"] == "h264" and abs(dur - want) < 0.25
    return {"ok": ok, "size": f"{v['width']}x{v['height']}", "duration": round(dur, 1), "mb": round(size / 1e6, 1),
            "lufs": loud[-1] if loud else "?", "sheet": sheet}


def render(ep, fmt="both", force=False):
    import x_formatter as xf
    import reframe as rf
    m = manifest(ep)
    work = os.path.join(ep, "work")
    snippets_json = os.path.join(ep, "snippets.json")
    for leftover in glob.glob(os.path.join(ep, "*.partial.mp4")):             # from a run that was killed mid-render
        os.remove(leftover)
    todo = [s for s in m["snippets"] if os.path.exists(os.path.join(work, s["name"] + ".final.json"))]
    skipped = [s["name"] for s in m["snippets"] if s not in todo]
    if skipped:
        say("NOT PROOFREAD YET (skipped):", ", ".join(skipped))
    for s in todo:
        name = s["name"]
        clip, final = os.path.join(work, name + "_cut.mp4"), os.path.join(work, name + ".final.json")
        jobs = []
        if fmt in ("both", "4x5"):
            jobs.append(("4x5", os.path.join(ep, name + ".mp4")))
        if fmt in ("both", "vertical"):
            jobs.append(("vertical", os.path.join(ep, name + "_VERTICAL.mp4")))
        for kind, out in jobs:
            if not force and newer(out, clip, final, snippets_json):
                say(f"SKIP {os.path.basename(out)} (up to date)")
                continue
            partial = out[:-4] + ".partial.mp4"                                  # only a verified file gets the real name
            if kind == "4x5":
                xf.render(clip, final, partial, s["headline"], m.get("label", ""), m.get("watermark", ""), theme="brand")
            else:
                data = rf.analyse(clip)
                plans = rf.plan(data, rf.find_shots(data, rf.forced_cuts(ep, name, data["fps"])))
                save(os.path.join(work, name + ".reframe.json"), rf.report(plans, data["fps"]))
                rf.render(ep, name, partial, plans, data)
            r = verify(ep, partial, clip, final_name=out)
            if r["ok"]:
                os.replace(partial, out)
            status = "DONE" if r["ok"] else "CHECK (kept as .partial.mp4)"
            say(f"{status} {os.path.basename(out)} | {r['size']} | {r['duration']}s | {r['mb']}MB | {r['lufs']} LUFS | sheet: {r['sheet']}")
    say("RENDER FINISHED")


# ---------- status ----------

def status(ep):
    m = manifest(ep)
    work = os.path.join(ep, "work")
    say(f"{'snippet':32s} cut  pass2 final 4x5  vertical")
    for s in m["snippets"]:
        n = s["name"]
        flags = [os.path.exists(os.path.join(work, n + "_cut.mp4")), os.path.exists(os.path.join(work, n + ".pass2.json")),
                 os.path.exists(os.path.join(work, n + ".final.json")), os.path.exists(os.path.join(ep, n + ".mp4")),
                 os.path.exists(os.path.join(ep, n + "_VERTICAL.mp4"))]
        say(f"{n:32s} " + "  ".join("yes " if f else " -  " for f in flags))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").add_argument("url")
    w = sub.add_parser("words"); w.add_argument("episode"); w.add_argument("start"); w.add_argument("end")
    for c in ("cut", "transcribe", "status"):
        sub.add_parser(c).add_argument("episode")
    r = sub.add_parser("render"); r.add_argument("episode")
    r.add_argument("--format", choices=["both", "4x5", "vertical"], default="both"); r.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "ingest":
        ingest(a.url)
    elif a.cmd == "words":
        words_in(a.episode, a.start, a.end)
    else:
        {"cut": cut, "transcribe": transcribe, "status": status}.get(a.cmd, lambda e: render(e, a.format, a.force))(a.episode)
