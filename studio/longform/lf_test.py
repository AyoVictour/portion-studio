"""Cloud test of the long-form and cover tools, timed, compared with the laptop's own results.

  python studio/longform/lf_test.py <testdata dir> <out dir>

Testdata (a private release): sermon/ (longform.json, work/sections/sec_2250.mp4, work/<name>.lf.final.json), ref/ (frames,
chapters and thumbnails from the laptop's finished video), visual/ (a frame, a sound and the laptop's previews).
Runs the tools exactly as on the laptop (their own command lines): cut, words (Whisper), render, thumbnails (thumbnail.py)
and the prayer visual (longform_visual.py), prints the time of each, and compares with the laptop's output.
"""
import difflib
import json
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "cl", "projects", "portion_media", "tools"))
NAME = "private_relationship"
REPORT = {"steps": [], "checks": {}}


def run(step, cmd, **kw):
    t = time.time()
    print(f"start {step}", flush=True)
    r = subprocess.run(cmd, **kw)
    s = round(time.time() - t, 1)
    REPORT["steps"].append({"step": step, "seconds": s, "ok": r.returncode == 0})
    print(f"{'done' if r.returncode == 0 else 'FAILED'} {step} {s:.0f}s", flush=True)
    return r.returncode == 0


def probe(path, entry="format=duration"):
    return subprocess.run(["ffprobe", "-v", "error", "-show_entries", entry, "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip()


def lufs(path):
    r = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", r)
    return float(m[-1]) if m else None


def frame(path, t, w=640):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1", "-vf", f"scale={w}:-1", "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(p, np.uint8), cv2.IMREAD_COLOR)


def similarity(a, b):
    if a is None or b is None or a.shape != b.shape:
        return None
    return round(float(1 - np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))) / 255), 4)


def main(td, out):
    os.makedirs(out, exist_ok=True)
    sermon = os.path.join(td, "sermon")
    clips = os.path.join(sermon, "clips")
    os.makedirs(clips, exist_ok=True)
    # the tools sit next to the brand and core folders, as on the laptop
    import shutil
    for f in os.listdir(os.path.join(HERE, "tools")):
        shutil.copy2(os.path.join(HERE, "tools", f), TOOLS)
    py = sys.executable
    lg = os.path.join(TOOLS, "longform_gist.py")
    final = os.path.join(sermon, "work", f"{NAME}.lf.final.json")
    final_backup = open(final, "rb").read()

    only = os.environ.get("LF_ONLY", "")           # "covers" = skip the long stages (cut, Whisper, render) and test the covers and the visual only
    if not only:
        run("long-form: cut", [py, lg, "cut", sermon, NAME])
        run("long-form: Whisper on the cut", [py, lg, "words", sermon, NAME], env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1"})
    # the render uses the laptop's proofread words, so the comparison is picture for picture
    pass2 = os.path.join(sermon, "work", f"{NAME}.lf.pass2.json")
    if os.path.exists(pass2):
        a = [w["text"].lower().strip(".,?!:;\"'") for w in json.load(open(pass2, encoding="utf-8"))["words"]]
        b = [w["text"].lower().strip(".,?!:;\"'") for w in json.loads(final_backup)["words"]]
        REPORT["checks"]["whisper_vs_laptop_final_words"] = round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 4)
    open(final, "wb").write(final_backup)
    if not only:
        run("long-form: render", [py, lg, "render", sermon, NAME])

    mp4 = os.path.join(clips, f"{NAME}_longform.mp4")
    if os.path.exists(mp4):
        ref = os.path.join(td, "ref")
        dur = float(probe(mp4))
        REPORT["checks"]["duration_s"] = {"cloud": round(dur, 1), "laptop": 765.5}
        REPORT["checks"]["size_mb"] = round(os.path.getsize(mp4) / 1e6, 1)
        REPORT["checks"]["loudness_lufs"] = {"cloud": lufs(mp4), "laptop": -15.4}
        REPORT["checks"]["size_px"] = probe(mp4, "stream=width,height").replace("\n", " ")
        sims = {}
        for t in (5, 100, 300, 500, 700):
            sims[t] = similarity(frame(mp4, t), cv2.imread(os.path.join(ref, f"f_{t}.png")))
        REPORT["checks"]["frame_similarity_vs_laptop"] = sims
        ch_new = open(os.path.join(clips, f"{NAME}_chapters.txt"), encoding="utf-8").read()
        REPORT["checks"]["chapters_identical"] = ch_new == open(os.path.join(ref, f"{NAME}_chapters.txt"), encoding="utf-8").read()
        # a small look-at copy and a contact sheet for the report
        run("preview copy", ["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "34", "-preset", "veryfast", "-c:a", "aac", "-b:a", "64k",
                             os.path.join(out, "cloud_longform_preview.mp4")])
        tiles = [frame(mp4, t, 640) for t in (5, 100, 300, 500, 700, dur - 5)]
        tiles = [t for t in tiles if t is not None]
        rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles) - len(tiles) % 3, 3)]
        if rows:
            cv2.imwrite(os.path.join(out, "longform_sheet.jpg"), np.vstack(rows))
        shutil.copy2(os.path.join(clips, f"{NAME}_chapters.txt"), out)

    # covers: three thumbnails from the section
    env = {**os.environ, "THUMB_DELOGO": "30,30,340,150"}
    if os.path.exists(os.path.join(td, "photo.jpg")):
        env["THUMB_PHOTO"] = os.path.join(td, "photo.jpg")
    src = os.path.join(sermon, "work", "sections", "sec_2250.mp4")
    prefix = os.path.join(out, "cover_test")
    if run("covers: thumbnail.py (3 layouts)", [py, os.path.join(TOOLS, "thumbnail.py"), src, "30", "300", "Does He *Love* You?|~Watch before you say yes", prefix], env=env):
        for k in "ABC":
            p = f"{prefix}_thumb_{k}.jpg"
            REPORT["checks"][f"thumb_{k}_size"] = probe(p, "stream=width,height").replace("\n", " ") if os.path.exists(p) else "missing"

    # the prayer visual
    vis = os.path.join(td, "visual")
    proj = os.path.join(out, "visual_proj")
    os.makedirs(os.path.join(proj, "out"), exist_ok=True)
    os.makedirs(os.path.join(proj, "work"), exist_ok=True)
    if run("prayer visual: longform_visual.py (40 s loop + mux + thumbnail)",
           [py, os.path.join(TOOLS, "longform_visual.py"), proj, (os.path.join(td, "visual_frame.png") if os.path.exists(os.path.join(td, "visual_frame.png")) else os.path.join(vis, "f_11.png")), os.path.join(vis, "mix48.wav"), "30 MINUTES PRAYER SONG", "test_visual"]):
        poster, thumb = os.path.join(proj, "out", "test_visual_poster.png"), os.path.join(proj, "out", "test_visual_thumbnail.jpg")
        v = os.path.join(proj, "out", "test_visual.mp4")
        REPORT["checks"]["visual_video"] = {"duration_s": probe(v), "size_mb": round(os.path.getsize(v) / 1e6, 1), "px": probe(v, "stream=width,height").replace("\n", " ")}
        REPORT["checks"]["visual_thumbnail_vs_laptop_preview"] = similarity(cv2.imread(thumb), cv2.resize(cv2.imread(os.path.join(vis, "thumb_preview.jpg")), (1280, 720)))
        import shutil as sh
        sh.copy2(poster, out); sh.copy2(thumb, out)
        run("visual preview copy", ["ffmpeg", "-y", "-v", "error", "-i", v, "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "32", "-c:a", "aac", "-b:a", "64k", os.path.join(out, "visual_preview.mp4")])

    total = round(sum(s["seconds"] for s in REPORT["steps"] if not s["step"].endswith("preview copy")), 1)
    REPORT["total_seconds"] = total
    json.dump(REPORT, open(os.path.join(out, "report.json"), "w"), indent=1)
    print(json.dumps(REPORT, indent=1))
    sys.exit(0 if all(s["ok"] for s in REPORT["steps"]) else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
