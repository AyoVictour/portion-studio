import os
import sys
import subprocess
import argparse
import ast

# Re-encode instead of stream copy: the source has keyframes ~6s apart, so "-c copy"
# cuts start late on video (frozen frames) and drift A/V across jump cuts.
VIDEO_ARGS = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p"]
AUDIO_ARGS = ["-c:a", "aac", "-b:a", "192k"]
FADE = 0.015  # seconds of audio fade at each segment edge, removes clicks at jump cuts
# Every cut is 1920x1080 so the renderers (4:5 card, 9:16 reframe) can rely on one size. No-op for 1080p sources.
# Wider-than-16:9 sources (episode 2 is 1920x1012) are filled and centre-cropped, not padded: black bars inside
# the brand card read as a bug, and losing ~3% of each side keeps both faces of a split-screen two-shot.
NORMALISE = "scale=1920:1080:force_original_aspect_ratio=increase:flags=lanczos,crop=1920:1080,setsar=1"


def to_seconds(timestamp):
    parts = [float(p) for p in str(timestamp).split(":")]
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def process_video(input_path, output_path, timestamps):
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        return False

    segments = [(to_seconds(start), to_seconds(end)) for start, end in timestamps]
    for start, end in segments:
        if end <= start:
            print(f"Error: segment end {end} is not after start {start}.")
            return False

    # One input per segment, each seeked accurately, then joined with the concat filter in a single encode
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for start, end in segments:
        cmd += ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", input_path]

    filters = []
    for index, (start, end) in enumerate(segments):
        duration = end - start
        filters.append(f"[{index}:v]setpts=PTS-STARTPTS,{NORMALISE}[v{index}]")
        filters.append(
            f"[{index}:a]asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={FADE},afade=t=out:st={duration - FADE:.3f}:d={FADE}[a{index}]"
        )
    joined = "".join(f"[v{i}][a{i}]" for i in range(len(segments)))
    filters.append(f"{joined}concat=n={len(segments)}:v=1:a=1[v][a]")

    cmd += ["-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]"]
    cmd += VIDEO_ARGS + AUDIO_ARGS + ["-movflags", "+faststart", output_path]

    label = "single clip" if len(segments) == 1 else f"{len(segments)} segments (jump cut)"
    print(f"Cutting {label} to {output_path}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"FFmpeg process failed:\n{result.stderr[-2000:]}")
        return False
    print("Success.")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timestamps", required=True)
    args = parser.parse_args()
    parsed_timestamps = ast.literal_eval(args.timestamps)
    sys.exit(0 if process_video(args.input, args.output, parsed_timestamps) else 1)
