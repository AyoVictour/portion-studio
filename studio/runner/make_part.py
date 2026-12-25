"""One render machine's share of a clip (see make.py and parts.py): open the prepared clip, render this machine's
pieces with pm_clip (the same two encodes the whole render uses), pass the pieces on encrypted.

Env: PART (this machine's number, from 0), PARTS_OF (how many machines), JOB_ID + RUNNER_SECRET (the hand-over key).
The log says only how many pieces were made and how long it took.
"""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parts  # noqa: E402

CL = os.path.abspath(os.path.join(HERE, "..", "cl"))
PM = os.path.join(CL, "projects", "portion_media", "tools", "pm_clip.py")
SERMON = os.path.join(CL, "projects", "portion_media", "sermons", "JOB")
NAME = "clip"


def main():
    t0 = time.time()
    m, of = int(os.environ["PART"]), int(os.environ["PARTS_OF"])
    got = parts.unpack(SERMON)
    if "prep" not in got:
        sys.exit("the prepared clip didn't arrive")
    os.utime(os.path.join(SERMON, "work", NAME + ".track.npz"))        # newer than the cut: the framing is not redone
    t1 = time.time()
    r = subprocess.run([sys.executable, PM, "parts", SERMON, NAME, "--machine", str(m), "--of", str(of)], cwd=CL,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1500,
                       env=dict(os.environ, DO_NOT_TRACK="1"))
    line = next((l for l in r.stdout.splitlines() if l.startswith("PARTS")), "")
    if r.returncode != 0 or not line:
        # the reason, without any of the clip's own words (this log is public): quoted text is blanked
        why = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", (r.stderr or r.stdout or "")[-500:])
        print("render failed: " + why)
        sys.exit(1)
    made = sorted(f for f in os.listdir(os.path.join(SERMON, "work", "parts")) if f.startswith(NAME + "_") and "_base_" not in f)
    parts.pack(SERMON, f"part-{m}", ["work/parts/" + f for f in made])
    print(f"{line.split(':', 1)[-1].strip()} | opened {t1 - t0:.0f}s, rendered {time.time() - t1:.0f}s")


if __name__ == "__main__":
    main()
