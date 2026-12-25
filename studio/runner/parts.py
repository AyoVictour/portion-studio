"""Hand-overs between the machines that share one clip's render.

A clip's render is split over several machines (make.py, stage by stage: prepare -> render pieces -> join and send).
What one machine made travels to the next as a run artifact, and this repo is public, so nothing travels readable:
every hand-over is ONE tar, encrypted with AES-256 (gpg, symmetric) under a key made from the runner's secret and
the job's id. Without the secret an artifact is noise. Artifacts are deleted when the clip is sent (and expire in a
day if a run dies first).
"""
import glob
import hashlib
import json
import os
import subprocess
import tarfile
import time

TEMP = os.environ.get("RUNNER_TEMP") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "out")
OUT = os.path.join(TEMP, "handover")       # what this machine passes on (the workflow uploads <name>.bin from here)
IN = os.path.join(TEMP, "taken")           # what earlier machines passed on (the workflow downloads into here)
ORDER = {"prep": 0, "fix": 1, "first": 2}  # unpacked in this order: a fix's files replace the first round's


def _keyfile():
    k = hashlib.sha256(f"handover:{os.environ['JOB_ID']}:{os.environ['RUNNER_SECRET']}".encode()).hexdigest()
    p = os.path.join(TEMP, ".handover_key")
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(k)
    return p


def _gpg(args):
    kf = _keyfile()
    try:
        r = subprocess.run(["gpg", "--batch", "--yes", "--quiet", "--pinentry-mode", "loopback", "--passphrase-file", kf, *args],
                           capture_output=True, text=True)
    finally:
        os.remove(kf)
    if r.returncode != 0:
        raise RuntimeError("hand-over encryption failed: " + r.stderr[-300:])


def pack(root, name, rels):
    """Files `rels` (relative to `root`; missing ones are skipped) as one encrypted hand-over called `name`."""
    os.makedirs(OUT, exist_ok=True)
    tar = os.path.join(OUT, name + ".tar")
    with tarfile.open(tar, "w") as t:
        for rel in rels:
            p = os.path.join(root, rel)
            if os.path.exists(p):
                t.add(p, arcname=rel)
    _gpg(["--symmetric", "--cipher-algo", "AES256", "--compress-algo", "none", "-o", tar[:-4] + ".bin", tar])
    os.remove(tar)


def unpack(root):
    """Every hand-over this machine was given, opened into `root`. Returns their names."""
    os.makedirs(root, exist_ok=True)
    names = []
    for f in sorted(glob.glob(os.path.join(IN, "**", "*.bin"), recursive=True),
                    key=lambda f: (ORDER.get(os.path.basename(f)[:-4], 9), f)):
        tar = f[:-4] + ".tar"
        _gpg(["-o", tar, "--decrypt", f])
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
        os.remove(tar)
        names.append(os.path.basename(f)[:-4])
    return names


def output(values):
    """Values for the next jobs of the workflow (how many machines, whether a fix round follows)."""
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write(f"{k}={v}\n")


def hand_over(state, root, name, rels, outputs):
    """This machine's part of the job is done: its state and files go on to the next machines."""
    state["t_handed"] = time.time()
    os.makedirs(os.path.join(root, "work"), exist_ok=True)
    with open(os.path.join(root, "work", "state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pack(root, name, list(rels) + ["work/state.json"])
    output(outputs)


def take_over(root):
    """The files and the state the earlier machines handed over."""
    got = unpack(root)
    if "prep" not in got:
        raise RuntimeError("the prepared clip didn't arrive from the first machine")
    return json.load(open(os.path.join(root, "work", "state.json"), encoding="utf-8"))
