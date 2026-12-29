"""A section of a YouTube video, fast: only the bytes of its minutes, in small ranges side by side.

yt-dlp's own section download goes through one ffmpeg connection, which YouTube slows down and sometimes refuses (25-28
Dec 2026: 67 to 421 s for three minutes of sermon). YouTube's mp4 / m4a files carry an index near their start (the
`sidx` box: every piece's size and length), so the bytes of a stretch are known: they are fetched in ranges of 8 MB,
several at once, put together, and cut with the same ffmpeg call yt-dlp would make (stream copy: no quality change).
fetch() returns False when anything is not as expected, and the caller uses the old way.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import time

import common as c

CHUNK = 8 << 20            # YouTube slows down requests over 10 MB
HEAD = 1 << 20             # the header and the index of an hours-long file fit in this


def boxes(data):
    """(type, start, end) of the top-level mp4 boxes that begin in `data`."""
    at = 0
    while at + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        if size == 1 and at + 16 <= len(data):
            size = struct.unpack(">Q", data[at + 8:at + 16])[0]
        if size < 8:
            return
        yield kind.decode("latin1"), at, at + size
        at += size


def index(data):
    """The file's pieces from its sidx box: (bytes before the index, [(first byte, one past the last, start s, end s), ...])."""
    for kind, a, b in boxes(data):
        if kind != "sidx":
            continue
        if b > len(data):
            raise ValueError("the index is longer than the part fetched")
        ver = data[a + 8]
        scale = struct.unpack(">I", data[a + 16:a + 20])[0]
        if ver == 0:
            t, first = struct.unpack(">II", data[a + 20:a + 28])
            p = a + 28
        else:
            t, first = struct.unpack(">QQ", data[a + 20:a + 36])
            p = a + 36
        n = struct.unpack(">H", data[p + 2:p + 4])[0]
        p += 4
        at, out = b + first, []
        for _ in range(n):
            size, dur, _sap = struct.unpack(">III", data[p:p + 12])
            p += 12
            if size >> 31:
                raise ValueError("an index of indexes")
            out.append((at, at + size, t / scale, (t + dur) / scale))
            at += size
            t += dur
        return a, out
    raise ValueError("no index")


def pieces_for(pieces, a, b):
    """The run of pieces that covers a..b seconds, one more in front when `a` sits at a piece's very start."""
    got = [i for i, (_, _, s, e) in enumerate(pieces) if e > a and s < b]
    if not got:
        raise ValueError("the section is outside the video")
    first = got[0] - (1 if got[0] and a - pieces[got[0]][2] < 0.2 else 0)
    return pieces[first:got[-1] + 1]


def ranges(url, spans, folder, headers, timeout):
    """Fetch byte spans [(first, one past the last), ...] side by side; returns their bytes joined, in order."""
    os.makedirs(folder, exist_ok=True)
    cfg = os.path.join(folder, "ranges.cfg")
    asked = "".join(f'header = "{k}: {v}"\n' for k, v in headers.items() if '"' not in str(v))
    codes = ""
    names = [os.path.join(folder, f"r{i:04d}").replace(os.sep, "/") for i in range(len(spans))]
    for _ in range(3):
        need = [i for i, (x, y) in enumerate(spans) if not os.path.exists(names[i]) or os.path.getsize(names[i]) != y - x]
        if not need:
            break
        with open(cfg, "w") as f:
            # "next" gives every range its own options: without it one `range` counts for all of them (29 Dec 2026)
            f.write("next\n".join(f'url = "{url}"\nrange = "{spans[i][0]}-{spans[i][1] - 1}"\noutput = "{names[i]}"\n'
                                  f'{asked}write-out = "%{{http_code}} "\nsilent\nlocation\nfail\nremove-on-error\nmax-time = 60\nretry = 2\nretry-delay = 2\n'
                                  for i in need))
        try:
            codes = subprocess.run(["curl", "--parallel", "--parallel-max", "6", "-K", cfg], capture_output=True, text=True, timeout=timeout).stdout
        except subprocess.TimeoutExpired:
            pass
    if any(not os.path.exists(n) or os.path.getsize(n) != y - x for n, (x, y) in zip(names, spans)):
        raise ValueError(f"{sum(not os.path.exists(n) for n in names)} of {len(names)} ranges didn't arrive ({os.path.basename(folder)}, {' '.join(sorted(set(codes.split()))) or 'no answer'})")
    return b"".join(open(n, "rb").read() for n in names)


def stream(fm, a, b, folder):
    """One stream's stretch as a plain mp4 on disk; returns (file, the second of the video it starts at)."""
    # what yt-dlp gives its own downloader for this address (its cookies too, when it names any)
    headers = dict(fm.get("http_headers") or {"User-Agent": "Mozilla/5.0"})
    jar = [x.split(";")[0].strip() for x in re.split(r";\s*(?=[^;=]+=[^;]*;\s*Domain)", fm.get("cookies") or "") if "=" in x]
    if jar:
        headers["Cookie"] = "; ".join(jar)
    size = int(fm.get("filesize") or 0)
    head = ranges(fm["url"], [(0, min(HEAD, size) if size else HEAD)], os.path.join(folder, "head"), headers, 60)
    before, pieces = index(head)
    mine = pieces_for(pieces, a, b)
    lo, hi = mine[0][0], mine[-1][1]
    body = ranges(fm["url"], [(x, min(hi, x + CHUNK)) for x in range(lo, hi, CHUNK)], os.path.join(folder, "body"), headers, 150)
    if any(body[x - lo + 4:x - lo + 8] not in (b"moof", b"styp", b"emsg", b"prft") for x, _, _, _ in mine):
        raise ValueError("the bytes are not where the index says")
    raw, plain = os.path.join(folder, "raw.mp4"), os.path.join(folder, "plain.mp4")
    with open(raw, "wb") as f:
        f.write(head[:before] + body)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-map", "0", "-c", "copy", plain], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise ValueError("the pieces don't open")
    return plain, mine[0][2]


def fetch(vid, a, b, out, fmt):
    """Seconds a..b of the video into `out` (mp4, streams copied). True when it worked; False = use the old way."""
    tmp = out[:-4] + "_fast"
    try:
        rc, o, err = c.ytdlp(["-J", "-f", fmt, "--", vid], timeout=120)
        if rc != 0:
            raise ValueError("no addresses")
        fms = json.loads(o).get("requested_formats") or []
        if len(fms) != 2 or any(f.get("ext") not in ("mp4", "m4a") or f.get("protocol") != "https" for f in fms):
            raise ValueError("not a plain mp4 + m4a pair: " + " ".join(f"{f.get('format_id')}/{f.get('ext')}/{f.get('protocol')}" for f in fms))
        fms.sort(key=lambda f: f.get("vcodec") == "none")
        # YouTube opens an address a few seconds after giving it out; asked earlier it answers 403 (29 Dec 2026).
        # yt-dlp's own downloader waits for the same moment
        wait = max(float(f.get("available_at") or 0) for f in fms) - time.time()
        c.log(f"addresses open in {max(0, wait):.0f} s")
        time.sleep(min(60, max(0.0, wait) + 1))
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for k, fm in enumerate(fms):
            f, t0 = stream(fm, a, b, os.path.join(tmp, str(k)))
            cmd += ["-ss", f"{max(0.0, a - t0):.3f}", "-t", f"{b - a:.3f}", "-i", f]
        r = subprocess.run(cmd + ["-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", out],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise ValueError("the cut failed")
        return True
    except Exception as e:  # noqa: BLE001
        why = str(e) if isinstance(e, ValueError) else type(e).__name__
        c.log(f"fast section not possible ({why[:80]}): the slower way")
        if os.path.exists(out):
            os.remove(out)
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
