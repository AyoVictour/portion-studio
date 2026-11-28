"""Scout the followed official channels (job kind "scout"): who is live now, which new sermons are up, which events are
running or coming ("PRE-<event>", "Day N", "Convention", "Conference", "Camp", "Congress"...).

Payload: {"seen": [video ids the bot already knows], "since_h": 36, "videos": false}
Channels come from the private playbook (channels.json). One flat read of each channel's /streams tab (and /videos when
asked), a few at a time, so YouTube is never hit in a burst. Reports {lives, uploads, events} to the bot; the bot decides
what to listen to and what to propose.
"""
import concurrent.futures as cf
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c  # noqa: E402

EVENT = re.compile(r"\b(PRE[- ]?[A-Z][A-Z0-9]{2,}|DAY\s*\d+|CONVENTION|CONFERENCE|CAMP|CONGRESS|RETREAT|CROSSOVER|SHILOH|REBOOT|"
                   r"KPGWC|TGA|WOFBEC|GENERAL ASSEMBLY|HOLY GHOST|ENCOUNTER|SUMMIT|FESTIVAL|EXPERIENCE)\b", re.I)


# event cards: named events and the build-up to them ("PRE-REBOOT", "KPGWC2026", "TGA", "Shiloh"), never daily programmes
NAMED = re.compile(r"\b(PRE[- ](?!SERVICE|RECORDED)[A-Z][A-Z0-9]{2,}|KPGWC|TGA|WOFBEC|SHILOH|REBOOT CAMP|YMR|HOLY GHOST CONGRESS|CROSSOVER|"
                   r"[A-Z]+\s+(?:CONVENTION|CONFERENCE|CAMP|CONGRESS|RETREAT|SUMMIT|GENERAL ASSEMBLY))(?![A-Z])", re.I)


def event_key(title):
    """A stable name for an event from a stream title: drop dates, day numbers and sessions."""
    t = re.sub(r"\|\|?|[-–:#]", " ", title.upper())
    t = re.sub(r"\b(DAY|NIGHT|SESSION|PART|PT)\s*\d+\b|\b\d{1,2}(ST|ND|RD|TH)?\b|\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\b|\b20\d\d\b"
               r"|\b(MORNING|AFTERNOON|EVENING|VIGIL|LIVE|SERVICE|GRAND FINALE|FINALE|OPENING)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:60]


def tab(url, n):
    rc, out, err = c.ytdlp(["--flat-playlist", "--playlist-end", str(n), "-J", "--extractor-args", "youtubetab:approximate_date", url], timeout=120)
    if rc != 0 or not out.strip():
        return None, err.strip()[-200:]
    return json.loads(out), ""


def scan(ch, videos, since_h, seen):
    lives, uploads, events, errs = [], [], [], []
    now = time.time()
    for kind in (["streams", "videos"] if videos else ["streams"]):
        d, err = tab(ch["url"].rstrip("/") + "/" + kind, 8 if kind == "streams" else 4)
        if d is None:
            errs.append(f"{ch['name']} {kind}: {err}")
            continue
        for e in d.get("entries") or []:
            vid, title = e.get("id"), e.get("title") or ""
            st = e.get("live_status") or ""
            ts = e.get("release_timestamp") or e.get("timestamp")
            item = {"video": vid, "channel": ch["name"], "title": title, "label": ch["label"], "views": e.get("view_count"),
                    "duration": e.get("duration"), "big": bool(ch.get("big")), "event": bool(EVENT.search(title))}
            ev = NAMED.search(title)
            if ev and (st in ("is_live", "is_upcoming") or (ts and now - ts < 7 * 86400)):
                name = re.sub(r"PRE[- ]?", "Pre-", ev.group(1).upper()).replace("PRE-", "Pre-")
                events.append({"key": f"{ch['name']}|{name.upper()}", "name": name, "channel": ch["name"], "title": title})
            if st == "is_live":
                lives.append(item)
            elif st in ("was_live", "not_live", "") and vid not in seen:
                if e.get("duration") and e["duration"] < 1200:
                    continue                                   # Shorts and trailers: not sermons
                if ts and now - ts > since_h * 3600:
                    continue
                if not ts and kind == "streams" and (d.get("entries") or [None])[0] is not e and \
                        (d.get("entries") or [None])[1] is not e:
                    continue                                   # no date: only the two newest count as new
                uploads.append(item)
    return lives, uploads, events, errs


def main():
    pay = c.job()
    c.report("progress", note="started")
    chans = (c.playbook_file("channels.json", {}) or {}).get("channels", [])
    seen = set(pay.get("seen") or [])
    lives, uploads, events, errs = [], [], [], []
    with c.Step(f"scan {len(chans)} channels"):
        with cf.ThreadPoolExecutor(3) as ex:
            for l, u, e, er in ex.map(lambda ch: scan(ch, pay.get("videos", False), pay.get("since_h", 36), seen), chans):
                lives += l
                uploads += u
                events += e
                errs += er
    if any(c.BOT_WALL.search(x) for x in errs) and len(errs) > len(chans) // 2:
        c.report("failed", reason="youtube login refused (bot check) on most channels: " + errs[0][:200])
        return
    # one event card per event name
    ev = {}
    for e in events:
        ev.setdefault(e["key"], e)
    c.report("scout", lives=lives, uploads=uploads, events=list(ev.values()), errors=errs[:10], channels=len(chans))
    c.log(f"{len(lives)} live, {len(uploads)} new, {len(ev)} events, {len(errs)} channel errors")


if __name__ == "__main__":
    c.guarded(main)
