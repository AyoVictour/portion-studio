"""Weekly traction report (Mondays 7 PM WAT), cloud version. Built from the daily snapshots in DATA_DIR/traction/daily.csv.

  python studio/jobs/traction_report.py [--no-send] [--no-model]

The numbers and the comparison are computed by code. Sonnet (Claude Code on the plan) only writes the three-line read at
the end, from the table it is given; if the plan refuses, the report goes out without it. Sent to the editor in Telegram
and saved to DATA_DIR/traction/weekly/YYYY-MM-DD.md. Facebook and X are login-walled and not covered.
"""
import csv
import datetime as dt
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WAT, bot_job_result, claude, data_dir, log, now_wat, telegram  # noqa: E402

GOAL_SUBS = 1000


def num(s):
    """'21' -> 21, '1.2K' -> 1200, '' -> None."""
    s = (s or "").strip().replace(",", "")
    m = re.fullmatch(r"([\d.]+)([KM]?)", s)
    if not m:
        return None
    return int(float(m.group(1)) * {"": 1, "K": 1_000, "M": 1_000_000}[m.group(2)])


def load(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                r["t"] = dt.datetime.strptime(r["taken_wat"], "%Y-%m-%d %H:%M").replace(tzinfo=WAT)
            except ValueError:
                continue
            rows.append(r)
    return rows


def series(rows, platform, item=None):
    """[(time, value)] for an account (item='account') or one video id (prefix match), oldest first, values that exist only."""
    out = []
    for r in rows:
        if r["platform"] != platform:
            continue
        it = r["item"]
        if (item == "account" and it == "account") or (item not in (None, "account") and it.split(" ", 1)[0] == item):
            v = num(r["followers_or_views"])
            if v is not None:
                out.append((r["t"], v))
    return out


def delta(ser, now, days=7):
    """(latest, change over about `days`, the date the comparison starts from). Compares with the newest value at least `days` old;
    when the history is shorter, with the oldest value and says so."""
    if not ser:
        return None, None, None
    latest = ser[-1]
    old = [s for s in ser if s[0] <= now - dt.timedelta(days=days)]
    base = old[-1] if old else ser[0]
    if base is latest:
        return latest[1], None, None
    return latest[1], latest[1] - base[1], base[0]


def build(rows, now):
    lines = []
    wk = now.strftime("%a %d %b %Y")
    lines.append(f"Portion Media: the week to {wk}")
    days_ok = sorted({r["t"].date() for r in rows if r["platform"] == "youtube" and r["item"] == "account" and r["followers_or_views"]
                      and r["t"] > now - dt.timedelta(days=7)})
    lines.append(f"({len(days_ok)} of the last 7 days have a YouTube reading)")
    lines.append("")
    facts = {}
    for label, plat in (("TikTok followers", "tiktok"), ("Instagram followers", "instagram"), ("YouTube subscribers", "youtube")):
        v, d, since = delta(series(rows, plat, "account"), now)
        facts[plat] = (v, d)
        if v is None:
            lines.append(f"{label}: no reading this week")
            continue
        ch = "" if d is None else f" ({d:+d} since {since.strftime('%a %d %b')})"
        lines.append(f"{label}: {v:,}{ch}")
    subs = facts["youtube"][0]
    if subs is not None:
        lines.append(f"Toward {GOAL_SUBS:,} subscribers: {subs:,} ({subs * 100 / GOAL_SUBS:.1f}%), {GOAL_SUBS - subs:,} to go")
    lines.append("")
    # videos: latest views, change over 7 days
    ids = {}
    for r in rows:
        if r["platform"] == "youtube" and r["item"] != "account":
            vid, _, title = r["item"].partition(" ")
            ids[vid] = (title, r["note"])
    vids = []
    for vid, (title, tab) in ids.items():
        v, d, since = delta(series(rows, "youtube", vid), now)
        if v is not None:
            vids.append((vid, title, tab, v, d))
    if vids:
        tot = sum(v for _, _, _, v, _ in vids)
        gained = sum(d for *_, d in vids if d)
        lines.append(f"YouTube views, all {len(vids)} videos: {tot:,} (+{gained:,} this week)")
        top = sorted([x for x in vids if x[4]], key=lambda x: -x[4])[:3]
        if top:
            lines.append("Gained most this week:")
            for _, title, tab, v, d in top:
                lines.append(f"  +{d:,}  {title[:70]} ({tab}, {v:,} total)")
        best = max(vids, key=lambda x: x[3])
        lines.append(f"Most viewed ever: {best[1][:70]} ({best[3]:,})")
        newc = []
        for vid, title, tab, v, d in vids:
            first = min(t for t, _ in series(rows, "youtube", vid))
            if first > now - dt.timedelta(days=7) and len(series(rows, "youtube", "account")) > 1:
                newc.append((title, tab, v))
        lines.append(f"Posted this week: {len(newc)}" + ("" if not newc else " (" + "; ".join(f"{t[:40]} {v:,}" for t, _, v in newc[:5]) + ")"))
    lines.append("")
    lines.append("Not covered: Facebook and X (login only); watch hours and retention (Studio only).")
    return "\n".join(lines), facts


def read(table):
    prompt = ("Below is Portion Media's weekly numbers table (a Nigerian sermon-clips brand: YouTube Shorts + long-form, TikTok, Instagram; goal: 1,000 YouTube subscribers, "
              "monetization in January 2027). Write exactly three short lines, plain words, no jargon, no cheering: (1) what moved, (2) what looks like the cause if the table shows one "
              "(otherwise say the table does not show it), (3) the one thing to do this week. Use only facts in the table. Do not invent numbers.\n\n" + table)
    return claude(prompt, model="sonnet", max_turns=1, timeout=300).strip()


def main():
    rows = load(os.path.join(data_dir("traction"), "daily.csv"))
    now = now_wat()
    text, facts = build(rows, now)
    if "--no-model" not in sys.argv:
        try:
            text += "\n\nRead:\n" + read(text)
        except Exception as e:
            log("model read skipped:", str(e)[:120])
    outdir = data_dir("traction/weekly")
    open(os.path.join(outdir, now.strftime("%Y-%m-%d") + ".md"), "w", encoding="utf-8").write(text + "\n")
    log("report built:", len(text), "characters")
    if "--no-send" not in sys.argv:
        telegram(text)
        bot_job_result("weekly_report", {"text": text})
    else:
        log("no-send: report not printed (public logs)")


if __name__ == "__main__":
    main()
