"""Daily public traction snapshot, cloud version (moved off the laptop's Windows task, 28 Nov 2026).

  python studio/jobs/traction_snapshot.py            # reads secret YT_COOKIES (cookie file text) from the environment

Same numbers and same files as the laptop job, so the history continues: DATA_DIR/traction/YYYY-MM-DD.json (everything
fetched) and DATA_DIR/traction/daily.csv (one row per account / video).
  TikTok    profile page, Android Chrome UA (followers, likes, videos)
  Instagram profile page, Googlebot UA, meta description (followers, posts)
  YouTube   yt-dlp channel Shorts + Videos: subscribers, then exact views / likes / comments per video
Each source fails on its own; a failure is recorded and retried, the others still run. Facebook and X are login-walled
and are not fetched.
Exit code: 0 when at least one platform worked, 1 when all three failed (the workflow then alerts).
"""
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bot_job_result, data_dir, log, now_wat, telegram  # noqa: E402

# The account names live in the private data repo (traction/accounts.json: {"tiktok": ..., "instagram": ..., "youtube": "@..."}), not in this public code.
def _accounts():
    path = os.path.join(data_dir("traction"), "accounts.json")
    a = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    return a.get("tiktok", ""), a.get("instagram", ""), a.get("youtube", "")


TIKTOK, INSTAGRAM, YOUTUBE = _accounts()
ANDROID = "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36"
GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


def get(url, ua):
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Language": "en-US,en;q=0.9"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")


def tiktok():
    h = get(f"https://www.tiktok.com/@{TIKTOK}", ANDROID)
    m = re.search(r'<script id="__UNIVERSAL_DATA_FOR_REHYDRATION__"[^>]*>(.*?)</script>', h, re.S)
    if not m:
        raise ValueError("no profile data in the page (blocked or changed)")
    stats = json.loads(m.group(1))["__DEFAULT_SCOPE__"]["webapp.user-detail"]["userInfo"]["stats"]
    return {"followers": stats["followerCount"], "likes": stats["heartCount"], "videos": stats["videoCount"]}


def instagram():
    """Official route first: Instagram API with Instagram Login (the editor's own creator account, a token he creates once).
    Without a token, one plain public-page read; GitHub's network is refused by Instagram (HTTP 429, 28 Nov), so that
    read is expected to fail from the cloud and is recorded as such, never retried in a loop."""
    tok = _ig_token()
    if tok:
        d = json.loads(get(f"https://graph.instagram.com/v21.0/me?fields=followers_count,media_count&access_token={tok}", "studio"))
        return {"followers": str(d["followers_count"]), "posts": str(d["media_count"])}
    h = get(f"https://www.instagram.com/{INSTAGRAM}/", GOOGLEBOT)
    m = re.search(r'<meta (?:name="description" content|content)="([^"]*)"(?: name="description")?', h)
    desc = m.group(1) if m else ""
    num = lambda label: (re.search(r"([\d.,]+[KM]?) " + label, desc) or [None, None])[1]
    if not num("Followers"):
        raise ValueError("no profile description (blocked or handle changed)")
    return {"followers": num("Followers"), "posts": num("Posts")}


def _ig_token():
    """The long-lived token lives in the data repo (traction/.ig_token) once refreshed; the secret IG_TOKEN seeds it.
    Each run extends it by another 60 days, so it never lapses while the job runs."""
    path = os.path.join(data_dir("traction"), ".ig_token")
    tok = open(path).read().strip() if os.path.exists(path) else os.environ.get("IG_TOKEN", "").strip()
    if not tok:
        return None
    try:
        d = json.loads(get(f"https://graph.instagram.com/refresh_access_token?grant_type=ig_refresh_token&access_token={tok}", "studio"))
        tok = d.get("access_token", tok)
        open(path, "w").write(tok)
    except Exception as e:                  # a token younger than 24 h cannot be refreshed yet: keep using it
        log("instagram token refresh skipped:", type(e).__name__)
    return tok


def _cookie_file():
    """The saved login is copied to a temp file: yt-dlp rewrites cookie files, and the secret must never change."""
    txt = os.environ.get("YT_COOKIES", "")
    if not txt.strip():
        return None
    p = os.path.join(tempfile.mkdtemp(), "cookies.txt")
    open(p, "w", encoding="utf-8", newline="\n").write(txt if txt.endswith("\n") else txt + "\n")
    return p


def youtube():
    ck = _cookie_file()
    ytdlp = ["yt-dlp", "--js-runtimes", "node"] + (["--cookies", ck] if ck else [])
    out = {"subscribers": None, "videos": []}
    for tab in ("shorts", "videos"):
        r = subprocess.run([*ytdlp, "--flat-playlist", "-J", f"https://www.youtube.com/{YOUTUBE}/{tab}"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        if r.returncode:
            log("youtube", tab, "list failed (exit", r.returncode, ")")
            continue
        d = json.loads(r.stdout)
        out["subscribers"] = out["subscribers"] or d.get("channel_follower_count")
        for e in d.get("entries") or []:
            v = {"id": e["id"], "title": e.get("title"), "tab": tab, "views": e.get("view_count")}
            time.sleep(2)                      # the Shorts shelf rounds views (1.4K): each video's own page has exact counts
            p = subprocess.run([*ytdlp, "--skip-download", "--ignore-no-formats-error", "--print",
                                "%(view_count)s|%(like_count)s|%(comment_count)s|%(upload_date)s",
                                f"https://www.youtube.com/watch?v={e['id']}"],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            parts = p.stdout.strip().splitlines()[-1].split("|") if p.stdout.strip() else []
            if len(parts) == 4:
                v.update(views=int(parts[0]) if parts[0].isdigit() else v["views"],
                         likes=int(parts[1]) if parts[1].isdigit() else None,
                         comments=int(parts[2]) if parts[2].isdigit() else None, uploaded=parts[3])
            out["videos"].append(v)
    if out["subscribers"] is None and not out["videos"]:
        raise ValueError("yt-dlp returned nothing")
    return out


def attempt(fn, tries=3):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            if "429" in str(e):               # refused: asking again only makes it worse
                break
            time.sleep(10 * (i + 1))
    return {"error": f"{type(last).__name__}: {last}"[:300]}


def main():
    out = data_dir("traction")
    now = now_wat()
    snap = {"taken_wat": now.strftime("%Y-%m-%d %H:%M"), "source": "cloud"}
    for name, fn in (("tiktok", tiktok), ("instagram", instagram), ("youtube", youtube)):
        t0 = time.time()
        snap[name] = attempt(fn)
        log(f"{name}: {'ERROR ' + snap[name]['error'].split(':')[0] + ' ' + (re.findall(r'HTTP Error \d+', snap[name]['error']) or [''])[0] if 'error' in snap[name] else 'ok'} ({time.time() - t0:.0f}s)")
    name = now.strftime("%Y-%m-%d")
    if os.path.exists(os.path.join(out, name + ".json")):          # a second run the same day never overwrites the first
        name = now.strftime("%Y-%m-%d_%H%M")
    json.dump(snap, open(os.path.join(out, name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    path = os.path.join(out, "daily.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["taken_wat", "platform", "item", "followers_or_views", "likes", "comments_or_posts", "note"])
        t = snap["taken_wat"]
        tt, ig, yt = snap["tiktok"], snap["instagram"], snap["youtube"]
        w.writerow([t, "tiktok", "account", tt.get("followers"), tt.get("likes"), tt.get("videos"), tt.get("error", "")])
        w.writerow([t, "instagram", "account", ig.get("followers"), "", ig.get("posts"), ig.get("error", "")])
        w.writerow([t, "youtube", "account", yt.get("subscribers"), "", "", yt.get("error", "")])
        for v in yt.get("videos", []):
            w.writerow([t, "youtube", f"{v['id']} {v.get('title', '')}", v.get("views"), v.get("likes"), v.get("comments"), v["tab"]])
    status = {k: ("error" if "error" in snap[k] else "ok") for k in ("tiktok", "instagram", "youtube")}
    log("SNAPSHOT", snap["taken_wat"], status)
    summary = {"tiktok_followers": snap["tiktok"].get("followers"), "instagram_followers": snap["instagram"].get("followers"),
               "youtube_subscribers": snap["youtube"].get("subscribers"),
               "youtube_videos": len(snap["youtube"].get("videos", [])), "status": status}
    bot_job_result("traction_snapshot", summary)
    if all(v == "error" for v in status.values()):
        telegram("Traction snapshot: all three platforms failed today. Details are in the run log.")
        sys.exit(1)


if __name__ == "__main__":
    main()
