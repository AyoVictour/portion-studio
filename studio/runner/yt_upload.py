"""Upload a finished Short to the brand's own YouTube channel as PRIVATE (the bot makes it public on the editor's ✅).

Off unless the sign-in exists (secrets YT_CLIENT_ID, YT_REFRESH_TOKEN, and YT_CLIENT_SECRET when the client has one).
Google's own pages, read 25 Dec 2026:
- videos.insert takes the youtube.force-ssl scope (so do videos.update and videos.delete, which the bot uses);
  uploads from unverified API projects are no longer locked to private (revision history, 2 Nov 2026);
  100 uploads a day per project, in their own quota bucket.
- Resumable upload: POST the video's details to .../upload/youtube/v3/videos?uploadType=resumable&part=..., with
  X-Upload-Content-Length and X-Upload-Content-Type; the answer's Location header is the upload address; PUT the file
  there (201 = done, the body is the video); after a break, PUT "Content-Range: bytes */<size>" answers 308 with a
  Range header saying how much arrived, and the rest is sent from the next byte.
- paidProductPlacementDetails.hasPaidProductPlacement must be sent as false; it no longer defaults to it (16 Nov 2026).
Nothing about the video is printed: the public log shows the step's name and time only.
"""
import json
import os
import re
import time

TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
RETRY = (500, 502, 503, 504)


def on():
    return bool(os.environ.get("YT_CLIENT_ID") and os.environ.get("YT_REFRESH_TOKEN"))


def token():
    import requests
    data = {"client_id": os.environ["YT_CLIENT_ID"], "refresh_token": os.environ["YT_REFRESH_TOKEN"], "grant_type": "refresh_token"}
    if os.environ.get("YT_CLIENT_SECRET"):
        data["client_secret"] = os.environ["YT_CLIENT_SECRET"]
    j = requests.post(TOKEN_URL, data=data, timeout=30).json()
    if not j.get("access_token"):
        raise RuntimeError(f"YouTube sign-in refused: {j.get('error')} {j.get('error_description', '')}".strip())
    return j["access_token"]


def clean(text, most):
    """YouTube refuses angle brackets in titles and descriptions."""
    return re.sub(r"[<>]", "", text or "").strip()[:most]


def details(title, description):
    return {"snippet": {"title": clean(title, 100), "description": clean(description, 5000), "categoryId": "22"},
            "status": {"privacyStatus": "private", "selfDeclaredMadeForKids": False, "embeddable": True,
                       "publicStatsViewable": True, "license": "youtube"},
            "paidProductPlacementDetails": {"hasPaidProductPlacement": False}}


def upload(path, title, description, tries=6):
    """Returns the new video's id. Raises RuntimeError with YouTube's own words when it refuses."""
    import requests
    tok = token()
    size = os.path.getsize(path)
    auth = {"Authorization": "Bearer " + tok}
    r = requests.post(UPLOAD_URL, params={"uploadType": "resumable", "part": "snippet,status,paidProductPlacementDetails"},
                      headers={**auth, "Content-Type": "application/json; charset=UTF-8", "X-Upload-Content-Length": str(size),
                               "X-Upload-Content-Type": "video/mp4"},
                      data=json.dumps(details(title, description)).encode("utf-8"), timeout=60)
    where = r.headers.get("Location")
    if r.status_code != 200 or not where:
        raise RuntimeError(f"YouTube refused the upload ({r.status_code}): {said(r)}")
    sent = 0
    for attempt in range(tries):
        try:
            with open(path, "rb") as f:
                f.seek(sent)
                head = {**auth, "Content-Type": "video/mp4", "Content-Length": str(size - sent)}
                if sent:
                    head["Content-Range"] = f"bytes {sent}-{size - 1}/{size}"
                r = requests.put(where, headers=head, data=f, timeout=1800)
            if r.status_code in (200, 201):
                return r.json()["id"]
            if r.status_code not in RETRY:
                raise RuntimeError(f"YouTube refused the upload ({r.status_code}): {said(r)}")
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(min(60, 5 * 2 ** attempt))
        # how much arrived before the break
        try:
            q = requests.put(where, headers={**auth, "Content-Length": "0", "Content-Range": f"bytes */{size}"}, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            continue
        if q.status_code in (200, 201):
            return q.json()["id"]
        if q.status_code == 308:
            got = re.search(r"-(\d+)$", q.headers.get("Range", ""))
            sent = int(got.group(1)) + 1 if got else 0
        elif q.status_code == 404:
            raise RuntimeError("YouTube's upload session expired before the file arrived")
    raise RuntimeError("the upload to YouTube kept breaking off")


def said(r):
    try:
        return str(r.json()["error"]["message"])[:300]
    except Exception:  # noqa: BLE001
        return (r.text or "")[:200]
