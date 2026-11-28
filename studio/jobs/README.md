# Cloud jobs (chat B, 28 Nov 2026)

Daily traction snapshot, weekly traction report, weekly algorithm watch. Plain Python, run by GitHub Actions
(`.github/workflows/jobs_traction.yml`, `jobs_weekly.yml`), no PC involved.

| Job | When (WAT) | Script | Writes (data repo) |
|---|---|---|---|
| Traction snapshot | daily 21:30 (cron 20:30 UTC) | `traction_snapshot.py` | `traction/YYYY-MM-DD.json`, `traction/daily.csv` |
| Weekly traction report | Mondays 19:00 | `traction_report.py` | `traction/weekly/YYYY-MM-DD.md`, Telegram |
| Algorithm watch | Mondays 05:00 | `algorithm_watch.py` | `algorithm_watch/YYYY-MM-DD.md`, maybe `platform_specs.proposed.json`, Telegram |

## Data repo
The private repo named in the Actions **variable** `DATA_REPO` (the playbook repo is fine), checked out with the secret `DATA_PAT`
(a token with write access to it). Never the public repo: it holds numbers and briefs. Seeded with the laptop's history.

## Secrets / variables the jobs read
`DATA_PAT`, `YT_COOKIES` (the studio's YouTube login, file text), `CLAUDE_CODE_OAUTH_TOKEN`, `TG_BOT_TOKEN`, `TG_CHAT_ID`,
`WORKER_URL`, `RUNNER_SECRET` (same names as `studio.yml`), optional `IG_TOKEN` (see below). Variable: `DATA_REPO`.

## The hand-off call (chat A wires it in the Worker)
Each job ends with one call, a no-op while `WORKER_URL` / `RUNNER_SECRET` are not set:

    POST {WORKER_URL}/jobs/result
    Authorization: Bearer {RUNNER_SECRET}        User-Agent: portion-studio-runner/1.0
    {"kind": "traction_snapshot" | "weekly_report" | "algorithm_watch" | "longform", "at": "YYYY-MM-DD HH:MM", ...}

Payloads:
- `traction_snapshot`: `{tiktok_followers, instagram_followers, youtube_subscribers, youtube_videos, status:{tiktok,instagram,youtube:"ok"|"error"}}`
- `weekly_report`: `{text}` (already sent to Telegram directly)
- `algorithm_watch`: `{text, specs_proposed: bool}` (already sent to Telegram directly)
- `longform`: see `studio/longform/README.md`

Until the Worker has `/jobs/result`, the editor still gets the weekly report and the watch in Telegram (direct from the job).

## Instagram
GitHub's network gets HTTP 429 from Instagram's public page (tested 28 Nov). Asking again harder is not the answer. The official
route is the Instagram API with Instagram Login on the editor's own creator account: a long-lived token in the secret `IG_TOKEN`;
the job then reads `followers_count` and `media_count`, and refreshes the token on every run (kept in the data repo, `traction/.ig_token`).
Without the token the Instagram row is an error row and the report says "no reading".

## Not moved
Facebook / X / TikTok Studio / YouTube Studio numbers (logged-in only): the editor's phone screenshots, as before. YouTube Analytics
(watch hours) was never set up on the laptop either (no OAuth token existed); it needs a one-time Google sign-in, listed in STATE.
