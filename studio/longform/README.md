# Long-form and covers in the cloud (chat B, 28 Nov 2026)

`tools/` holds the long-form and cover tools unchanged from the laptop (longform_gist.py, longform_visual.py, thumbnail.py,
engage_prompts.py; the editor's name scrubbed). At run time they are copied beside `studio/cl/.../brand` and `core`, so their
relative paths work as on the laptop. Refresh them from ContentLab with `local/sync_longform.py` (not in this repo).

| Piece | What | Started by |
|---|---|---|
| `longform_job.py` | one section -> cut -> Whisper -> proofread (Sonnet) -> render -> 3 thumbnails -> review copy -> Telegram | `longform.yml` (`gh workflow run longform.yml -f job=<id>`), payload from the bot (`GET /runner/job/{id}`) |
| `lf_test.py` | the same tools on a known sermon, timed, compared with the laptop's video | `longform_test.yml` (private repo with test data only) |
| `tg_upload.py` | the full file to Telegram over its app protocol (needs `TG_API_ID`, `TG_API_HASH`) | `longform_job.py` |

## Payload (kind `longform`)
    {"kind": "longform", "name": "short_slug",
     "source": {"video_id": "...", "start": 2250, "end": 3000},
     "spec": {hook, ranges, title, label, label_small, cold_open_label, chapters, prompts, delogo, blessing, vocabulary, keep},
     "thumb": {"face_s": 30, "inset_s": 300, "text": "Line one|Line *two*", "delogo": [x, y, w, h]}}
`spec` is the laptop's `longform.json` entry without `source`; every time is in section seconds.

## Reports back (`POST /runner/report`, kind `longform`)
`started`, then `done` with `{duration_s, size_mb, proofread_changes, sent:{review,full}, chapters, full_file, steps:[{step,s,ok}]}`
or `failed` with `{reason, detail}`.

## Delivery
Telegram's bot service stops at 50 MB, so the chat gets a review copy (854 px, under 46 MB), the three thumbnails and the chapters.
The full 1280x720 file goes over Telegram's app protocol when `TG_API_ID` and `TG_API_HASH` are set as secrets (an app id and hash
from my.telegram.org; the pair already made for Night School works). Without them the full file stays on the runner and is lost when it ends.
Public logs print step names and times only; nothing is stored as a run artifact.
