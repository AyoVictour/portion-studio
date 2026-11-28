"""Weekly algorithm watch, cloud version (Mondays, 5 AM WAT): Sonnet on the editor's plan, with web search and page reading.

  python studio/jobs/algorithm_watch.py [--no-send]

Reads from the data repo (DATA_DIR/algorithm_watch/): the newest dated brief (to say what is NEW since then), sources.md (the
official pages to re-check), and platform_specs.json (DATA_DIR/platform_specs.json). Writes algorithm_watch/YYYY-MM-DD.md.
If the brief reports a spec change confirmed by an official source, a second narrow call proposes the updated specs file,
saved as algorithm_watch/platform_specs.proposed.json in the data repo for review: nothing edits the specs the renderer reads. The brief is sent to Telegram.
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import bot_job_result, claude, data_dir, log, now_wat, telegram  # noqa: E402

BRIEF_PROMPT = """You are doing the weekly "algorithm watch" for Portion Media: a Nigerian brand that clips sermons of well-known
pastors into YouTube Shorts and long-form, TikTok and Instagram Reels (X and Facebook secondarily). Goal this season: get the YouTube
channel past the Partner Program thresholds (January 2027) without being judged "reused content".

Today is {today}. The previous brief is below, dated {prev_date}. Re-check the official sources listed, search for the last 7 days of
reputable industry news (social media platform changes: ranking, originality / reused-content rules, monetization, specs, Nigeria
availability), and write ONLY what changed since the previous brief.

Rules:
- Open EVERY official page in the sources list with WebFetch (Instagram, Meta, Facebook, TikTok, YouTube, X). For the industry
  roll-ups and Nigeria sites, use WebSearch for the last 7 days instead. List only the pages that truly could not be read.
- Compare each field of the platform_specs.json given below with what the official pages now say.
- Every claim carries a link to where you read it. Mark anything seen only on blogs as "unverified, not acted on".
- If an official page could not be read, say which one, in a line. Do not guess its content.
- No filler: if a platform has no change, write "no change found" for it.
- Plain words, short. No headings other than the ones below. No em dashes.

Format (markdown):
# Algorithm Watch: {today_long}
Previous brief: {prev_date}.
## What changed
(numbered, one per item, with links; platforms with nothing: one line)
## What it means for Portion Media
(2-4 bullets, tied to what we do: clips, hook, our own words on each clip, long-form, posting)
## Actions
(numbered, concrete, small)
## Spec changes
(bullets, each naming the field in platform_specs.json and the new value with its official link; or "none")

--- SOURCES TO RE-CHECK ---
{sources}

--- PREVIOUS BRIEF ---
{prev}

--- platform_specs.json (current) ---
{specs}
"""

SPECS_PROMPT = """Below is a platform_specs.json and a brief that lists spec changes. Apply ONLY the changes in the brief's "Spec changes"
section that cite an official source. Return the complete updated JSON and nothing else (no code fence). Keep every other value exactly as is.
Set last_verified to {today} on every platform whose values you changed. If the "Spec changes" section says none or cites no official
source, return exactly: NO_CHANGE

--- BRIEF ---
{brief}

--- platform_specs.json ---
{specs}
"""


def newest(folder):
    files = sorted(f for f in glob.glob(os.path.join(folder, "20*.md")))
    return files[-1] if files else None


def keys_of(d, depth=2):
    if depth == 0 or not isinstance(d, dict):
        return set()
    return {k for k in d} | {f"{k}.{x}" for k, v in d.items() for x in keys_of(v, depth - 1)}


def main():
    folder = data_dir("algorithm_watch")
    now = now_wat()
    today = now.strftime("%Y-%m-%d")
    prev_path = newest(folder)
    prev = open(prev_path, encoding="utf-8").read() if prev_path else "(none)"
    prev_date = os.path.basename(prev_path)[:10] if prev_path else "none"
    src_path = os.path.join(folder, "sources.md")
    sources = open(src_path, encoding="utf-8").read() if os.path.exists(src_path) else "(no list: use the platforms' official blogs and help pages)"
    specs_file = os.environ.get("SPECS_FILE") or os.path.join(os.path.dirname(folder), "platform_specs.json")
    specs_now = open(specs_file, encoding="utf-8").read() if os.path.exists(specs_file) else "(not available)"
    prompt = BRIEF_PROMPT.format(specs=specs_now[:20000], today=today, today_long=now.strftime("%-d %b %Y") if os.name != "nt" else now.strftime("%d %b %Y"),
                                 prev_date=prev_date, sources=sources, prev=prev[:14000])
    log("watch: asking Sonnet for the brief")
    brief = claude(prompt, model="sonnet", tools=["WebSearch", "WebFetch"], max_turns=40, timeout=2400).strip()
    # checks in code: the answer is the brief, has its four sections, and cites links
    brief = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", brief)
    missing = [h for h in ("## What changed", "## What it means", "## Actions", "## Spec changes") if h not in brief]
    if missing or "http" not in brief:
        raise SystemExit(f"watch: the answer failed the checks (missing {missing or 'links'}); nothing saved")
    out = os.path.join(folder, today + ".md")
    if os.path.exists(out):
        out = os.path.join(folder, today + "b.md")
    open(out, "w", encoding="utf-8").write(brief + "\n")
    log("watch: brief saved,", len(brief), "characters")

    proposed = False
    specs_path = specs_file
    spec_section = brief.split("## Spec changes", 1)[1].strip().lower()
    if os.path.exists(specs_path) and spec_section and not spec_section.startswith("none") and "http" in spec_section:
        specs = open(specs_path, encoding="utf-8").read()
        try:
            ans = claude(SPECS_PROMPT.format(today=today, brief=brief, specs=specs), model="sonnet", max_turns=1, timeout=600).strip()
            ans = re.sub(r"^```(?:json)?\s*|\s*```$", "", ans)
            if ans != "NO_CHANGE":
                new, old = json.loads(ans), json.loads(specs)
                if keys_of(new) != keys_of(old):       # code check: same shape, only values may differ
                    log("watch: proposed specs changed the file's shape, dropped")
                else:
                    open(os.path.join(folder, "platform_specs.proposed.json"), "w", encoding="utf-8").write(json.dumps(new, indent=2) + "\n")
                    proposed = True
        except Exception as e:
            log("watch: specs step skipped:", str(e)[:120])

    msg = brief[:3500] + ("\n\nA new platform_specs file is proposed (saved in the data repo as algorithm_watch/platform_specs.proposed.json), not applied." if proposed else "")
    if "--no-send" not in sys.argv:
        telegram(msg)
        bot_job_result("algorithm_watch", {"text": brief[:3500], "specs_proposed": proposed})
    else:
        log("no-send: brief not printed (public logs)")


if __name__ == "__main__":
    main()
