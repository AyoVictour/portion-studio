import re
import sys
import argparse

# Keep in sync with caption_guidelines.md > Hard Rules
BANNED = [
    "delve", "explore", "realm", "testament", "vibrant", "unlock", "navigate",
    "tapestry", "landscape", "journey", "elevate", "game-changer", "game changer",
    "seamless", "leverage", "robust", "embark", "dive in", "deep dive", "crucial",
    "pivotal", "foster", "harness", "in today's world", "let that sink in",
    "here's the thing",
]
DASHES = {"—": "em dash", "–": "en dash"}
X_LIMIT = 280


def x_length(text):
    # X's weighted count: these code point ranges weigh 1, everything else weighs 2
    light = [(0, 4351), (8192, 8205), (8208, 8223), (8242, 8247)]
    return sum(1 if any(a <= ord(c) <= b for a, b in light) else 2 for c in text)


def check(path, limit):
    text = open(path, encoding="utf-8").read()
    captions = re.findall(r"\*\*Caption ([0-9]+[A-Z])[^\n]*\n```\n(.*?)```", text, re.S)
    if not captions:
        print("No captions found. Expected blocks like: **Caption 1A (...):** followed by a ``` block.")
        return False

    passed = True
    for name, dash in DASHES.items():
        count = text.count(name)
        if count:
            print(f"FAIL: {count} {dash}(es) in file")
            passed = False

    for label, caption in captions:
        caption = caption.rstrip("\n")
        problems = []
        length = x_length(caption)
        if length > limit:
            problems.append(f"{length}/{limit} chars")
        hits = [w for w in BANNED if re.search(r"\b" + re.escape(w) + r"\b", caption.lower())]
        if hits:
            problems.append(f"banned words: {hits}")
        if "http" in caption:
            problems.append("link in post body")
        status = "OK" if not problems else "FAIL " + "; ".join(problems)
        print(f"{label}: {length}/{limit} {status}")
        passed = passed and not problems

    print("ALL CHECKS:", "PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("proposals", help="path to a snippet_proposals.md file")
    parser.add_argument("--limit", type=int, default=X_LIMIT, help="character limit (raise if the account has X Premium)")
    args = parser.parse_args()
    sys.exit(0 if check(args.proposals, args.limit) else 1)
