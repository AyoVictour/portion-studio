#!/bin/bash
# Chat B's test loop: copy my folders into the private scratch repo (AyoVictour/pm-jobs-scratch) and push, so the
# workflows run there before the public repo exists. Not part of the product.
set -e
ROOT=/c/dev/bots/portion_media_studio
SP="${SCRATCH_DIR:-/c/Users/victo/AppData/Local/Temp/claude/d0800039e4cd174a/b2724fb8-80a3-4a0b-a855-3607ae963a5f/scratchpad}"
export GH_CONFIG_DIR=$ROOT/.secrets/gh
cd "$SP"
if [ ! -d code/.git ]; then
  git clone -q https://github.com/AyoVictour/pm-jobs-scratch.git code
  git -C code config user.name studio; git -C code config user.email "94526560+AyoVictour@users.noreply.github.com"
fi
cd code
git pull -q --rebase 2>/dev/null || true
mkdir -p studio .github/workflows
rm -rf studio/jobs studio/longform
cp -r $ROOT/studio/jobs studio/jobs; rm -rf studio/jobs/dev studio/jobs/_local_data studio/jobs/__pycache__
[ -d $ROOT/studio/longform ] && cp -r $ROOT/studio/longform studio/longform
[ -d studio/cl ] || cp -r $ROOT/studio/cl studio/cl
cp $ROOT/studio/requirements.txt studio/requirements.txt
for f in $ROOT/.github/workflows/jobs_*.yml $ROOT/.github/workflows/longform*.yml; do [ -f "$f" ] && cp "$f" .github/workflows/; done
find . -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
git add -A
git diff --cached --quiet && { echo "no changes"; exit 0; }
git commit -qm "${1:-update}"
git push -q origin HEAD:main
echo pushed
