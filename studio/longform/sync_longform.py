"""Copy the long-form and cover tools from ContentLab into studio/longform/tools/ (until the studio repo becomes the source of truth).

  python studio/longform/sync_longform.py          # copy, print what changed
  python studio/longform/sync_longform.py --check  # only list differences

The tools are unchanged: at run time they are copied into studio/cl/projects/portion_media/tools/ so their relative paths
(../brand, ../../../core) resolve exactly as on the laptop. Comments naming people are not scrubbed here: scrub on the flip.
"""
import filecmp
import os
import shutil
import sys

SRC = r"C:\dev\ContentLab\projects\portion_media\tools"
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
FILES = ["longform_gist.py", "longform_visual.py", "thumbnail.py", "engage_prompts.py"]

os.makedirs(DST, exist_ok=True)
diff = []
for f in FILES:
    a, b = os.path.join(SRC, f), os.path.join(DST, f)
    if os.path.exists(b) and filecmp.cmp(a, b, shallow=False):
        continue
    diff.append(f)
    if "--check" not in sys.argv:
        shutil.copy2(a, b)
print(("would change: " if "--check" in sys.argv else "copied: ") + (", ".join(diff) or "nothing, already the same"))
sys.exit(1 if diff and "--check" in sys.argv else 0)
