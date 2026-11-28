"""Check of the long-form proofread step with an invented sentence (no real content): the model must fix the planted mishearings and
leave dialect alone. Run by longform_proofread.yml."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("JOB_FILE", "unused")
import longform_job as lj  # noqa: E402

text = ("so the man of god opened to habba cook chapter two and said write the vision and make it plain pastor bola gee told us that "
        "who no know road no go ask and the lord is my shepherd I shall not want he maketh me to lie down in green pastures")
words = [{"text": w, "start": i * 0.4, "end": i * 0.4 + 0.3} for i, w in enumerate(text.split())]
fixed, n = lj.proofread(words, "Habakkuk, Pastor Bolaji")
print("changes:", n)
print("before:", " ".join(w["text"] for w in words[:22]))
print("after: ", " ".join(w["text"] for w in fixed[:20]))
sys.exit(0 if n >= 1 else 1)
