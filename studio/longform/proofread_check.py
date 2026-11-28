"""Check of the long-form proofread step with an invented sentence (no real content): the model must fix the planted mishearings and
leave dialect alone. Run by longform_proofread.yml."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("JOB_FILE", "unused")
import longform_job as lj  # noqa: E402

text = ("so the man of god opened to habba cook chapter two and said write the vision and make it plain pastor bola gee told us that "
        "who no know road no go ask and the lord is my shepherd I shall not want he maketh me to lie down in green pastures "
        "he leadeth me beside the still waters he restoreth my soul he leadeth me in the paths of righteousness for his name's sake "
        "yea though I walk through the valley of the shadow of death I will fear no evil for thou art with me thy rod and thy staff "
        "they comfort me thou preparest a table before me in the presence of mine enemies thou anointest my head with oil my cup runneth over")
words = [{"text": w, "start": i * 0.4, "end": i * 0.4 + 0.3} for i, w in enumerate(text.split())]
fixed, n = lj.proofread(words, "Habakkuk, Pastor Bolaji")
print("changes:", n)
import difflib
a, b = [w["text"] for w in words], [w["text"] for w in fixed]
for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
    if op != "equal":
        print("  ", " ".join(a[i1:i2]), "=>", " ".join(b[j1:j2]) or "(removed)")
sys.exit(0 if n >= 1 else 1)
