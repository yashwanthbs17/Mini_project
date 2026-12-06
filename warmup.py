"""Run once with internet:  python warmup.py
Downloads WordNet (lemmatiser) and the SBERT model, then builds the embedding cache."""
import nltk

for pkg in ("wordnet", "omw-1.4"):
    nltk.download(pkg, quiet=True)

from projectsim import db
from projectsim.engine import SimilarityEngine

db.init_db()
eng = SimilarityEngine()
print("Mode:", eng.mode, "| projects:", len(eng.df))
if eng.mode != "hybrid":
    print("SBERT not loaded:", eng.semantic.error)
