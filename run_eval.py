"""Command-line evaluation:  python run_eval.py [pairs.csv]"""
import sys

from projectsim import db, evaluate as ev
from projectsim.config import PAIRS_CSV, DEFAULTS
from projectsim.engine import SimilarityEngine

db.init_db()
eng = SimilarityEngine()
pairs = ev.load_pairs(sys.argv[1] if len(sys.argv) > 1 else PAIRS_CSV)
sc = ev.score_pairs(eng, pairs)
print(f"Mode: {eng.mode} | pairs: {len(pairs)}\n")
print(ev.ablation(sc, DEFAULTS["alpha"], DEFAULTS["review"], DEFAULTS["similar"]).round(3).to_string(index=False))
if eng.mode == "hybrid":
    sw = ev.alpha_sweep(sc, DEFAULTS["review"], DEFAULTS["similar"])
    a = ev.best_alpha(sw)
    print("\nBest alpha:", a, "| suggested bands (review, similar, macroF1):", ev.tune_bands(sc, a))
