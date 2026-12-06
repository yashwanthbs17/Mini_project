"""Validation against faculty-labelled pairs: ablation, alpha sweep, band tuning."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .config import DEFAULTS, LABELS
from .fusion import fuse, verdict_array

_ALIASES = {
    "similar": "Similar", "reject": "Similar", "duplicate": "Similar",
    "needs review": "Needs Review", "review": "Needs Review", "modify": "Needs Review",
    "not similar": "Not Similar", "accept": "Not Similar", "unique": "Not Similar", "new": "Not Similar",
}


def load_pairs(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = {"title_a", "title_b", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Pairs file needs columns title_a, title_b, label (missing: {sorted(missing)})")
    df = df.dropna(subset=["title_a", "title_b", "label"]).copy()
    mapped = df["label"].astype(str).str.strip().str.lower().map(_ALIASES)
    bad = df.loc[mapped.isna(), "label"].unique().tolist()
    if bad:
        raise ValueError(f"Unknown labels {bad}. Use Similar / Needs Review / Not Similar (or Reject / Modify / Accept).")
    df["label"] = mapped
    return df.reset_index(drop=True)


def score_pairs(engine, pairs: pd.DataFrame) -> pd.DataFrame:
    sc = engine.pair_scores(pairs.title_a.tolist(), pairs.title_b.tolist())
    return pd.concat([pairs.reset_index(drop=True), sc], axis=1)


def metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    yt, yp = np.asarray(y_true) != "Not Similar", np.asarray(y_pred) != "Not Similar"   # "flagged" = Similar or Needs Review
    fp_, fr_, ff_, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred), "Macro P": p, "Macro R": r, "Macro F1": f,
            "Flag P": fp_, "Flag R": fr_, "Flag F1": ff_}


def predict(scored: pd.DataFrame, alpha, review, similar):
    S = fuse(scored.s_sem.values if scored.s_sem.notna().all() else None, scored.s_lex.values, alpha)
    return verdict_array(S, review, similar)


def ablation(scored, alpha, review, similar) -> pd.DataFrame:
    rows = [("TF-IDF only (α=0)", 0.0)]
    if scored.s_sem.notna().all():
        rows += [("SBERT only (α=1)", 1.0), (f"Hybrid (α={alpha:.2f})", alpha)]
    out = []
    for name, a in rows:
        out.append({"Method": name, **metrics(scored.label, predict(scored, a, review, similar))})
    return pd.DataFrame(out)


def alpha_sweep(scored, review, similar, step=0.05) -> pd.DataFrame:
    rows = []
    for a in np.round(np.arange(0, 1 + 1e-9, step), 4):
        m = metrics(scored.label, predict(scored, a, review, similar))
        rows.append({"alpha": a, "Macro F1": m["Macro F1"], "Accuracy": m["Accuracy"]})
    return pd.DataFrame(rows)


def best_alpha(sweep: pd.DataFrame, prefer=DEFAULTS["alpha"]) -> float:
    top = sweep[sweep["Macro F1"] >= sweep["Macro F1"].max() - 1e-9]
    return float(top.iloc[(top.alpha - prefer).abs().argsort().iloc[0]].alpha)


def tune_bands(scored, alpha, step=0.05):
    """Grid-search (review, similar) maximising macro F1; ties -> closest to the synopsis bands."""
    best = None
    for rv in np.round(np.arange(0.30, 0.90 + 1e-9, step), 4):
        for sm in np.round(np.arange(rv + step, 0.99 + 1e-9, step), 4):
            f = metrics(scored.label, predict(scored, alpha, rv, sm))["Macro F1"]
            dist = abs(rv - DEFAULTS["review"]) + abs(sm - DEFAULTS["similar"])
            if best is None or f > best[2] + 1e-9 or (abs(f - best[2]) <= 1e-9 and dist < best[3]):
                best = (float(rv), float(sm), float(f), dist)
    return best[:3]


def confusion(y_true, y_pred) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return pd.DataFrame(cm, index=[f"True: {l}" for l in LABELS], columns=[f"Pred: {l}" for l in LABELS])
