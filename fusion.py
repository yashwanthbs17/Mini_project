"""Score fusion and verdict bands (synopsis slide 14)."""
import numpy as np


def fuse(s_sem, s_lex, alpha: float):
    """S = alpha * S_sem + (1 - alpha) * S_lex.  Without a semantic score, S = S_lex."""
    s_lex = np.asarray(s_lex, dtype=float)
    if s_sem is None:
        return s_lex
    return alpha * np.asarray(s_sem, dtype=float) + (1.0 - alpha) * s_lex


def verdict_for(score: float, review: float, similar: float) -> str:
    s = round(float(score), 6)
    if s >= similar:
        return "Similar"
    if s >= review:
        return "Needs Review"
    return "Not Similar"


def verdict_array(scores, review: float, similar: float):
    s = np.round(np.asarray(scores, dtype=float), 6)
    return np.where(s >= similar, "Similar", np.where(s >= review, "Needs Review", "Not Similar"))
