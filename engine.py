"""SimilarityEngine: preprocessing -> TF-IDF + SBERT -> fusion -> ranked matches + verdict."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import db
from .config import DB_PATH, DEFAULTS, DECISION
from .fusion import fuse, verdict_for
from .lexical import LexicalScorer
from .preprocess import GENERIC_TERMS, lexical_doc, semantic_text, tokenize
from .semantic import SemanticScorer


@dataclass
class Match:
    rank: int
    id: int
    title: str
    year: str
    s_sem: float | None
    s_lex: float
    s_hybrid: float
    verdict: str
    shared: list = field(default_factory=list)          # informative shared words
    shared_generic: list = field(default_factory=list)  # generic shared words (down-weighted)


@dataclass
class CheckResult:
    title: str
    abstract: str
    alpha: float
    review: float
    similar: float
    mode: str                       # "hybrid" | "lexical-only"
    matches: list
    best_score: float
    verdict: str
    submission_id: int | None = None

    @property
    def suggested_decision(self) -> str:
        return DECISION[self.verdict]


class SimilarityEngine:
    def __init__(self, db_path=DB_PATH, semantic: SemanticScorer | None = None):
        self.db_path = db_path
        self.semantic = semantic or SemanticScorer()
        self._lock = threading.RLock()
        self.df = pd.DataFrame()
        self.tokens, self.lex_docs, self.sem_texts = [], [], []
        self.lex = LexicalScorer()
        self.emb = None
        self.refresh()

    # ------------------------------------------------------------------ index
    @property
    def mode(self) -> str:
        return "hybrid" if (self.semantic.ok and self.emb is not None) else "lexical-only"

    def refresh(self):
        """(Re)build the lexical index and the cached embedding matrix from SQLite."""
        with self._lock:
            raw = db.load_projects(self.db_path)
            self.df = raw[["id", "title", "abstract", "academic_year", "source"]].reset_index(drop=True)
            self.tokens = [tokenize(f"{t} {a}") for t, a in zip(self.df.title, self.df.abstract)]
            self.lex_docs = [" ".join(t) for t in self.tokens]
            self.sem_texts = [semantic_text(t, a) for t, a in zip(self.df.title, self.df.abstract)]
            self.lex = LexicalScorer().fit(self.lex_docs)
            self.emb = None
            if self.semantic.load() and len(self.df):
                self.emb = self._ensure_embeddings(raw)

    def _ensure_embeddings(self, raw: pd.DataFrame):
        model = self.semantic.model_name
        hashes = [db.text_hash(t, model) for t in self.sem_texts]
        vecs, missing = [None] * len(raw), []
        for i in range(len(raw)):
            blob = raw.emb.iloc[i]
            if (isinstance(blob, (bytes, bytearray)) and raw.emb_model.iloc[i] == model
                    and raw.emb_hash.iloc[i] == hashes[i]):
                vecs[i] = np.frombuffer(blob, dtype=np.float32)
            else:
                missing.append(i)
        if missing:
            new = self.semantic.encode([self.sem_texts[i] for i in missing])
            updates = []
            for j, i in enumerate(missing):
                vecs[i] = new[j]
                updates.append((int(raw.id.iloc[i]), new[j].astype(np.float32).tobytes(), model, hashes[i]))
            db.save_embeddings(self.db_path, updates)
        return np.vstack(vecs).astype(np.float32)

    # ------------------------------------------------------------------ scoring
    def score(self, title: str, abstract: str = ""):
        """Return (s_sem or None, s_lex) arrays over the whole corpus."""
        s_lex = self.lex.score(lexical_doc(f"{title} {abstract}"))
        s_sem = None
        if self.mode == "hybrid":
            q = self.semantic.encode([semantic_text(title, abstract)])[0]
            s_sem = np.clip(self.emb @ q, 0.0, 1.0)
        return s_sem, s_lex

    @staticmethod
    def _shared(q_tokens, d_tokens):
        d = set(d_tokens)
        seen, inf, gen = set(), [], []
        for t in q_tokens:
            if t in d and t not in seen:
                seen.add(t)
                (gen if t in GENERIC_TERMS else inf).append(t)
        return inf, gen

    def check(self, title: str, abstract: str = "", alpha=None, review=None, similar=None,
              top_k=None, log: bool = True) -> CheckResult:
        title = (title or "").strip()
        if not title:
            raise ValueError("Title is empty.")
        cfg = {**DEFAULTS, **db.get_settings(self.db_path)}
        alpha = cfg["alpha"] if alpha is None else float(alpha)
        review = cfg["review"] if review is None else float(review)
        similar = cfg["similar"] if similar is None else float(similar)
        top_k = int(cfg["top_k"] if top_k is None else top_k)
        with self._lock:
            mode, matches, best, verdict = self.mode, [], 0.0, "Not Similar"
            if len(self.df):
                s_sem, s_lex = self.score(title, abstract)
                S = fuse(s_sem, s_lex, alpha)
                q_tokens = tokenize(f"{title} {abstract}")
                for rank, i in enumerate(np.argsort(-S, kind="stable")[:top_k], start=1):
                    inf, gen = self._shared(q_tokens, self.tokens[i])
                    matches.append(Match(
                        rank=rank, id=int(self.df.id.iloc[i]), title=self.df.title.iloc[i],
                        year=self.df.academic_year.iloc[i], s_sem=None if s_sem is None else float(s_sem[i]),
                        s_lex=float(s_lex[i]), s_hybrid=float(S[i]),
                        verdict=verdict_for(S[i], review, similar), shared=inf, shared_generic=gen))
                best = matches[0].s_hybrid
                verdict = matches[0].verdict
        res = CheckResult(title, (abstract or "").strip(), alpha, review, similar, mode, matches, best, verdict)
        if log:
            res.submission_id = db.log_submission(res, self.db_path)
        return res

    # ------------------------------------------------------------------ evaluation helper
    def pair_scores(self, a_texts, b_texts) -> pd.DataFrame:
        """Score title pairs directly. TF-IDF is fitted on corpus + pair texts (unsupervised)."""
        a_docs = [lexical_doc(t) for t in a_texts]
        b_docs = [lexical_doc(t) for t in b_texts]
        lex = LexicalScorer().fit(list(self.lex_docs) + a_docs + b_docs)
        s_lex = LexicalScorer.pairwise(lex.transform(a_docs), lex.transform(b_docs))
        out = pd.DataFrame({"s_lex": s_lex})
        if self.semantic.ok:
            ea = self.semantic.encode([semantic_text(t) for t in a_texts])
            eb = self.semantic.encode([semantic_text(t) for t in b_texts])
            out["s_sem"] = np.clip((ea * eb).sum(axis=1), 0.0, 1.0)
        else:
            out["s_sem"] = np.nan
        return out
