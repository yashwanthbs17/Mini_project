"""Lexical matcher: TF-IDF (unigrams + bigrams) with generic-word down-weighting."""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import GENERIC_WEIGHT
from .preprocess import GENERIC_TERMS


class LexicalScorer:
    def __init__(self, generic_weight: float = GENERIC_WEIGHT, ngram_range=(1, 2)):
        self.generic_weight = generic_weight
        self.ngram_range = ngram_range
        self.vec = None
        self.X = None
        self._n = 0

    def fit(self, docs):
        self._n = len(docs)
        self.vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False,
                                   ngram_range=self.ngram_range, sublinear_tf=True)
        try:
            X = self.vec.fit_transform(docs)
        except ValueError:                      # empty vocabulary
            self.vec, self.X = None, None
            return self
        w = np.ones(len(self.vec.vocabulary_))
        for term, idx in self.vec.vocabulary_.items():
            if all(t in GENERIC_TERMS for t in term.split()):
                w[idx] = self.generic_weight
        self.w = sp.diags(w)
        self.X = normalize(X @ self.w)
        return self

    def transform(self, docs):
        if self.vec is None:
            return sp.csr_matrix((len(docs), 0))
        return normalize(self.vec.transform(docs) @ self.w)

    def score(self, doc: str):
        """Cosine similarity of one query against every fitted document."""
        if self.X is None:
            return np.zeros(self._n)
        q = self.transform([doc])
        return np.asarray((self.X @ q.T).todense()).ravel()

    @staticmethod
    def pairwise(A, B):
        if A.shape[1] == 0:
            return np.zeros(A.shape[0])
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()
