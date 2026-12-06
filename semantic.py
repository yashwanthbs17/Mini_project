"""Semantic matcher: Sentence-BERT (all-MiniLM-L6-v2) embeddings, cosine similarity."""
import numpy as np

from .config import MODEL_NAME


class SemanticScorer:
    """Lazy-loads the model. If it cannot load, `ok` stays False and `error` says why,
    so the app keeps running in lexical-only mode instead of crashing."""

    def __init__(self, model_name: str = MODEL_NAME, encoder=None):
        self.model_name = model_name
        self._encoder = encoder          # optional callable(list[str]) -> array (used by tests)
        self._model = None
        self._tried = encoder is not None
        self.error = None

    def load(self) -> bool:
        if not self._tried:
            self._tried = True
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as e:       # no internet on first run, package missing, ...
                self.error = f"{type(e).__name__}: {e}"
        return self.ok

    @property
    def ok(self) -> bool:
        return self._encoder is not None or self._model is not None

    def encode(self, texts, batch_size: int = 64):
        if not self.ok:
            raise RuntimeError("Semantic model not available: " + (self.error or "not loaded"))
        if self._encoder is not None:
            arr = np.asarray(self._encoder(list(texts)), dtype=np.float32)
            n = np.linalg.norm(arr, axis=1, keepdims=True)
            return arr / np.where(n == 0, 1.0, n)
        return self._model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
