from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingService:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model: Optional[SentenceTransformer] = None,
    ):
        self.model_name = model_name
        self.model = model or SentenceTransformer(model_name)

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 0.0 else arr
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0.0)

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return self._normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        text = query.strip()
        if not text:
            return np.zeros((384,), dtype=np.float32)
        vector = self.model.encode(
            [text],
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return self._normalize(vector)