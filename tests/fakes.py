import hashlib
from typing import List

import numpy as np


class FakeEmbeddingGenerator:
    """Deterministic, dependency-free embedding model for tests."""

    DIM = 128

    def _embed(self, text: str) -> List[float]:
        vector = np.zeros(self.DIM, dtype=float)
        for token in text.lower().split():
            digest = hashlib.md5(token.encode()).hexdigest()
            index = int(digest, 16) % self.DIM
            vector[index] += 1.0
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, query: str) -> List[float]:
        return self._embed(query)
