"""FAISS-based cosine similarity gallery index for NexGen Facial Engine.

Provides build, add, search, save, load, and remove operations.
Raises ImportError clearly if faiss is not installed rather than silently failing.

IMPORTANT: This index stores embeddings in memory/on disk. The calling code is
responsible for ensuring only consented, enrolled identities are indexed.
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss
    _FAISS_AVAILABLE = True
except ImportError:
    _FAISS_AVAILABLE = False

_FAISS_MISSING_MSG: str = (
    "faiss-cpu (or faiss-gpu) is not installed. Install it with:\n"
    "  pip install faiss-cpu\n"
    "or for GPU:\n"
    "  pip install faiss-gpu"
)


def _require_faiss() -> None:
    if not _FAISS_AVAILABLE:
        raise ImportError(_FAISS_MISSING_MSG)


class FaissGalleryIndex:
    """FAISS inner-product index for cosine-similar face embedding search.

    Stores normalized embeddings. Inner product on normalized vectors equals
    cosine similarity. Identity ID strings are stored in a parallel list.
    """

    def __init__(self, embedding_dim: int = 512) -> None:
        _require_faiss()
        self.embedding_dim = embedding_dim
        self._index: Optional["faiss.Index"] = None
        self._identity_ids: list[str] = []
        self._build_empty()

    def _build_empty(self) -> None:
        """Initialize an empty FAISS inner-product index."""
        _require_faiss()
        self._index = faiss.IndexFlatIP(self.embedding_dim)
        self._identity_ids = []
        logger.debug("Built empty FAISS IndexFlatIP(dim=%d)", self.embedding_dim)

    def _normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """L2-normalize a batch of embeddings."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (embeddings / norms).astype(np.float32)

    def add(self, identity_id: str, embedding: np.ndarray) -> None:
        """Add one embedding to the index.

        Args:
            identity_id: The consented enrolled identity string.
            embedding:   1D numpy array of shape (embedding_dim,).

        Raises:
            ValueError: If embedding shape is wrong.
        """
        _require_faiss()
        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if vec.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dim {self.embedding_dim}, got {vec.shape[1]}"
            )
        vec = self._normalize(vec)
        self._index.add(vec)
        self._identity_ids.append(identity_id)

    def add_batch(self, identity_ids: list[str], embeddings: np.ndarray) -> None:
        """Add a batch of embeddings.

        Args:
            identity_ids: List of identity ID strings.
            embeddings:   2D numpy array of shape (N, embedding_dim).
        """
        _require_faiss()
        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected shape (N, {self.embedding_dim}), got {vecs.shape}"
            )
        if len(identity_ids) != vecs.shape[0]:
            raise ValueError(
                f"identity_ids length {len(identity_ids)} != embeddings rows {vecs.shape[0]}"
            )
        vecs = self._normalize(vecs)
        self._index.add(vecs)
        self._identity_ids.extend(identity_ids)
        logger.info("Added %d embeddings to FAISS index (total=%d)", len(identity_ids), self.size)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> list[dict[str, object]]:
        """Search for the top-k most similar enrolled identities.

        Args:
            query_embedding: 1D numpy array of shape (embedding_dim,).
            top_k:           Number of results to return.
            threshold:       Minimum cosine similarity to include in results.

        Returns:
            List of dicts: [{'identity_id': str, 'score': float, 'rank': int}, ...]
            Sorted by score descending.
        """
        _require_faiss()
        if self.size == 0:
            return []
        vec = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        vec = self._normalize(vec)
        k = min(top_k, self.size)
        scores, indices = self._index.search(vec, k)
        results: list[dict[str, object]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or float(score) < threshold:
                continue
            results.append(
                {
                    "identity_id": self._identity_ids[idx],
                    "score": round(float(score), 6),
                    "rank": rank,
                }
            )
        return results

    def remove_identity(self, identity_id: str) -> bool:
        """Remove all entries for an identity by rebuilding the index.

        Args:
            identity_id: Identity to remove.

        Returns:
            True if at least one entry was removed, False if not found.
        """
        _require_faiss()
        keep_mask = [iid != identity_id for iid in self._identity_ids]
        if all(keep_mask):
            logger.warning("Identity '%s' not found in FAISS index", identity_id)
            return False
        kept_ids = [iid for iid, keep in zip(self._identity_ids, keep_mask) if keep]
        # Reconstruct vectors from index
        kept_count = sum(1 for k in keep_mask if k)
        all_vectors = np.zeros((self.size, self.embedding_dim), dtype=np.float32)
        self._index.reconstruct_n(0, self.size, all_vectors)
        kept_vecs = all_vectors[np.array(keep_mask, dtype=bool)]
        self._build_empty()
        if kept_count > 0:
            self._index.add(kept_vecs)
            self._identity_ids = kept_ids
        removed = sum(1 for k in keep_mask if not k)
        logger.info("Removed %d entries for identity '%s' from FAISS index", removed, identity_id)
        return True

    @property
    def size(self) -> int:
        """Return total number of indexed embeddings."""
        return self._index.ntotal if self._index is not None else 0

    def save(self, index_path: str | Path, ids_path: Optional[str | Path] = None) -> None:
        """Save the FAISS index and identity ID list to disk.

        Args:
            index_path: Path for the FAISS binary index file.
            ids_path:   Path for the identity IDs JSON. Defaults to index_path + '.ids.json'.
        """
        _require_faiss()
        idx_path = Path(index_path)
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(idx_path))
        ids_out = Path(ids_path) if ids_path else idx_path.with_suffix(".ids.json")
        ids_out.write_text(json.dumps(self._identity_ids), encoding="utf-8")
        logger.info("Saved FAISS index (%d entries) to %s", self.size, idx_path)

    @classmethod
    def load(cls, index_path: str | Path, ids_path: Optional[str | Path] = None) -> "FaissGalleryIndex":
        """Load a saved FAISS index from disk.

        Args:
            index_path: Path to the FAISS binary index file.
            ids_path:   Path to the identity IDs JSON. Defaults to index_path + '.ids.json'.

        Returns:
            FaissGalleryIndex.

        Raises:
            ImportError: If faiss is not installed.
            FileNotFoundError: If files are not found.
        """
        _require_faiss()
        idx_path = Path(index_path)
        if not idx_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {idx_path}")
        loaded_index = faiss.read_index(str(idx_path))
        ids_in = Path(ids_path) if ids_path else idx_path.with_suffix(".ids.json")
        if not ids_in.exists():
            raise FileNotFoundError(f"FAISS identity IDs file not found: {ids_in}")
        identity_ids = json.loads(ids_in.read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.embedding_dim = loaded_index.d
        obj._index = loaded_index
        obj._identity_ids = identity_ids
        logger.info("Loaded FAISS index: %d entries, dim=%d", obj.size, obj.embedding_dim)
        return obj

    def rebuild(self, identity_ids: list[str], embeddings: np.ndarray) -> None:
        """Rebuild the index from scratch from a batch of embeddings.

        Args:
            identity_ids: List of identity ID strings.
            embeddings:   2D numpy array of shape (N, embedding_dim).
        """
        self._build_empty()
        if len(identity_ids) > 0:
            self.add_batch(identity_ids, embeddings)
        logger.info("Rebuilt FAISS index with %d entries", self.size)
