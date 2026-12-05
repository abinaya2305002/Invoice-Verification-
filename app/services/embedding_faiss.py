"""Embedding generator and persistent FAISS vector similarity index."""

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.core.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def generate_text_embedding(text: str, dim: int | None = None) -> np.ndarray:
    """Generate an L2-normalized dense embedding vector for invoice semantic search.

    Uses signed feature-hashing over word unigrams, bigrams, and character 3-grams
    projected into a fixed `dim`-dimensional float32 space. This runs fully offline
    with zero external model downloads while preserving strong lexical & structural
    cosine similarity for duplicate/near-duplicate invoice detection.
    """
    target_dim = dim or settings.embedding_dim
    vec = np.zeros(target_dim, dtype=np.float32)

    normalized = text.lower().strip()
    if not normalized:
        return vec

    tokens = _TOKEN_RE.findall(normalized)
    features: list[tuple[str, float]] = []

    # Word unigrams (higher weight) and bigrams
    for idx, tok in enumerate(tokens):
        features.append((f"w:{tok}", 2.0))
        if idx + 1 < len(tokens):
            features.append((f"b:{tok}_{tokens[idx + 1]}", 1.5))

    # Character 3-grams for OCR typo resilience
    compact = re.sub(r"\s+", " ", normalized)
    if len(compact) >= 3:
        for i in range(len(compact) - 2):
            features.append((f"c:{compact[i : i + 3]}", 0.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % target_dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class FaissInvoiceIndex:
    """Thread-safe persistent FAISS IndexFlatIP store for invoice embeddings."""

    def __init__(self, index_dir: str | None = None, dim: int | None = None) -> None:
        self._lock = threading.Lock()
        self.dim = dim or settings.embedding_dim
        self.index_dir = Path(index_dir or settings.faiss_dir)
        self.index_path = self.index_dir / "invoices.index"
        self.meta_path = self.index_dir / "metadata.json"
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self.metadata: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.index_path.exists() and self.meta_path.exists():
            loaded_index = faiss.read_index(str(self.index_path))
            if loaded_index.d == self.dim:
                self.index = loaded_index
                self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
                return
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []

    def _save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    def reset_path(self, index_dir: str) -> None:
        """Re-point store to a new directory (primarily for isolated test runs)."""
        with self._lock:
            self.index_dir = Path(index_dir)
            self.index_path = self.index_dir / "invoices.index"
            self.meta_path = self.index_dir / "metadata.json"
            self._load()

    def add_or_update(self, invoice_id: str, text: str, meta: dict[str, Any]) -> int:
        """Compute embedding for canonical invoice text, index in FAISS, and return vector ID."""
        vector = generate_text_embedding(text, dim=self.dim).reshape(1, self.dim)
        with self._lock:
            # If invoice_id was already indexed, rebuild cleanly without stale vector
            existing_indices = [
                i for i, item in enumerate(self.metadata) if item.get("invoice_id") == invoice_id
            ]
            if existing_indices:
                self._remove_unlocked(invoice_id)

            vector_id = self.index.ntotal
            self.index.add(vector)
            entry = {
                "vector_id": vector_id,
                "invoice_id": invoice_id,
                "canonical_text": text,
                **meta,
            }
            self.metadata.append(entry)
            self._save()
            return vector_id

    def _remove_unlocked(self, invoice_id: str) -> None:
        """Rebuild FAISS index excluding `invoice_id` (caller holds self._lock)."""
        kept_entries = [m for m in self.metadata if m.get("invoice_id") != invoice_id]
        new_index = faiss.IndexFlatIP(self.dim)
        new_metadata: list[dict[str, Any]] = []
        for idx, entry in enumerate(kept_entries):
            vec = generate_text_embedding(entry.get("canonical_text", ""), dim=self.dim).reshape(
                1, self.dim
            )
            new_index.add(vec)
            updated = dict(entry)
            updated["vector_id"] = idx
            new_metadata.append(updated)
        self.index = new_index
        self.metadata = new_metadata

    def remove(self, invoice_id: str) -> None:
        """Remove an invoice vector from the FAISS index."""
        with self._lock:
            self._remove_unlocked(invoice_id)
            self._save()

    def search_similar(
        self,
        query_text: str,
        top_k: int = 5,
        exclude_invoice_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k most similar invoices ranked by cosine similarity."""
        with self._lock:
            if self.index.ntotal == 0:
                return []
            k = min(self.index.ntotal, top_k + (1 if exclude_invoice_id else 0))
            q_vec = generate_text_embedding(query_text, dim=self.dim).reshape(1, self.dim)
            scores, indices = self.index.search(q_vec, k)

            results: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.metadata):
                    continue
                entry = self.metadata[idx]
                if exclude_invoice_id and entry.get("invoice_id") == exclude_invoice_id:
                    continue
                results.append(
                    {
                        "invoice_id": entry["invoice_id"],
                        "similarity_score": round(float(max(0.0, min(1.0, score))), 4),
                        "vendor_name": entry.get("vendor_name"),
                        "invoice_number": entry.get("invoice_number"),
                        "total_amount": entry.get("total_amount"),
                        "invoice_date": entry.get("invoice_date"),
                    }
                )
                if len(results) >= top_k:
                    break
            return results

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return self.index.ntotal


faiss_store = FaissInvoiceIndex()
