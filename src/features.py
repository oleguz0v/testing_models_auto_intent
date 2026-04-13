from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def build_embeddings(texts: List[str]) -> np.ndarray:
    """Build sentence embeddings with MiniLM (384 dims)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBEDDING_MODEL)
    emb = model.encode(
        texts,
        batch_size=128,
        convert_to_numpy=True,
        normalize_embeddings=False,
        show_progress_bar=False,
    )
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Expected embeddings shape [N, {EMBEDDING_DIM}], got {emb.shape}")
    return emb


def get_or_create_embeddings(texts: List[str], split: str, cache_dir: str = "cache") -> np.ndarray:
    """Load cached embeddings or compute and cache them."""
    cache_path = Path(cache_dir) / f"embeddings_{split}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        emb = np.load(cache_path)
    else:
        emb = build_embeddings(texts)
        np.save(cache_path, emb)

    if emb.ndim != 2 or emb.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"Expected embeddings shape [N, {EMBEDDING_DIM}], got {emb.shape}")
    return emb.astype(np.float32, copy=False)
