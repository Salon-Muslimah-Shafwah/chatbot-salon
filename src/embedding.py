
"""Membuat embedding teks menggunakan Sentence Transformers secara lokal."""

from __future__ import annotations

import os
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Muat model embedding sekali selama aplikasi berjalan."""
    from sentence_transformers import SentenceTransformer

    print(f"Memuat model embedding: {MODEL_NAME}")
    local_only = os.getenv("EMBEDDING_LOCAL_FILES_ONLY", "false").lower() == "true"
    return SentenceTransformer(MODEL_NAME, local_files_only=local_only)


def get_model() -> SentenceTransformer:
    # lru_cache sendiri masih mengizinkan dua pemuatan pertama berjalan bersamaan.
    with MODEL_LOCK:
        return _load_model()


def embed_texts(
    texts: list[str],
    *,
    show_progress_bar: bool = True,
) -> list[list[float]]:
    """Mengubah sekumpulan teks menjadi vector numerik."""
    if not texts:
        return []

    cleaned_texts = [
        str(text).strip()
        for text in texts
        if text is not None and str(text).strip()
    ]

    if not cleaned_texts:
        return []

    vectors = get_model().encode(
        cleaned_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
    )

    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """Mengubah satu pertanyaan pengguna menjadi vector."""
    if not query or not query.strip():
        raise ValueError("Pertanyaan tidak boleh kosong.")

    vectors = embed_texts([query], show_progress_bar=False)

    if not vectors:
        raise ValueError("Gagal membuat embedding pertanyaan.")

    return vectors[0]
