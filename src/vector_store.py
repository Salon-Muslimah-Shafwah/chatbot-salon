
"""Menyimpan dan menyinkronkan embedding Knowledge Base ke ChromaDB lokal."""

import json
import os
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from embedding import embed_texts

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

INPUT_PATH = ROOT_DIR / os.getenv(
    "KB_OUTPUT", "data/processed/kb_chunks.json"
)
DB_PATH = ROOT_DIR / os.getenv("CHROMA_PATH", "data/chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "kb_publik")

BATCH_SIZE = 32


def load_records() -> list[dict]:
    """Membaca dan memvalidasi data hasil preprocessing."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"File {INPUT_PATH} belum ada. "
            "Jalankan dulu: python src/preprocess.py"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list) or not records:
        raise ValueError("Data Knowledge Base kosong atau format tidak valid.")

    ids = [item.get("id") for item in records]

    if any(not item_id for item_id in ids):
        raise ValueError("Ditemukan chunk tanpa ID.")

    if len(ids) != len(set(ids)):
        raise ValueError("Ditemukan ID chunk yang duplikat.")

    for item in records:
        if not item.get("text"):
            raise ValueError(f"Chunk {item.get('id')} tidak memiliki teks.")

        if not isinstance(item.get("metadata"), dict):
            raise ValueError(f"Metadata chunk {item.get('id')} tidak valid.")

        status = str(item["metadata"].get("status", "")).upper()
        if status != "VERIFIED":
            raise ValueError(
                f"Chunk {item['id']} bukan VERIFIED. "
                "Hanya data VERIFIED yang boleh disimpan."
            )

    return records


def sync_collection(collection, records: list[dict]) -> None:
    """Menghapus ID lama yang tidak ada di KB terbaru."""
    current_ids = {item["id"] for item in records}

    existing_ids = collection.get(
        include=[]
    )["ids"]

    stale_ids = [
        item_id
        for item_id in existing_ids
        if item_id not in current_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)
        print(f"Chunk lama dihapus: {len(stale_ids)}")

    else:
        print("Tidak ada chunk lama yang perlu dihapus.")


def save_records(collection, records: list[dict]) -> None:
    """Membuat embedding dan menyimpan data secara bertahap."""
    print(f"Total chunk yang akan disimpan: {len(records)}")
    print("Membuat embedding dan menyimpan ke ChromaDB...")

    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start:start + BATCH_SIZE]

        ids = [item["id"] for item in batch]
        documents = [item["text"] for item in batch]
        existing = collection.get(ids=ids, include=["metadatas"])
        previous_metadata = dict(zip(existing["ids"], existing["metadatas"]))
        metadatas = []
        for item in batch:
            metadata = item["metadata"]
            old_keys = (previous_metadata.get(item["id"]) or {}).keys()
            # Chroma merges metadata on upsert. Clear fields absent in the new KB.
            removed = dict.fromkeys(old_keys - metadata.keys())
            metadatas.append({**metadata, **removed})

        embeddings = embed_texts(documents)

        if len(embeddings) != len(batch):
            raise ValueError("Jumlah embedding tidak sesuai jumlah dokumen.")

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        progress = min(start + len(batch), len(records))
        print(f"Tersimpan: {progress}/{len(records)}")


def main() -> None:
    records = load_records()

    client = chromadb.PersistentClient(path=str(DB_PATH))

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "description": "KB publik Salon Muslimah Shafwah",
        },
    )

    # Simpan data baru sebelum menghapus dokumen lama.
    save_records(collection, records)
    sync_collection(collection, records)

    print("\n=== HASIL PENYIMPANAN CHROMADB ===")
    print(f"Collection : {COLLECTION_NAME}")
    print(f"Lokasi DB  : {DB_PATH}")
    print(f"Total KB   : {len(records)}")
    print(f"Total DB   : {collection.count()}")

    if collection.count() != len(records):
        raise RuntimeError(
            "Jumlah data ChromaDB tidak sesuai dengan jumlah KB."
        )

    print("Sinkronisasi dan penyimpanan berhasil.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
