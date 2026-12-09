
"""Memeriksa isi Knowledge Base di ChromaDB."""

import chromadb
import os
from pathlib import Path
from dotenv import load_dotenv


# =========================================================
# KONFIGURASI
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

DB_PATH = ROOT_DIR / os.getenv(
    "CHROMA_PATH",
    "data/chroma_db"
)

COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION",
    "kb_publik"
)


# =========================================================
# KONEKSI DATABASE
# =========================================================

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# =========================================================
# INFORMASI DATABASE
# =========================================================

print("=" * 60)
print("PEMERIKSAAN DATABASE CHROMADB")
print("SALON MUSLIMAH SHAFWAH")
print("=" * 60)

print("\nLokasi database :", DB_PATH)
print("Nama collection :", COLLECTION_NAME)
print("Total data      :", collection.count())


# =========================================================
# CEK SELURUH DOKUMEN
# =========================================================

print("\n" + "=" * 60)
print("DAFTAR DOKUMEN KNOWLEDGE BASE")
print("=" * 60)

data = collection.get(
    include=["documents", "metadatas"]
)

for i, chunk_id in enumerate(data["ids"]):

    metadata = data["metadatas"][i]

    print("\nID       :", chunk_id)
    print("Judul    :", metadata.get("judul"))
    print("Kategori :", metadata.get("kategori"))
    print("Status   :", metadata.get("status"))
    print("Aktif    :", metadata.get("aktif"))
    print(
        "Eligible :",
        metadata.get("eligible_for_customer")
    )


# =========================================================
# CEK KHUSUS FACIAL ACNE
# =========================================================

print("\n" + "=" * 60)
print("PEMERIKSAAN DOKUMEN FACIAL ACNE")
print("=" * 60)

target_ids = [
    "KB04-034",
    "KB04-035",
    "KB04-036",
    "KB04-037",
]

check = collection.get(
    ids=target_ids,
    include=["documents", "metadatas"]
)

found_ids = set(check["ids"])

for i, chunk_id in enumerate(check["ids"]):

    metadata = check["metadatas"][i]
    document = check["documents"][i]

    print("\nID       :", chunk_id)
    print("Judul    :", metadata.get("judul"))
    print("Kategori :", metadata.get("kategori"))
    print("Status   :", metadata.get("status"))
    print("Aktif    :", metadata.get("aktif"))
    print(
        "Eligible :",
        metadata.get("eligible_for_customer")
    )
    print("Informasi:", document)


# =========================================================
# RINGKASAN PEMERIKSAAN
# =========================================================

print("\n" + "=" * 60)
print("RINGKASAN PEMERIKSAAN FACIAL ACNE")
print("=" * 60)

for target_id in target_ids:

    if target_id in found_ids:
        print(f"[DITEMUKAN] {target_id}")
    else:
        print(f"[TIDAK DITEMUKAN] {target_id}")

print("\nTotal dokumen Facial Acne ditemukan:", len(found_ids))
print("Total dokumen Facial Acne seharusnya:", len(target_ids))

if len(found_ids) == len(target_ids):
    print("\nSTATUS: Semua dokumen Facial Acne tersimpan di ChromaDB.")
else:
    print("\nSTATUS: Ada dokumen Facial Acne yang belum tersimpan.")

print("\n" + "=" * 60)
print("PEMERIKSAAN SELESAI")
print("=" * 60)
