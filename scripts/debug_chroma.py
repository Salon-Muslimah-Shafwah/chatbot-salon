
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embedding import embed_query

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

DB_PATH = ROOT_DIR / os.getenv("CHROMA_PATH", "data/chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "kb_publik")

client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_collection(COLLECTION_NAME)

print("=== 1. INFORMASI COLLECTION ===")
print("Database :", DB_PATH)
print("Collection:", COLLECTION_NAME)
print("Total data:", collection.count())

print("\n=== 2. CEK KB10-005 ===")

target = collection.get(
    ids=["KB10-005"],
    include=["documents", "metadatas"]
)

if not target["ids"]:
    print("KB10-005 TIDAK DITEMUKAN!")
else:
    print("ID       :", target["ids"][0])
    print("Metadata :", target["metadatas"][0])
    print("Dokumen  :", target["documents"][0])

print("\n=== 3. CEK FILTER METADATA ===")

filtered = collection.get(
    where={
        "$and": [
            {"status": {"$eq": "VERIFIED"}},
            {"aktif": {"$eq": True}},
            {"eligible_for_customer": {"$eq": True}}
        ]
    },
    include=["metadatas"]
)

print("Jumlah data lolos filter:", len(filtered["ids"]))
print("KB10-005 lolos filter:", "KB10-005" in filtered["ids"])

print("\n=== 4. TES SEMANTIC SEARCH ===")

query = "Aku mau menghilangkan ketombe, treatment apa yang cocok?"

result = collection.query(
    query_embeddings=[embed_query(query)],
    n_results=10,
    include=["documents", "metadatas", "distances"]
)

for i, chunk_id in enumerate(result["ids"][0]):
    metadata = result["metadatas"][0][i] or {}

    print(f"\nHasil {i + 1}")
    print("ID       :", chunk_id)
    print("Judul    :", metadata.get("judul"))
    print("Distance :", result["distances"][0][i])
    print("Status   :", metadata.get("status"))
    print("Aktif    :", metadata.get("aktif"))
    print("Eligible :", metadata.get("eligible_for_customer"))
