
import chromadb
import os
from pathlib import Path
from dotenv import load_dotenv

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

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

results = collection.get(
    where={"kategori": "paket"},
    include=["documents", "metadatas"]
)

print("=== DATA PAKET SALON SHAFWAH ===")

for i, chunk_id in enumerate(results["ids"]):

    print("\nID:", chunk_id)
    print("Judul:", results["metadatas"][i].get("judul"))
    print("Informasi:")
    print(results["documents"][i])
    print("-" * 50)
