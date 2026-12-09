
"""Melakukan pencarian Knowledge Base menggunakan ChromaDB."""

import os
import re
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embedding import embed_query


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

MAX_DISTANCE = 0.45
DEFAULT_TOP_K = 3


# =========================================================
# KATEGORI PERTANYAAN
# =========================================================

CATEGORY_KEYWORDS = {
    "lokasi": [
        "lokasi",
        "alamat",
        "dimana",
        "di mana",
        "letak",
        "maps",
        "peta",
        "jam buka",
        "jam operasional",
        "buka jam berapa",
        "tutup jam berapa",
    ],

    "paket": [
        "paket",
        "bundling",
        "paket hemat",
    ],

    "harga": [
        "harga",
        "berapa biaya",
        "tarif",
        "berapa harganya",
    ],

    "layanan": [
        "layanan",
        "perawatan",
        "treatment",
        "facial",
        "hair spa",
        "creambath",
    ],

    "promo": [
        "promo",
        "diskon",
        "potongan harga",
    ],

    "membership": [
        "member",
        "membership",
        "keanggotaan",
    ],

    "kontak": [
        "whatsapp",
        "nomor telepon",
        "nomor salon",
        "kontak",
        "hubungi",
    ],

    "profil": [
        "profil",
        "tentang salon",
        "salon shafwah",
    ],
}


# =========================================================
# KONEKSI CHROMADB
# =========================================================

def get_collection():
    """Menghubungkan aplikasi dengan collection ChromaDB."""

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "description": "KB publik Salon Muslimah Shafwah",
        },
    )

    return collection


# =========================================================
# DETEKSI KATEGORI PERTANYAAN
# =========================================================

def detect_query_category(query: str) -> str | None:
    """Mendeteksi kategori berdasarkan kata kunci pertanyaan."""

    normalized = query.lower()

    for category, keywords in CATEGORY_KEYWORDS.items():

        for keyword in keywords:

            if keyword in normalized:
                return category

    return None


# =========================================================
# DETEKSI PAKET SPESIFIK
# =========================================================

def detect_specific_package(query: str) -> str | None:
    """
    Mendeteksi nomor Paket Shafwah yang disebutkan pengguna.

    Contoh:
    Paket Shafwah 1 -> KB05-001
    Paket Shafwah 2 -> KB05-002
    """

    normalized = query.lower()

    match = re.search(
        r"paket\s+shafwah\s*(\d+)",
        normalized
    )

    if match:

        package_number = int(match.group(1))

        return f"KB05-{package_number:03d}"

    return None


# =========================================================
# FILTER METADATA
# =========================================================

def build_metadata_filter(
    category: str | None = None,
    specific_package_id: str | None = None,
) -> dict:
    """Membuat filter metadata untuk ChromaDB."""

    conditions = [
        {"status": "VERIFIED"},
        {"aktif": True},
        {"eligible_for_customer": True},
    ]

    # Jika paket spesifik terdeteksi,
    # prioritaskan ID paket tersebut.
    if specific_package_id:

        conditions.append({
            "chunk_id": specific_package_id
        })

    elif category:

        conditions.append({
            "kategori": category
        })

    return {
        "$and": conditions
    }


# =========================================================
# RETRIEVAL
# =========================================================

def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:
    """Mencari informasi relevan dari Knowledge Base."""

    if not query.strip():
        return []

    collection = get_collection()

    if collection.count() == 0:
        return []

    # Deteksi kategori dan paket spesifik.
    category = detect_query_category(query)

    specific_package_id = detect_specific_package(query)

    # Membuat embedding pertanyaan.
    query_vector = embed_query(query)

    # Membuat filter metadata.
    metadata_filter = build_metadata_filter(
        category=category,
        specific_package_id=specific_package_id,
    )

    # Jika paket spesifik terdeteksi, cukup ambil satu hasil.
    search_limit = 1 if specific_package_id else top_k

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(search_limit, collection.count()),
        where=metadata_filter,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved_data = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for i, chunk_id in enumerate(ids):

        distance = distances[i]

        metadata = metadatas[i]

        # Pemeriksaan tambahan untuk paket spesifik.
        if specific_package_id:

            if chunk_id != specific_package_id:
                continue

        # Memastikan kategori sesuai.
        if category and not specific_package_id:

            if metadata.get("kategori") != category:
                continue

        # Mengabaikan hasil yang terlalu jauh.
        if distance > MAX_DISTANCE:
            continue

        retrieved_data.append({
            "id": chunk_id,
            "text": documents[i],
            "metadata": metadata,
            "distance": distance,
        })

    return retrieved_data


# =========================================================
# TESTING RETRIEVAL
# =========================================================

def main():

    print("=" * 55)
    print("RAG SALON MUSLIMAH SHAFWAH")
    print("TEST KNOWLEDGE BASE RETRIEVAL")
    print("=" * 55)

    question = input(
        "\nMasukkan pertanyaan: "
    ).strip()

    if not question:
        print("Pertanyaan tidak boleh kosong.")
        return

    category = detect_query_category(question)

    specific_package = detect_specific_package(question)

    print("\n=== ANALISIS PERTANYAAN ===")

    print(
        f"Kategori pertanyaan : {category or 'Tidak terdeteksi'}"
    )

    print(
        f"Paket spesifik      : {specific_package or 'Tidak ada'}"
    )

    print("\nSedang mencari informasi...")

    results = retrieve(question)

    print("\n=== HASIL RETRIEVAL ===")

    if not results:

        print(
            "Tidak ditemukan informasi yang relevan "
            "di Knowledge Base."
        )

        return

    for index, item in enumerate(results, start=1):

        metadata = item["metadata"]

        print(f"\nHasil ke-{index}")

        print(f"ID        : {item['id']}")

        print(
            f"Kategori  : {metadata.get('kategori', '-')}"
        )

        print(
            f"Judul     : {metadata.get('judul', '-')}"
        )

        print(
            f"Informasi : {item['text']}"
        )

        print(
            f"Distance  : {item['distance']:.4f}"
        )

    print("\n" + "=" * 55)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print(
            f"ERROR: {exc}",
            file=sys.stderr
        )

        raise SystemExit(1)
