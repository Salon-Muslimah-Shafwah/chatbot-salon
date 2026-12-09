
"""Hybrid Retrieval Knowledge Base Salon Muslimah Shafwah."""

import os
import re
import sys
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from embedding import embed_query


# =========================================================
# KONFIGURASI
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

DB_PATH = ROOT_DIR / os.getenv("CHROMA_PATH", "data/chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "kb_publik")

MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.50"))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "3"))

SEMANTIC_CANDIDATE_K = 15

SUMMARY_IDS = {
    "rambut": ["KB02-C1"],
    "badan": ["KB03-C2"],
    "facial": ["KB04-C3", "KB04-C4"],
    "semua_layanan": [
        "KB02-C1",
        "KB03-C2",
        "KB04-C3",
        "KB04-C4",
    ],
}

FACIAL_ACNE_IDS = [
    "KB04-034",
    "KB04-035",
    "KB04-036",
    "KB04-037",
]

FACIAL_BRIGHTENING_IDS = [
    "KB04-038",
    "KB04-039",
    "KB04-040",
    "KB04-041",
    "KB04-042",
    "KB04-043",
    "KB04-044",
    "KB04-045",
    "KB04-046",
    "KB04-047",
]

CONTACT_ID = "KB01-002"
PROFILE_ID = "KB01-001"
RESERVATION_IDS = ["KB07-001", "KB07-002"]
OWNER_ID = "KB09-001"

SERVICE_CATEGORIES = {"rambut", "badan", "facial"}

# Panduan konsultasi berdasarkan keluhan pelanggan.
COMPLAINT_GUIDANCE_IDS = {
    "rambut_kering": ["KB10-001"],
    "rambut_mengembang": ["KB10-003"],
}

COMPLAINT_TERMS = {
    "rontok",
    "kerontokan",
    "ketombe",
    "kering",
    "lepek",
    "bercabang",
    "patah",
    "kusam",
    "gatal",
    "tipis",
    "mengembang",
    "ngembang",
    "rusak",
    "berminyak",
    "jerawat",
    "berjerawat",
    "bruntusan",
    "komedo",
    "komedoan",
    "flek",
    "sensitif",
    "iritasi",
    "kemerahan",
    "pori",
    "bekas",
    "bersisik",
    "kebotakan",
    "rapuh",
    "perih",
}

STOP_WORDS = {
    "berapa", "harga", "biaya", "tarif", "layanan", "salon",
    "shafwah", "apa", "saja", "yang", "tersedia", "apakah",
    "ada", "untuk", "di", "dan", "perawatan", "rambut",
    "badan", "wajah", "muka", "facial", "dong", "ya",
    "kah", "aku", "saya", "mau", "ingin", "bisa",
    "tolong", "min", "kak", "nih", "itu", "ini",
    "gimana", "bagaimana", "harus", "cocok", "nggak",
    "enggak", "tidak", "dengan", "kalau", "karena",
    "sering", "dari", "saat", "kulit", "muncul",
    "banyak", "kelihatan", "lebih", "sedang", "terasa",
    "punya", "jadi", "kayak", "seperti", "banget",
}


# =========================================================
# KONEKSI CHROMADB
# =========================================================

def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "description": "KB publik Salon Muslimah Shafwah",
        },
    )


def get_valid_records():
    """Mengambil seluruh chunk yang boleh digunakan chatbot."""
    collection = get_collection()

    if collection.count() == 0:
        return []

    data = collection.get(
        include=["documents", "metadatas"]
    )

    records = []

    for i, chunk_id in enumerate(data["ids"]):
        metadata = data["metadatas"][i] or {}
        document = data["documents"][i] or ""

        if (
            metadata.get("status") != "VERIFIED"
            or metadata.get("aktif") is not True
            or metadata.get("eligible_for_customer") is not True
        ):
            continue

        records.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata,
            "distance": None,
            "score": 0.0,
            "source": [],
        })

    return records


def records_by_ids(ids):
    records = get_valid_records()
    record_map = {item["id"]: item for item in records}

    return [
        record_map[chunk_id]
        for chunk_id in ids
        if chunk_id in record_map
    ]


# =========================================================
# NORMALISASI
# =========================================================

def normalize(text):
    text = str(text).lower()
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z0-9+ ]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return [
        word
        for word in normalize(text).split()
        if len(word) > 2 and word not in STOP_WORDS
    ]


def contains_any(text, terms):
    return any(term in text for term in terms)


def get_searchable_text(record):
    """Menggabungkan judul, dokumen, dan metadata kata kunci."""
    metadata = record["metadata"]

    parts = [
        metadata.get("judul", ""),
        record["text"],
        metadata.get("kata_kunci", ""),
        metadata.get("keywords", ""),
    ]

    return normalize(" ".join(
        str(part) for part in parts if part
    ))


# =========================================================
# DETEKSI PERTANYAAN
# =========================================================

def detect_specific_package(query):
    q = normalize(query)
    match = re.search(r"paket\s+shafwah\s*(\d+)", q)

    if not match:
        return None

    number = int(match.group(1))

    if 1 <= number <= 6:
        return f"KB05-{number:03d}"

    return None


def is_package_comparison(query, mode):
    q = normalize(query)

    if mode == "cheapest":
        terms = [
            "paling murah",
            "termurah",
            "harga terendah",
            "paket termurah",
        ]
    else:
        terms = [
            "paling mahal",
            "termahal",
            "harga tertinggi",
            "paket termahal",
        ]

    return contains_any(q, terms)


def is_package_list_query(query):
    q = normalize(query)

    return "paket" in q and contains_any(q, [
        "apa saja",
        "paket apa",
        "punya paket",
        "daftar paket",
        "semua paket",
        "pilihan paket",
    ])


def detect_service_group(query):
    """
    Mendeteksi kategori layanan berdasarkan konteks pertanyaan.

    Jika pelanggan membahas wajah, kategori facial diprioritaskan.
    Jika pelanggan membahas rambut, kategori rambut dipilih.
    """

    q = normalize(query)

    facial_terms = [
        "facial",
        "wajah",
        "muka",
        "jerawat",
        "berjerawat",
        "acne",
        "komedo",
        "komedoan",
        "bruntusan",
        "pipi",
        "dahi",
        "dagu",
        "hidung",
        "flek wajah",
        "pori wajah",
    ]

    hair_terms = [
        "rambut",
        "creambath",
        "cream bath",
        "hair spa",
        "hair mask",
        "smoothing",
        "cat rambut",
        "bleaching rambut",
        "ketombe",
        "rontok",
        "kerontokan",
    ]

    body_terms = [
        "badan",
        "body",
        "lulur",
        "massage",
        "manicure",
        "pedicure",
        "ratus",
        "sauna",
        "steam",
    ]

    # Wajah menjadi prioritas jika disebut secara eksplisit.
    if contains_any(q, facial_terms):
        return "facial"

    if contains_any(q, hair_terms):
        return "rambut"

    if contains_any(q, body_terms):
        return "badan"

    return None


def is_facial_acne_query(query):
    q = normalize(query)

    return contains_any(q, [
        "jerawat",
        "berjerawat",
        "acne",
        "bruntusan",
        "komedo",
        "komedoan",
        "blackhead",
        "whitehead",
    ])


def is_facial_brightening_query(query):
    q = normalize(query)

    return contains_any(q, [
        "mencerahkan",
        "cerahkan",
        "cerah",
        "brightening",
        "whitening",
        "kusam",
        "glow",
        "anti aging",
        "antiaging",
        "penuaan",
        "kerutan",
        "flek",
        "warna kulit tidak merata",
        "kulit tidak merata",
    ])


def is_general_service_list_query(query):
    q = normalize(query)

    return contains_any(q, [
        "layanan apa saja",
        "layanan yang tersedia",
        "daftar layanan",
        "semua layanan",
        "jenis layanan",
        "treatment apa saja",
        "punya treatment apa",
        "ada treatment apa",
    ])


def is_general_hair_list_query(query):
    q = normalize(query)

    return (
        "rambut" in q
        and contains_any(q, [
            "perbedaan",
            "apa saja",
            "layanan",
            "perawatan",
            "jenis",
            "daftar",
        ])
        and not contains_any(q, ["harga"])
    )


def is_general_facial_query(query):
    q = normalize(query)

    if not contains_any(q, ["facial", "wajah", "muka"]):
        return False

    specific_terms = [
        "acne", "jerawat", "oxy", "whitening",
        "detox", "glow", "microdermabrasi",
        "microdermabrasion", "ipl", "rejuve",
        "cc glow", "lifting", "dermapen",
        "soft peel", "totok", "masker",
        "cerah", "mencerahkan", "kusam",
        "brightening", "anti aging", "kerutan",
        "komedo", "bruntusan",
    ]

    return not contains_any(q, specific_terms)


def is_contact_query(query):
    q = normalize(query)

    return contains_any(q, [
        "whatsapp",
        "wa salon",
        "nomor telepon",
        "nomor hp",
        "nomor salon",
        "kontak",
        "hubungi",
        "telepon salon",
    ])


def is_location_query(query):
    q = normalize(query)

    return contains_any(q, [
        "alamat",
        "lokasi",
        "dimana",
        "di mana",
        "maps",
        "peta",
        "jam buka",
        "jam operasional",
        "buka jam",
        "tutup jam",
        "jam berapa buka",
        "jam berapa tutup",
    ])


def is_reservation_query(query):
    q = normalize(query)

    return contains_any(q, [
        "reservasi",
        "booking",
        "book",
        "janji temu",
        "pesan tempat",
        "pesan jadwal",
        "jadwal treatment",
        "jadwal perawatan",
        "batal booking",
        "reschedule",
        "ubah jadwal",
        "slot tersedia",
        "ketersediaan slot",
    ])


def is_walk_in_query(query):
    q = normalize(query)

    return contains_any(q, [
        "walk in",
        "walkin",
        "datang langsung",
        "langsung datang",
        "tanpa booking",
        "tanpa reservasi",
        "pelanggan baru",
        "bisa langsung datang",
    ])


def is_customer_complaint_query(query):
    q = normalize(query)
    return contains_any(q, COMPLAINT_TERMS)


def is_general_category_query(query):
    q = normalize(query)
    group = detect_service_group(q)

    if not group:
        return False

    return contains_any(q, [
        "apa saja",
        "daftar",
        "layanan",
        "perawatan",
        "jenis",
        "tersedia",
        "punya apa",
        "ada apa",
    ])


# =========================================================
# DETEKSI PANDUAN KONSULTASI KELUHAN RAMBUT
# =========================================================

def detect_hair_complaint_guidance(query):
    """
    Mendeteksi panduan konsultasi rambut.

    Panduan rambut hanya boleh dipilih jika pertanyaan
    benar-benar menyebut konteks rambut.
    """

    q = normalize(query)

    # Jangan menganggap kata "kusam" atau "kering" saja
    # sebagai keluhan rambut.
    hair_context = contains_any(q, [
        "rambut",
        "hair",
        "helai rambut",
        "batang rambut",
    ])

    if not hair_context:
        return []

    guidance_ids = []

    dry_terms = [
        "kering",
        "kasar",
        "kusam",
        "kurang lembap",
        "mudah kusut",
        "seperti jerami",
    ]

    frizzy_terms = [
        "mengembang",
        "ngembang",
        "susah diatur",
        "sulit diatur",
        "kusut",
    ]

    if contains_any(q, dry_terms):
        guidance_ids.extend(
            COMPLAINT_GUIDANCE_IDS["rambut_kering"]
        )

    if contains_any(q, frizzy_terms):
        guidance_ids.extend(
            COMPLAINT_GUIDANCE_IDS["rambut_mengembang"]
        )

    return list(dict.fromkeys(guidance_ids))


def retrieve_hair_complaint(query):
    """
    Mengutamakan panduan konsultasi rambut.

    Layanan katalog hanya disertakan jika nama layanan
    tersebut benar-benar disebutkan dalam isi panduan.
    """

    guidance_ids = detect_hair_complaint_guidance(query)

    if not guidance_ids:
        return []

    guidance_records = records_by_ids(guidance_ids)

    if not guidance_records:
        return []

    guidance_text = normalize(" ".join(
        item["text"] + " " + str(
            item["metadata"].get("judul", "")
        )
        for item in guidance_records
    ))

    service_records = [
        item for item in get_valid_records()
        if item["metadata"].get("kategori") == "rambut"
        and normalize(
            item["metadata"].get("judul", "")
        ) in guidance_text
    ]

    combined = {}

    for item in guidance_records:
        combined[item["id"]] = item

    for item in service_records:
        combined[item["id"]] = item

    return list(combined.values())


# =========================================================
# PENCARIAN PAKET
# =========================================================

def retrieve_package_by_id(package_id):
    return records_by_ids([package_id])


def retrieve_all_packages():
    return [
        item for item in get_valid_records()
        if item["metadata"].get("kategori") == "paket"
    ]


def retrieve_package_extreme(mode):
    packages = retrieve_all_packages()

    packages = [
        item for item in packages
        if isinstance(
            item["metadata"].get("harga_min"),
            (int, float)
        )
    ]

    if not packages:
        return []

    target = (
        min(item["metadata"]["harga_min"] for item in packages)
        if mode == "cheapest"
        else max(item["metadata"]["harga_min"] for item in packages)
    )

    return [
        item for item in packages
        if item["metadata"]["harga_min"] == target
    ]


# =========================================================
# PENCARIAN FACIAL
# =========================================================

def retrieve_all_facial():
    records = [
        item for item in get_valid_records()
        if item["metadata"].get("kategori") == "facial"
    ]

    return sorted(records, key=lambda item: item["id"])


def retrieve_facial_by_intent(query):
    """
    Mengambil layanan facial berdasarkan seluruh keluhan
    yang disebutkan pelanggan.

    Jerawat + wajah kusam akan mengambil kelompok acne
    sekaligus brightening.
    """

    acne = is_facial_acne_query(query)
    brightening = is_facial_brightening_query(query)

    selected_ids = []

    if acne:
        selected_ids.extend(FACIAL_ACNE_IDS)

    if brightening:
        selected_ids.extend(FACIAL_BRIGHTENING_IDS)

    # Jika tidak ada intent spesifik, tampilkan seluruh facial.
    if not selected_ids:
        return retrieve_all_facial()

    selected_ids = list(dict.fromkeys(selected_ids))

    return records_by_ids(selected_ids)


# =========================================================
# KEYWORD SEARCH
# =========================================================

def keyword_search(query, top_k=DEFAULT_TOP_K):
    """
    Pencarian keyword dengan bobot berdasarkan relevansi.
    Judul lebih penting daripada isi dokumen.
    """

    records = get_valid_records()
    query_terms = tokenize(query)

    if not query_terms:
        return []

    scored = []

    for item in records:
        metadata = item["metadata"]

        title = normalize(metadata.get("judul", ""))
        document = normalize(item["text"])
        keywords = normalize(
            metadata.get(
                "kata_kunci",
                metadata.get("keywords", "")
            )
        )

        score = 0.0
        matched_terms = []

        for term in query_terms:
            if term in title:
                score += 3.0
                matched_terms.append(term)

            elif term in keywords:
                score += 2.5
                matched_terms.append(term)

            elif term in document:
                score += 0.5
                matched_terms.append(term)

        phrase = " ".join(query_terms)

        if len(query_terms) >= 2 and phrase in title:
            score += 2.0

        if score > 0:
            result = dict(item)
            result["score"] = score
            result["source"] = ["keyword"]
            result["matched_terms"] = matched_terms

            scored.append(result)

    scored.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return scored[:max(1, top_k)]


# =========================================================
# SEMANTIC SEARCH
# =========================================================

def semantic_search(query, top_k=DEFAULT_TOP_K):
    collection = get_collection()

    if collection.count() == 0:
        return []

    candidate_count = min(
        SEMANTIC_CANDIDATE_K,
        collection.count()
    )

    results = collection.query(
        query_embeddings=[embed_query(query)],
        n_results=candidate_count,
        where={
            "$and": [
                {"status": {"$eq": "VERIFIED"}},
                {"aktif": {"$eq": True}},
                {"eligible_for_customer": {"$eq": True}},
            ]
        },
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    found = []

    ids = results.get("ids", [[]])[0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for i, chunk_id in enumerate(ids):
        distance = distances[i]

        if distance > MAX_DISTANCE:
            continue

        metadata = metadatas[i] or {}

        found.append({
            "id": chunk_id,
            "text": documents[i] or "",
            "metadata": metadata,
            "distance": distance,
            "score": max(0.0, 1.0 - distance),
            "source": ["semantic"],
        })

    return found[:max(1, top_k)]


# =========================================================
# HYBRID SEARCH DAN RERANKING
# =========================================================

def hybrid_search(query, top_k=DEFAULT_TOP_K):
    """
    Menggabungkan semantic dan keyword search dengan
    normalisasi skor serta prioritas relevansi kategori.
    """

    semantic_results = semantic_search(
        query,
        top_k=SEMANTIC_CANDIDATE_K
    )

    keyword_results = keyword_search(
        query,
        top_k=SEMANTIC_CANDIDATE_K
    )

    combined = {}

    for item in semantic_results:
        combined[item["id"]] = {
            **item,
            "semantic_score": max(
                0.0,
                1.0 - item["distance"]
            ),
            "keyword_score": 0.0,
            "source": ["semantic"],
        }

    for item in keyword_results:
        chunk_id = item["id"]

        if chunk_id in combined:
            combined[chunk_id]["keyword_score"] = item["score"]
            combined[chunk_id]["source"].append("keyword")
            combined[chunk_id]["matched_terms"] = item.get(
                "matched_terms",
                []
            )
        else:
            combined[chunk_id] = {
                **item,
                "semantic_score": 0.0,
                "keyword_score": item["score"],
                "source": ["keyword"],
            }

    query_terms = tokenize(query)
    query_length = max(len(query_terms), 1)
    group = detect_service_group(query)

    ranked = []

    for item in combined.values():
        metadata = item["metadata"]

        title = normalize(metadata.get("judul", ""))
        category = normalize(metadata.get("kategori", ""))

        max_keyword_score = 3.0 * query_length

        keyword_strength = min(
            item["keyword_score"] / max_keyword_score,
            1.0
        )

        title_matches = sum(
            1 for term in query_terms if term in title
        )

        title_strength = title_matches / query_length

        final_score = (
            item["semantic_score"] * 0.65
            + keyword_strength * 0.25
            + title_strength * 0.10
        )

        if group:
            if category == group:
                final_score += 0.12
            elif category in SERVICE_CATEGORIES:
                final_score -= 0.15

        if (
            "contoh jawaban" in title
            or "simulasi konsultasi" in title
        ):
            final_score -= 0.18

        item["final_score"] = final_score
        item["score"] = final_score

        ranked.append(item)

    ranked.sort(
        key=lambda item: item["final_score"],
        reverse=True
    )

    return ranked[:max(1, top_k)]


# =========================================================
# PENCARIAN LAYANAN
# =========================================================

def retrieve_service_records(query, top_k=DEFAULT_TOP_K):
    records = [
        item for item in get_valid_records()
        if item["metadata"].get("kategori") in SERVICE_CATEGORIES
    ]

    q = normalize(query)
    group = detect_service_group(q)

    # Facial berdasarkan seluruh intent yang ditemukan.
    if group == "facial":
        return retrieve_facial_by_intent(q)

    # Pencarian khusus creambath.
    if "creambath" in q or "cream bath" in q:
        matches = [
            item for item in records
            if "creambath" in normalize(
                item["metadata"].get("judul", "")
            )
        ]

        if matches:
            return matches

    # Daftar layanan rambut.
    if group == "rambut" and is_general_hair_list_query(q):
        return records_by_ids(SUMMARY_IDS["rambut"])

    # Daftar layanan kategori lainnya.
    if group and is_general_category_query(q):
        return records_by_ids(SUMMARY_IDS[group])

    results = hybrid_search(q, top_k=top_k)

    return [
        item for item in results
        if item["metadata"].get("kategori") in SERVICE_CATEGORIES
        and (
            group is None
            or item["metadata"].get("kategori") == group
        )
    ]


# =========================================================
# FUNGSI RETRIEVAL UTAMA
# =========================================================

def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:

    if not query or not query.strip():
        return []

    q = query.strip()
    normalized = normalize(q)

    # 1. Paket spesifik.
    package_id = detect_specific_package(q)

    if package_id:
        return retrieve_package_by_id(package_id)

    # 2. Perbandingan paket.
    if is_package_comparison(q, "cheapest"):
        return retrieve_package_extreme("cheapest")

    if is_package_comparison(q, "most_expensive"):
        return retrieve_package_extreme("most_expensive")

    # 3. Daftar paket.
    if is_package_list_query(q):
        return retrieve_all_packages()

    # 4. Pemilik salon.
    if contains_any(
        normalized,
        ["pemilik", "owner", "pendiri"]
    ):
        return records_by_ids([OWNER_ID])

    # 5. Profil salon.
    if contains_any(normalized, [
        "profil",
        "tentang salon",
        "ceritakan tentang",
    ]):
        return records_by_ids([PROFILE_ID])

    # 6. Lokasi dan kontak.
    if is_location_query(q) or is_contact_query(q):
        return records_by_ids([CONTACT_ID])

    # 7. Reservasi dan walk-in.
    if is_reservation_query(q) or is_walk_in_query(q):
        return records_by_ids(RESERVATION_IDS)

    # 8. Daftar semua layanan.
    if is_general_service_list_query(q):
        return records_by_ids(SUMMARY_IDS["semua_layanan"])

    # 9. Deteksi kategori layanan.
    group = detect_service_group(q)

    # 10. Prioritaskan facial.
    # Facial diproses sebelum panduan keluhan rambut.
    if group == "facial":
        results = retrieve_service_records(q, top_k)

        if results:
            return results

    # 11. Prioritaskan panduan konsultasi keluhan rambut.
    hair_complaint_results = retrieve_hair_complaint(q)

    if hair_complaint_results:
        return hair_complaint_results

    # 12. Kategori layanan lainnya.
    if group:
        results = retrieve_service_records(q, top_k)

        if results:
            return results

    # 13. Keluhan pelanggan yang tidak terdeteksi kategori.
    if is_customer_complaint_query(q):
        return hybrid_search(q, top_k)

    # 14. Fallback hybrid search.
    return hybrid_search(q, top_k)


# =========================================================
# TESTING RETRIEVAL
# =========================================================

def main():
    print("=" * 55)
    print("RAG SALON MUSLIMAH SHAFWAH")
    print("TEST HYBRID KNOWLEDGE BASE RETRIEVAL")
    print("=" * 55)

    question = input("\nMasukkan pertanyaan: ").strip()

    if not question:
        print("Pertanyaan tidak boleh kosong.")
        return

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
        print(f"ID           : {item['id']}")
        print(
            f"Kategori     : "
            f"{metadata.get('kategori', '-')}"
        )
        print(
            f"Judul        : "
            f"{metadata.get('judul', '-')}"
        )
        print(
            f"Distance     : "
            f"{item.get('distance', '-')}"
        )
        print(
            f"Source       : "
            f"{item.get('source', [])}"
        )
        print(
            f"Score        : "
            f"{item.get('final_score', item.get('score', 0)):.4f}"
        )
        print(f"Informasi    : {item['text']}")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
