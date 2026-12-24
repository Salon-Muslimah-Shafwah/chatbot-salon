
"""Hybrid Retrieval Knowledge Base Salon Muslimah Shafwah."""

import logging
import os
import re
import sys
from functools import lru_cache
from itertools import combinations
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

# Gabungan menu pricelist 2026 dan 2027. Yang tidak ada di KB terpasang dilewati.
FACIAL_ACNE_IDS = [
    "KB04-034",
    "KB04-035",
    "KB04-036",
    "KB04-037",
]

FACIAL_BRIGHTENING_IDS = [
    "KB04-048",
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
RESERVATION_FAQ_ID = "KB13-011"
BOOKING_RULES_ID = "KB07-003"
OWNER_ID = "KB09-001"

SERVICE_CATEGORIES = {"rambut", "badan", "facial"}
# Nama keluarga paket di pricelist 2026 (shafwah) dan 2027, dengan ejaan yang biasa dipakai pelanggan.
PACKAGE_FAMILIES = {
    "shafwah": r"shafwah",
    "hair": r"hair|rambut",
    "rileks": r"rileks|relaks|relax|rilex|rilek",
    "facial": r"facial(?: shafwah)?",
    "melati": r"melati|pra ?nikah|pre ?wedding|pengantin",
}
PACKAGE_NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(("satu", "dua", "tiga", "empat", "lima", "enam"), 1)
}
_NUMBER = rf"\d{{1,3}}|{'|'.join(PACKAGE_NUMBER_WORDS)}"
_FAMILY = "|".join(PACKAGE_FAMILIES.values())
PACKAGE_MENTION = re.compile(
    rf"\b(?=paket|(?:rileks|relaks|relax|melati)\b)(?:paket ?)?(?:hemat )?(?:(?P<family>{_FAMILY})\b)?"
    rf"(?: ?(?:nomor |no |ke )?(?P<first>{_NUMBER})(?!\d| ?(?:ribu|rb|k|orang)\b)\b"
    rf"(?: (?:dan|sama|vs|atau|dengan) (?:paket )?(?:(?P<family2>{_FAMILY}) ?)?(?P<second>{_NUMBER})(?!\d| ?(?:ribu|rb|k|orang)\b)\b)?)?"
)
CATALOG_SERVICE_ID = re.compile(r"KB0[234]-\d{3}")
BUDGET_AMOUNT = re.compile(
    r"\b(?:rp\s*(\d{1,3}(?:\.\d{3})+|\d{4,})|"
    r"(\d+(?:[.,]\d+)?)\s*(?:ribu|rb|k))\b",
    re.IGNORECASE,
)
LOWEST_SERVICE_PRICE = re.compile(
    r"\b(?:(?:treatment|layanan|perawatan) (?:yang )?paling murah|"
    r"paling murah (?:untuk )?(?:treatment|layanan|perawatan))\b"
)
HIGHEST_SERVICE_PRICE = re.compile(r"\b(?:treatment|layanan|perawatan) (?:yang )?paling mahal\b")
CATALOG_LISTS = (
    (re.compile(r"(?:berapa )?harga facial acne(?: berapa)?"), FACIAL_ACNE_IDS),
    (re.compile(
        r"(?:aku mau creambath ada pilihan (?:treatment )?|(?:ada )?pilihan (?:treatment )?creambath )"
        r"(?:apa saja|apa aja)"
    ), ["KB02-002", "KB02-003", "KB02-016"]),
    (re.compile(r"(?:(?:apakah )?ada treatment yang bisa dilakukan|"
                r"(?:apakah )?(?:tersedia|ada) hair mask) tanpa pijat"),
     ["KB02-011", "KB02-012"]),
)

# Panduan konsultasi berdasarkan keluhan pelanggan.
COMPLAINT_GUIDANCE_IDS = {
    "rambut_kering": ["KB10-001"],
    "rambut_mengembang": ["KB10-003"],
    "rambut_bercabang": ["KB10-002"],
    "rambut_rontok": ["KB10-006"],
    "kulit_kepala_berminyak": ["KB10-004"],
    "ketombe": ["KB10-005"],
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

@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "description": "KB publik Salon Muslimah Shafwah",
        },
    )


def get_valid_records(ids=None):
    """Mengambil chunk yang boleh digunakan chatbot, opsional berdasarkan ID."""
    data = get_collection().get(ids=ids, include=["documents", "metadatas"])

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
    if not ids:
        return []
    records = get_valid_records(list(ids))
    record_map = {item["id"]: item for item in records}

    return [
        record_map[chunk_id]
        for chunk_id in ids
        if chunk_id in record_map
    ]


# =========================================================
# NORMALISASI
# =========================================================

CUSTOMER_WORDS = {
    "brp": "berapa", "berapaan": "berapa", "hrg": "harga", "harganya": "harga",
    "biayanya": "biaya", "nmr": "nomor", "wa": "whatsapp", "yg": "yang", "utk": "untuk",
    "dgn": "dengan", "gmn": "gimana", "dateng": "datang", "bgt": "banget",
    "pgn": "pengen", "gak": "nggak", "ga": "nggak", "gk": "nggak",
    "ngga": "nggak", "creambat": "creambath", "ngecat": "cat",
    "bukanya": "buka", "tutupnya": "tutup", "lokasinya": "lokasi",
    "kalo": "kalau", "dmn": "dimana",
}
CUSTOMER_WORD_PATTERN = re.compile(r"\b(?:" + "|".join(CUSTOMER_WORDS) + r")\b", re.IGNORECASE)
CATALOG_QUESTION_WORDS = frozenset(
    "aku saya kak mbak min admin salon shafwah muslimah hai halo boleh bisa mau ingin pengen tanya nanya "
    "dong ya yah nih sih deh aja saja hehe yang itu ini situ sana untuk di ke apa apakah ada punya tersedia "
    "berapa harga tarif biaya kena info tentang treatment layanan perawatan kalau bayar pakai".split()
)
FACTUAL_KB_IDS = {"KB01-002", "KB08-001"}


def normalize_customer_query(text: str) -> str:
    return CUSTOMER_WORD_PATTERN.sub(lambda match: CUSTOMER_WORDS[match[0].lower()], text)


def normalize(text):
    text = normalize_customer_query(str(text)).lower()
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

def find_packages(query, packages):
    """
    Paket yang disebut pelanggan: "rileks 2", "paket melati", atau "paket 1".

    Nomor tanpa nama paket cocok dengan semua paket bernomor itu. Paket yang tidak ada di daftar harga
    yang berlaku (mis. "Paket Shafwah 1" di pricelist 2027) masuk ke daftar yang tidak ditemukan.
    Hasil: (paket yang cocok, sebutan yang tidak ditemukan, apakah ada paket yang disebut).
    """
    found, missing = [], []
    mentions = list(PACKAGE_MENTION.finditer(normalize(query)))
    for match in mentions:
        # "Paket Hair 1 sama Rileks 2" menyebut dua keluarga, "Paket Hair 1 dan 2" hanya satu.
        asked = [(match["family"], match["first"])]
        if match["second"]:
            asked.append((match["family2"] or match["family"], match["second"]))
        for word, digit in asked:
            number = PACKAGE_NUMBER_WORDS.get(digit, digit)
            family = next((name for name, pattern in PACKAGE_FAMILIES.items()
                           if word and re.fullmatch(pattern, word)), None)
            # "Paket Shafwah" tanpa nomor berarti paket apa saja di salon ini.
            if family == "shafwah" and number is None:
                family = None
            matches = [
                item for item in packages
                if (title := normalize(item["metadata"]["judul"]).split())
                and (family is None or family in title)
                and (number is None or title[-1] == number)
            ]
            if matches:
                found += [item for item in matches if item not in found]
            else:
                missing.append(" ".join(part for part in ("Paket", (word or "").title(), number) if part))
    return found, missing, bool(mentions)


def is_package_comparison(query, mode):
    q = normalize(query)
    if not re.search(r"\b(?:paket|bundling)\b", q):
        return False

    if mode == "cheapest":
        terms = [
            "paling murah",
            "termurah",
            "harga terendah",
            "paket termurah",
            "paling hemat",
            "paling irit",
            "paling ekonomis",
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

    return bool(re.search(
        r"\b(?:jenis|daftar) (?:layanan |perawatan |treatment )?rambut\b|"
        r"\b(?:layanan|perawatan|treatment) rambut (?:apa saja|apa aja|yang tersedia)\b",
        q,
    ))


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


BOOKING_TERMS = r"(?:reservasi|booking|book|(?:buat|bikin) janji(?: temu)?|janji temu|janjian|pesan (?:tempat|jadwal))"
VISIT_POLICY = re.compile(
    rf"\b(?:walk ?in|(?:langsung|tinggal) (?:datang|mampir|ke salon)|(?:datang|mampir) (?:langsung|aja|saja)|"
    rf"(?:tanpa|belum|nggak(?: usah| perlu)?|tidak(?: usah| perlu)?) {BOOKING_TERMS}|"
    rf"(?:wajib|mesti|harus|perlu) (?:ada |pakai )?{BOOKING_TERMS}|"
    rf"{BOOKING_TERMS} (?:dulu|terlebih dahulu|wajib|harus|perlu))\b"
)
VISIT_SLOT = re.compile(
    r"\b(?:slot|jadwal)\b.*\b(?:kosong|tersedia|hari ini|besok|lusa|jam|booking|reservasi)\b|"
    r"\b(?:ada|cek|masih|ketersediaan) (?:sisa )?slot\b|"
    r"\b(?:bisa|boleh) (?:\w+ ){0,4}(?:datang|mampir|booking|reservasi) (?:hari ini|besok|lusa|jam|nanti|malam ini)\b"
)


def detect_visit_intent(query):
    q = normalize(query)
    if re.search(r"\b(?:harga|biaya|tarif|promo|diskon|bayar|pembayaran|dp|alamat|lokasi|"
                 r"buka|tutup|batal\w*|terlambat|telat|reschedule|ubah jadwal|ganti jadwal|konfirmasi ulang)\b", q):
        return None
    if VISIT_SLOT.search(q):
        return "availability"
    if VISIT_POLICY.search(q):
        return "policy"
    return None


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
    return detect_visit_intent(query) == "policy"


def is_customer_complaint_query(query):
    q = normalize(query)
    return contains_any(q, COMPLAINT_TERMS)


def is_general_category_query(query):
    q = normalize(query)
    group = detect_service_group(q)

    if not group:
        return False
    if group == "rambut":
        return is_general_hair_list_query(q)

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

HAIR_TYPE_TERMS = {
    "bergelombang": r"bergelombang|gelombang|wavy|keriting|ikal|kribo|curly",
    "tebal": r"teb(?:a|e)l|lebat",
    "tipis": r"tipis",
}


def detect_hair_types(query):
    q = normalize(query)
    # Keep the description tied to "rambut" so "budget tipis" cannot match.
    hair = r"rambut(?:ku|nya)?(?: (?:aku|saya|gue|gua|gw|kakak|yang|itu|tipe))?"
    types = "|".join(HAIR_TYPE_TERMS.values())
    description = re.search(
        rf"\b{hair} (?:(?:yang|itu|agak|sangat|cukup|memang|secara alami) )*((?:{types})\b"
        rf"(?:(?: banget| alami)? (?:dan |tapi |atau )?(?:{types})\b)*)",
        q,
    )
    if not description:
        return []
    return [
        label for label, terms in HAIR_TYPE_TERMS.items()
        if re.search(rf"\b(?:{terms})\b", description[1])
    ]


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
        "kulit kepala",
        "ketombe",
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

    if contains_any(q, ["bercabang", "rusak", "patah", "rapuh", "catokan", "hair dryer"]):
        guidance_ids.extend(COMPLAINT_GUIDANCE_IDS["rambut_bercabang"])

    if contains_any(q, ["rontok", "kerontokan", "menipis", "penipisan", "makin tipis", "semakin tipis", "kebotakan", "pitak"]):
        guidance_ids.extend(COMPLAINT_GUIDANCE_IDS["rambut_rontok"])

    if contains_any(q, ["berminyak", "lepek"]):
        guidance_ids.extend(COMPLAINT_GUIDANCE_IDS["kulit_kepala_berminyak"])

    if contains_any(q, ["ketombe", "kulit kepala gatal"]):
        guidance_ids.extend(COMPLAINT_GUIDANCE_IDS["ketombe"])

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

    if "KB10-004" in combined and "KB10-005" not in combined:
        # The oily-scalp guide mentions these catalogue options for consultation.
        for item in records_by_ids(["KB02-003", "KB02-004", "KB02-001"]):
            combined[item["id"]] = item

    return list(combined.values())


# =========================================================
# PENCARIAN PAKET
# =========================================================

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

def record_aliases(record):
    _, _, aliases = record["text"].rpartition("\nKata kunci:")
    return [record["metadata"].get("judul", ""), *aliases.split(",")]


# Nama umum yang punya beberapa varian di katalog: semua variannya ditampilkan.
SERVICE_FAMILIES = {
    frozenset({"hair", "spa"}): "hair spa",
    frozenset({"creambath"}): "creambath",
    frozenset({"cream", "bath"}): "creambath",
    frozenset({"hair", "mask"}): "hair mask",
}


def lookup_kb_question(query: str) -> tuple[list[dict], list[dict]]:
    """Find exact factual matches and stronger KB signals for free-form questions."""
    normalized = normalize(query)
    normalized = re.sub(r"\bnggak(?: (?:kak|mbak|min|ya|sih))?$", "", normalized)
    query_terms = set(normalized.split()) - CATALOG_QUESTION_WORDS
    if not query_terms or query_terms <= {"rambut", "badan", "wajah", "facial", "kulit"}:
        return [], []

    records = get_valid_records()
    family = SERVICE_FAMILIES.get(frozenset(query_terms))
    if family:
        variants = [
            record for record in records
            if CATALOG_SERVICE_ID.fullmatch(record["id"])
            and normalize(record["metadata"]["judul"]).startswith(f"{family} ")
            and "anak" not in normalize(record["metadata"]["judul"]).split()
        ]
        if variants:
            return sorted(variants, key=lambda record: record["id"]), variants

    facts = []
    related = []
    query_phrase = f" {normalized.strip()} "
    for record in records:
        aliases = {normalize(alias) for alias in record_aliases(record)}
        exact = False
        relevance = 0
        for alias in aliases:
            terms = set(alias.split()) - CATALOG_QUESTION_WORDS
            if terms == query_terms:
                exact = True
            if len(terms) >= 2 and f" {alias} " in query_phrase:
                relevance = max(relevance, len(terms))

        if exact and (CATALOG_SERVICE_ID.fullmatch(record["id"]) or record["id"] in FACTUAL_KB_IDS):
            facts.append(record)
        if exact or relevance:
            related.append((relevance, record))

    related.sort(key=lambda match: (-match[0], match[1]["id"]))
    return (
        sorted(facts, key=lambda record: record["id"]) if len(facts) <= 6 else [],
        [record for _, record in related[:DEFAULT_TOP_K]],
    )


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
        aliases = record_aliases(item)
        aliases.append(str(metadata.get("kata_kunci", metadata.get("keywords", ""))))
        keywords = set(normalize(" ".join(aliases)).split())
        title_terms = set(title.split())
        document_terms = set(document.split())

        score = 0.0
        matched_terms = []

        for term in query_terms:
            if term in title_terms:
                score += 3.0
                matched_terms.append(term)

            elif term in keywords:
                score += 2.5
                matched_terms.append(term)

            elif term in document_terms:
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
    count = collection.count()
    if count == 0:
        return []

    candidate_count = min(SEMANTIC_CANDIDATE_K, count)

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

def hybrid_search(query, top_k=DEFAULT_TOP_K, *, service_group=None):
    """
    Menggabungkan semantic dan keyword search dengan
    normalisasi skor serta prioritas relevansi kategori.
    """

    try:
        semantic_results = semantic_search(query, top_k=SEMANTIC_CANDIDATE_K)
    except Exception:
        logging.warning("Pencarian semantik gagal, memakai pencarian kata kunci.", exc_info=True)
        semantic_results = []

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
        if service_group and category != service_group:
            continue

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
    q = normalize(query)
    group = detect_service_group(q)

    # Facial berdasarkan seluruh intent yang ditemukan.
    if group == "facial":
        return retrieve_facial_by_intent(q)

    # Pencarian khusus creambath.
    if "creambath" in q or "cream bath" in q:
        matches = [
            item for item in get_valid_records()
            if item["metadata"].get("kategori") in SERVICE_CATEGORIES
            and "creambath" in normalize(
                item["metadata"].get("judul", "")
            )
        ]

        if matches:
            return matches

    # Daftar layanan kategori.
    if group and is_general_category_query(q):
        return records_by_ids(SUMMARY_IDS[group])

    results = hybrid_search(q, top_k=top_k, service_group=group)
    return [item for item in results if item["metadata"].get("kategori") in SERVICE_CATEGORIES]


COMBINED_PRICE_SIGNAL = re.compile(r"\b(?:harga|biaya|tarif|berapa|total|habis|budget|bujet|anggaran)\b")
COMBINED_PRICE_WORDS = CATALOG_QUESTION_WORDS | frozenset(
    "kira kisaran sekitar sekaligus sekalian sekaligusnya total habis semuanya jadi budget bujet anggaran cukup nggak uang duit dana buat".split()
)


def combined_catalog_services(query: str) -> list[tuple[str, list[dict]]] | None:
    """Resolve each named item in an additive price question independently."""
    query = normalize_customer_query(query)
    normalized = normalize(query)
    if not COMBINED_PRICE_SIGNAL.search(normalized) or re.search(
        r"\b(?:atau|beda|bandingkan|aman|cocok|durasi|efek|manfaat|tanpa|nggak mau|jangan|bukan|qris|booking|reservasi)\b",
        normalized,
    ):
        return None

    query = BUDGET_AMOUNT.sub("", query)
    parts = re.split(r"\b(?:dan|sama|plus|bareng|dengan)\b|[+&]|(?<!\d),|,(?!\d)", query, flags=re.IGNORECASE)
    mentions = [
        " ".join(word for word in normalize(part).split() if word not in COMBINED_PRICE_WORDS)
        for part in parts
    ]
    mentions = [part for part in mentions if part]
    if not 2 <= len(mentions) <= 4:
        return None

    catalogue = [record for record in get_valid_records() if CATALOG_SERVICE_ID.fullmatch(record["id"])]
    connectors = {"dan", "sama", "plus", "bareng", "dengan", "+"}
    requested_terms = set(" ".join(mentions).split())
    for record in catalogue:
        for alias in record_aliases(record):
            words = set(normalize(alias.replace("+", " + ")).split())
            if words & connectors and words - connectors - COMBINED_PRICE_WORDS == requested_terms:
                return [(record["metadata"]["judul"], [record])]

    services = []
    for mention in mentions:
        terms = set(mention.split())
        if terms <= {"rambut", "badan", "tubuh", "wajah", "kulit"}:
            services.append((mention, []))
            continue
        matches = [
            record for record in catalogue
            if any(set(normalize(alias).split()) - CATALOG_QUESTION_WORDS == terms for alias in record_aliases(record))
        ]
        if mention == "facial acne":
            # Only Mask Acne (KB04-037) hanya masker, bukan facial.
            matches = [record for record in catalogue if record["id"] in FACIAL_ACNE_IDS and record["id"] != "KB04-037"]
        elif not matches or mention in {"facial", "creambath", "cream bath", "hair spa", "hair mask"}:
            title_prefix = "creambath" if mention == "cream bath" else mention
            matches = [
                record for record in catalogue
                if f"{normalize(record['metadata']['judul'])} ".startswith(f"{title_prefix} ")
                and ("anak" in terms or "anak" not in normalize(record["metadata"]["judul"]).split())
            ] or matches
        services.append((mention, matches))
    return services if any(records for _, records in services) else None


def catalog_budget(query: str) -> int | None:
    if not re.search(r"\b(?:budget|bujet|anggaran|duit|dana|uang|di ?bawah|maks(?:imal)?)\b", query, re.IGNORECASE):
        return None
    amounts = list(BUDGET_AMOUNT.finditer(query))
    if len(amounts) != 1:
        return None
    rupiah, thousands = amounts[0].groups()
    return int(rupiah.replace(".", "")) if rupiah else int(float(thousands.replace(",", ".")) * 1000)


BUDGET_FILLER = CATALOG_QUESTION_WORDS | frozenset(
    "budget bujet budgetku anggaran duit dana uang uangku cuma punya ada segitu sekitar maksimal maks bawah dibawah "
    "enaknya enak dapat dapet ambil pilih pilihan rekomendasi rekomendasikan saran sarankan cocok cocoknya buat "
    "cukup ngapain bagusnya bagus sebaiknya mending rp ribu rb k jt juta segini nggak banget doang".split()
)


def is_budget_question(query: str) -> bool:
    """Budget tanpa topik lain, mis. "Budget 200rb enaknya apa?", dianggap mencari layanan salon."""
    if catalog_budget(query) is None:
        return False
    words = normalize(BUDGET_AMOUNT.sub(" ", query)).split()
    return re.search(r"\bapa(?:kah|an)?\b|\b(?:rekomendasi|saran|pilihan)\w*\b", normalize(query)) is not None and all(
        word in BUDGET_FILLER for word in words
    )


def priced_catalog_services(query: str) -> list[dict]:
    group = detect_service_group(query)
    records = [
        record for record in get_valid_records()
        if CATALOG_SERVICE_ID.fullmatch(record["id"])
        and (group is None or record["metadata"].get("kategori") == group)
        and isinstance(record["metadata"].get("harga_min"), (int, float))
        and not normalize(record["metadata"].get("judul", "")).startswith(("makeup", "menyewakan"))
    ]
    return sorted(records, key=lambda record: (record["metadata"]["harga_min"], record["id"]))


def catalog_price_options(query: str) -> list[tuple[dict, ...]] | None:
    """Find verifiable catalogue prices for generic price and budget questions."""
    normalized = normalize(query)
    if "paket" in normalized or is_customer_complaint_query(query):
        return None

    for pattern, ids in CATALOG_LISTS:
        if pattern.fullmatch(normalized):
            records = records_by_ids(ids)
            if records and all(isinstance(record["metadata"].get("harga_min"), (int, float)) for record in records):
                return [(record,) for record in records]
            return None

    lowest = LOWEST_SERVICE_PRICE.search(normalized)
    highest = HIGHEST_SERVICE_PRICE.search(normalized)
    budget = catalog_budget(query)
    if not (lowest or highest) and (
        budget is None
        or not (re.search(r"\b(?:treatment|layanan|perawatan)\b", normalized) or is_budget_question(query))
        or re.search(r"\b(?:hair spa|hair mask|creambath|facial acne|smoothing|pijat|lulur)\b", normalized)
    ):
        return None

    records = priced_catalog_services(query)
    if lowest:
        if not records:
            return []
        minimum = records[0]["metadata"]["harga_min"]
        return [(item,) for item in records if item["metadata"]["harga_min"] == minimum]

    if highest:
        priced = [item for item in records if isinstance(item["metadata"].get("harga_max"), (int, float))]
        if not priced:
            return []
        maximum = max(item["metadata"]["harga_max"] for item in priced)
        return [(item,) for item in priced if item["metadata"]["harga_max"] == maximum]

    if "di bawah" in normalized:
        budget -= 1

    quantity = 2 if re.search(r"\b(?:2|dua) (?:treatment|layanan|perawatan)\b", normalized) else 1
    totals = []
    for option in combinations(records, quantity):
        upper_prices = [record["metadata"].get("harga_max") for record in option]
        if all(isinstance(price, (int, float)) for price in upper_prices):
            total = sum(upper_prices)
            if total <= budget:
                totals.append((total, option))
    totals.sort(key=lambda item: item[0], reverse=True)
    return [option for _, option in totals[:5]]


SERVICE_KNOWLEDGE_ROUTES = [
    (r"\b(?:promo|diskon)\b(?: (?:ulang tahun|apa|yang|tersedia|hari ini|sekarang|ada)|$)",
     ["KB06-001", "KB06-002"]),
    (r"\b(?:semua biaya|biaya tambahan|harga sudah termasuk)\b", ["KB13-009", "KB13-014"]),
    (r"\bpaket\b.*\b(?:hemat|menghemat|satu per satu)\b", ["KB13-010", "KB05-003", "KB03-022", "KB03-021"]),
    (r"\b(?:menikah|nikah|pernikahan|pengantin)\b",
     ["KB12-001", "KB12-002", "KB05-008", "KB05-009", "KB05-010"]),
    (r"\b(?:wisuda|acara penting)\b", ["KB12-001", "KB12-002"]),
    (r"\bfacial\b.*\bcreambath\b.*\b(?:sekaligus|berapa)\b",
     ["KB04-048", "KB04-035", "KB02-002", "KB02-003", "KB13-009"]),
    (r"\b(?:harga|biaya)\b.*\bpanjang rambut\b",
     ["KB02-003", "KB02-009", "KB13-009"]),
    (r"\b(?:perbedaan|beda)\b.*\bfacial biasa\b.*\bfacial acne\b",
     ["KB13-005", "KB13-006", "KB04-048", "KB13-014"]),
    (r"\b(?:wajah|wajahku|muka)\b.*\bberminyak\b.*\bkering\b",
     ["KB11-003", "KB11-004", "KB12-001"]),
    (r"\b(?:kulit|wajah)\b.*\bsensitif\b", ["KB11-002", "KB12-002"]),
    (r"\b(?:facial|wajah)\b.*\b(?:berjerawat|jerawat|komedo)\b",
     ["KB11-001", "KB11-004", *FACIAL_ACNE_IDS]),
    (r"\b(?:muka|wajah)\b.*\b(?:kusam|glowing)\b",
     ["KB11-005", "KB04-048", "KB04-038", "KB04-040"]),
    (r"\bkulit kusam\b", ["KB12-001", "KB11-005"]),
    (r"\b(?:belum pernah facial|facial\b.*\b(?:pertama kali|belum pernah|mulai dari mana))\b",
     ["KB12-001", "KB13-005", "KB04-048"]),
    (r"\brambut\b.*\b(?:dan|sama) wajah\b.*\b(?:sekaligus|bareng)\b",
     ["KB02-C1", "KB04-C3", "KB04-C4"]),
    (r"\b(?:pertama kali (?:ke|datang ke) salon|belum tahu masalah kulit|konsultasi (?:dulu|terlebih dahulu)|"
     r"berdasarkan keluhan(?:ku)?|worth it)\b",
     ["KB12-001", "KB12-002"]),
    (r"\b(?:tanpa|non) pijat\b", ["KB02-011", "KB02-012"]),
    (r"\b(?:relaksasi|relaxasi)\b", ["KB03-022", "KB05-003", "KB03-035", "KB02-010"]),
    (r"\b(?:perawatan|layanan|treatment) (?:badan|tubuh)\b", ["KB03-C2", "KB13-008"]),
    (r"\brambut berhijab\b", ["KB13-001", "KB13-013"]),
    (r"\bmerawat rambut\b.*\blebih sehat\b", ["KB13-001", "KB12-001"]),
    (r"\b(?:treatment|layanan) yang tersedia untuk wajah\b", SUMMARY_IDS["facial"]),
    (r"\b(?:perbedaan|beda|bandingkan)\b.*(?:\bhair spa\b.*\bhair mask\b|\bhair mask\b.*\bhair spa\b)",
     ["KB02-004", "KB02-010", "KB02-011", "KB02-012", "KB13-014"]),
    (r"\bhair mask\b.*\bhalus\b", ["KB02-011", "KB02-012", "KB13-014"]),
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

    price_options = catalog_price_options(q)
    if price_options is not None:
        return list({record["id"]: record for option in price_options for record in option}.values())

    if is_walk_in_query(q) or re.search(r"\blangsung dateng\b", normalized):
        if contains_any(normalized, ["potong rambut", "gunting rambut"]):
            return records_by_ids([*RESERVATION_IDS, "KB02-006"])

    # 1. Paket spesifik.
    if re.search(r"\bpaket\b", normalized):
        all_packages = retrieve_all_packages()
        packages, missing, _ = find_packages(q, all_packages)

        if packages and (missing or len(packages) < len(all_packages)):
            return packages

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
    visit_intent = detect_visit_intent(q)
    if visit_intent or is_reservation_query(q):
        return records_by_ids([*RESERVATION_IDS, RESERVATION_FAQ_ID])

    hair_types = detect_hair_types(q)
    if hair_types and detect_service_group(q) == "rambut":
        guidance = retrieve_hair_complaint(q)
        if "bergelombang" in hair_types:
            guidance += records_by_ids(["KB10-003"])
        guidance += records_by_ids(["KB12-001"])
        if re.search(r"\bsmoothing\b", normalized):
            guidance += records_by_ids(["KB13-004"])
        elif re.search(r"\b(?:cream ?bath|hair spa|hair mask|potong rambut|gunting rambut|blow|catok|bleaching|cat rambut)\b", normalized):
            guidance += retrieve_service_records(q, top_k)
        if guidance:
            return list({record["id"]: record for record in guidance}.values())

    if "creambath" in normalized or "cream bath" in normalized:
        if detect_service_group(q) == "rambut" and not contains_any(normalized, ["paket", "hair spa", "hair mask"]):
            results = retrieve_service_records(q, top_k)
            if results:
                return results

    for pattern, ids in SERVICE_KNOWLEDGE_ROUTES:
        if re.search(pattern, normalized):
            records = records_by_ids(ids)
            if records:
                return records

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

    # 13. Fallback hybrid search.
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
