
"""Preprocessing Knowledge Base JSON untuk pipeline RAG Salon Shafwah.

Aturan:
- Hanya chunk aktif dengan status VERIFIED yang diproses.
- Chunk DRAFT, TBD, dan status lainnya tidak masuk ke hasil preprocessing.
- ID chunk harus unik.
- Metadata disiapkan agar kompatibel dengan ChromaDB.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv


# =========================================================
# KONFIGURASI
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

INPUT_PATH = ROOT_DIR / os.getenv(
    "KB_INPUT", "data/kb_publik.json"
)

OUTPUT_PATH = ROOT_DIR / os.getenv(
    "KB_OUTPUT", "data/processed/kb_chunks.json"
)

# Produksi hanya menerima informasi VERIFIED.
ALLOWED_STATUS = {"VERIFIED"}


# =========================================================
# HELPER
# =========================================================

def normalize_status(value) -> str:
    """Menyeragamkan penulisan status KB."""
    return str(value or "DRAFT").strip().upper()


def parse_bool(value, default=False) -> bool:
    """Mengubah nilai boolean dari JSON atau string secara aman."""

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return value != 0

    if isinstance(value, str):
        value = value.strip().lower()

        if value in {"true", "1", "yes", "ya", "aktif"}:
            return True

        if value in {"false", "0", "no", "tidak", "nonaktif"}:
            return False

    return default


def get_keywords(chunk: dict) -> list[str]:
    """Mengambil kata kunci dari chunk KB."""

    keywords = chunk.get("kata_kunci") or []

    if isinstance(keywords, str):
        keywords = [keywords]

    if not isinstance(keywords, list):
        return []

    return [
        str(item).strip()
        for item in keywords
        if str(item).strip()
    ]


def get_price_value(value, field_name: str):
    """Memastikan metadata harga berupa angka."""

    if value is None or value == "":
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"Nilai {field_name} harus berupa angka, "
            f"tetapi ditemukan: {value!r}"
        )


# =========================================================
# DETEKSI KATEGORI
# =========================================================

def detect_category(chunk: dict) -> str:
    """Menentukan kategori berdasarkan ID, topik, judul, dan isi."""

    chunk_id = str(chunk.get("chunk_id") or "").upper()
    title = str(chunk.get("judul") or "").lower()
    topic = str(chunk.get("topik") or "").lower()
    content = str(chunk.get("isi") or "").lower()

    text = f"{title} {topic} {content}"

    # Pemetaan berdasarkan kelompok ID KB.
    id_categories = {
        "KB01": "profil",
        "KB02": "rambut",
        "KB03": "badan",
        "KB04": "facial",
        "KB05": "paket",
        "KB06": "promo",
        "KB07": "reservasi",
        "KB10": "rambut",
        "KB11": "facial",
        "KB12": "panduan",
        "KB13": "umum",
    }

    for prefix, category in id_categories.items():
        if chunk_id.startswith(prefix):
            # KB01 dapat berisi lokasi maupun profil.
            if prefix == "KB01":
                if any(word in text for word in [
                    "alamat",
                    "lokasi",
                    "maps",
                    "jam operasional",
                    "jam buka",
                    "jam tutup",
                ]):
                    return "lokasi"

            return category

    # Pemetaan tambahan untuk ID yang belum dikenal.
    rules = [
        ("lokasi", [
            "alamat", "lokasi", "maps",
            "jam operasional", "jam buka",
        ]),
        ("paket", [
            "paket shafwah", "paket perawatan",
            "bundling", "paket hemat",
        ]),
        ("promo", [
            "promo", "diskon", "potongan harga",
            "ulang tahun",
        ]),
        ("reservasi", [
            "reservasi", "booking", "pemesanan",
            "jadwal kunjungan",
        ]),
        ("kontak", [
            "whatsapp", "nomor telepon",
            "nomor salon", "kontak",
        ]),
        ("rambut", [
            "rambut", "creambath", "hair spa",
            "hair mask", "smoothing", "bleaching",
        ]),
        ("facial", [
            "facial", "wajah", "muka",
            "jerawat", "microdermabrasi",
        ]),
        ("badan", [
            "lulur", "body scrub", "massage",
            "ratus", "manicure", "pedicure",
            "sauna",
        ]),
        ("harga", [
            "harga", "biaya", "tarif",
        ]),
        ("panduan", [
            "konsultasi", "keluhan", "keamanan",
            "panduan", "penanganan",
        ]),
        ("profil", [
            "profil salon", "tentang salon",
            "visi", "misi",
        ]),
    ]

    for category, keywords in rules:
        if any(keyword in text for keyword in keywords):
            return category

    return "umum"


# =========================================================
# PEMBUATAN TEKS EMBEDDING
# =========================================================

def build_embedding_text(chunk: dict) -> str:
    """Menyusun teks lengkap yang akan diubah menjadi embedding."""

    category = detect_category(chunk)

    title = str(chunk.get("judul") or "").strip()
    content = str(chunk.get("isi") or "").strip()
    topic = str(chunk.get("topik") or "").strip()

    keywords = get_keywords(chunk)

    parts = [
        f"Kategori: {category}",
        f"Topik: {topic}",
        f"Judul: {title}",
        f"Informasi: {content}",
    ]

    if keywords:
        parts.append(
            "Kata kunci: " + ", ".join(keywords)
        )

    return "\n".join(parts)


# =========================================================
# PEMBERSIHAN DAN PENYIAPAN CHUNK
# =========================================================

def clean_chunk(chunk: dict) -> dict:
    """Mengubah satu chunk KB menjadi format siap embedding."""

    chunk_id = str(chunk["chunk_id"]).strip()
    status = normalize_status(chunk.get("status"))

    category = detect_category(chunk)

    metadata = {
        "chunk_id": chunk_id,
        "topik": str(chunk.get("topik") or ""),
        "kategori": category,
        "judul": str(chunk.get("judul") or "").strip(),
        "status": status,
        "sumber": str(chunk.get("sumber") or ""),
        "diperbarui": str(chunk.get("diperbarui") or ""),
        "aktif": True,
        "eligible_for_customer": True,
    }

    # Metadata harga harus berupa angka agar kompatibel
    # dengan penyimpanan dan filter ChromaDB.
    for field in ("harga_min", "harga_max"):
        value = get_price_value(
            chunk.get(field),
            field,
        )

        if value is not None:
            metadata[field] = value

    return {
        "id": chunk_id,
        "text": build_embedding_text(chunk),
        "metadata": metadata,
    }


# =========================================================
# PROSES PREPROCESSING
# =========================================================

def preprocess() -> tuple[list[dict], dict]:
    """Membaca KB dan menghasilkan chunks VERIFIED."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"File KB tidak ditemukan: {INPUT_PATH}"
        )

    with INPUT_PATH.open("r", encoding="utf-8") as file:
        kb = json.load(file)

    if not isinstance(kb, dict):
        raise ValueError(
            "Format KB harus berupa JSON object."
        )

    chunks = kb.get("chunks")

    if not isinstance(chunks, list):
        raise ValueError(
            "Properti 'chunks' harus berupa list."
        )

    seen_ids = set()
    prepared = []
    skipped = Counter()

    for index, chunk in enumerate(chunks, start=1):

        if not isinstance(chunk, dict):
            skipped["invalid_record"] += 1
            continue

        chunk_id = str(
            chunk.get("chunk_id") or ""
        ).strip()

        title = str(
            chunk.get("judul") or ""
        ).strip()

        content = str(
            chunk.get("isi") or ""
        ).strip()

        status = normalize_status(
            chunk.get("status")
        )

        # Validasi field wajib.
        if not chunk_id or not title or not content:
            skipped["missing_required_fields"] += 1
            continue

        # Validasi ID duplikat.
        if chunk_id in seen_ids:
            raise ValueError(
                f"chunk_id duplikat ditemukan: {chunk_id}"
            )

        seen_ids.add(chunk_id)

        # Hanya chunk aktif yang boleh diproses.
        if not parse_bool(chunk.get("aktif"), default=False):
            skipped["inactive"] += 1
            continue

        # Hanya VERIFIED yang boleh masuk ke KB produksi.
        if status != "VERIFIED":
            skipped[f"status_{status.lower()}"] += 1
            continue

        prepared.append(clean_chunk(chunk))

    # Jangan menimpa hasil preprocessing lama dengan data kosong.
    if not prepared:
        raise ValueError(
            "Tidak ada chunk VERIFIED dan aktif yang dapat diproses. "
            "Periksa status, nilai aktif, dan isi KB. "
            "File output lama tidak ditimpa."
        )

    # Simpan hasil preprocessing.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            prepared,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # Laporan preprocessing.
    summary = {
        "file_input": str(
            INPUT_PATH.relative_to(ROOT_DIR)
        ),
        "file_output": str(
            OUTPUT_PATH.relative_to(ROOT_DIR)
        ),
        "total_input": len(chunks),
        "total_prepared": len(prepared),
        "prepared_by_status": dict(
            Counter(
                item["metadata"]["status"]
                for item in prepared
            )
        ),
        "prepared_by_category": dict(
            Counter(
                item["metadata"]["kategori"]
                for item in prepared
            )
        ),
        "skipped": dict(skipped),
        "verified_only": True,
    }

    return prepared, summary


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    try:
        records, report = preprocess()

        print("\n" + "=" * 55)
        print("HASIL PREPROCESSING KB SALON MUSLIMAH SHAFWAH")
        print("=" * 55)

        print(
            json.dumps(
                report,
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\nContoh teks yang akan di-embedding:\n")
        print(records[0]["text"])

        print("\nPreprocessing berhasil.")
        print(
            f"Total chunk VERIFIED: {len(records)}"
        )

    except Exception as exc:
        print(
            f"\nERROR PREPROCESSING: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)
