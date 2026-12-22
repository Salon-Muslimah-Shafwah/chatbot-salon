"""Tulis ulang harga di data/kb_publik.json dari data/pricelist-2027.json.

File pricelist-nya salinan dari repo salon-muslimah-shafwah (backend/src/data), jadi chatbot dan Kasir
memakai angka yang sama. Aman dijalankan berulang: python scripts/perbarui_kb_pricelist.py
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
KB_PATH = DATA / "kb_publik.json"
TANGGAL = "2026-12-21"
SUMBER = "Pricelist Salon Muslimah Shafwah, Desember 2026 - Desember 2027 (PRICELIST.pdf dari Owner)"

# Nama menu di Kasir -> kode potongan. Kode lama dipertahankan karena dipakai di retriever dan tes.
ID_MENU = {
    "Cuci Blow Dry": "KB02-001",
    "Creambath A Plus Pijat Bahu Dada": "KB02-002",
    "Creambath B": "KB02-003",
    "Hair Spa B": "KB02-004",
    "Cat Rambut Tutup Uban": "KB02-005",
    "Gunting rambut": "KB02-006",
    "Gunting Cuci Blow Dry": "KB02-007",
    "Smoothing": "KB02-009",
    "Hair Spa A, Plus Pijat Bahu Dada": "KB02-010",
    "Hair Mask Keratin/Matrix Non Pijat": "KB02-011",
    "Hair Mask Natural Non Pijat": "KB02-012",
    "Catok + Vitamin": "KB02-013",
    "Gunting Blow Dry": "KB02-014",
    "Creambath Anak (2-7 tahun)": "KB02-016",
    "Poni": "KB02-017",
    "Bleaching Rambut": "KB02-018",
    "Coloring / Cat Rambut Warna": "KB02-021",
    "Lulur (Body Scrub)": "KB03-021",
    "Full Body Massage": "KB03-022",
    "Manicure + Massage Jari + Vitamin Kuku": "KB03-025",
    "Pedicure + Spa Kaki + Vitamin Kuku": "KB03-026",
    "Ratus V": "KB03-027",
    "Makeup Simple/Wisuda, Mulai dari": "KB03-028",
    "Kerik Badan": "KB03-029",
    "Bleaching Full Body": "KB03-030",
    "Pijat Tangan": "KB03-031",
    "Body Steam/Sauna (+ Rempah 10k)": "KB03-032",
    "Menyewakan Baju Kartinian, Mulai Dari": "KB03-033",
    "Massage Kaki": "KB03-034",
    "Massage Punggung": "KB03-035",
    "Lashlift Tint": "KB03-036",
    "Facial Oxy Acne": "KB04-035",
    "Facial IPL Acne": "KB04-036",
    "Facial Detox Glow": "KB04-038",
    "Facial Oxy Glow": "KB04-040",
    "Facial Microdermabrasi": "KB04-041",
    "Facial IPL Rejuve": "KB04-042",
    "Facial CC Glow": "KB04-043",
    "Facial RF/Lifting": "KB04-044",
    "Totok Wajah + Masker Wajah": "KB04-045",
    "Facial Dermapen + Soft Peel": "KB04-046",
    "Facial Standart/HF": "KB04-048",
}
SOFT_COUTER = "KB04-049"
LAYANAN = ("KB02-0", "KB03-0", "KB04-0", "KB05-0")
# Catatan "free HF + PDT Light" dan "free Ice Tea/Hot Tea" tidak ada lagi di pricelist ini.
DIHAPUS = {"KB14-001", "KB14-002"}

KATA_KUNCI = {
    "Cat Rambut Tutup Uban": ["cat rambut", "cat uban", "tutup uban", "semir uban"],
    "Coloring / Cat Rambut Warna": ["coloring", "cat rambut warna", "cat rambut", "warna rambut", "semir"],
    "Smoothing": ["smoothing", "smooting", "pelurusan rambut"],
    "Massage Kaki": ["massage kaki", "pijat kaki"],
    "Massage Punggung": ["massage punggung", "pijat punggung"],
    "Pijat Tangan": ["pijat tangan", "massage tangan"],
    "Lashlift Tint": ["lashlift", "lash lift", "lashlift tint", "bulu mata"],
    "Bleaching Tangan & Kaki": ["bleaching tangan", "bleaching kaki", "bleaching tangan dan kaki"],
    "Bleaching Full Body": ["bleaching badan", "bleaching full body", "bleaching seluruh badan"],
    "Facial IPL Acne": ["facial ipl acne", "facial laser ipl acne", "laser acne"],
    "Facial Standart/HF": ["facial standart", "facial standar", "facial biasa", "facial hf"],
    "Totok Wajah + Masker Wajah": ["totok wajah", "totok aura", "masker wajah", "totok masker"],
}
# Dikutip dari pricelist. Manfaat disampaikan sebagai keterangan salon, bukan janji hasil.
KETERANGAN = {
    "Pijat Tangan": "Pijat Tangan adalah tambahan untuk Hair Spa A atau Creambath A.",
    "Body Steam/Sauna (+ Rempah 10k)": "Tambahan rempah Rp10.000.",
    "Facial Standart/HF": "Terdiri dari 10 langkah: cleansing, massage wajah, facial wash, scrub, steam, uap wajah, ekstraksi komedo, HF (High Frequency), masker, Omega Light, dan sunscreen.",
    "Facial Oxy Glow": "Terdiri dari 13 langkah. Menurut daftar harga, cocok untuk semua jenis kulit serta membantu membersihkan wajah dari kotoran, minyak, dan sel kulit mati, menenangkan kulit, dan menjaga kelembapan.",
    "Facial Oxy Acne": "Terdiri dari 13 langkah. Menurut daftar harga, membantu membersihkan wajah dari kotoran, minyak, dan sel kulit mati, menenangkan kulit, dan menjaga kelembapan.",
    "Facial Detox Glow": "Terdiri dari 13 langkah. Menurut daftar harga, membantu membersihkan pori-pori, mengurangi kusam, dan mengontrol minyak berlebih.",
    "Facial Microdermabrasi": "Terdiri dari 13 langkah. Menurut daftar harga, membantu mengangkat sel kulit mati di lapisan terluar supaya wajah tampak lebih cerah, halus, dan merata.",
    "Facial IPL Rejuve": "Terdiri dari 13 langkah. Menurut daftar harga, membantu mencerahkan dan meremajakan kulit serta mengatasi kemerahan.",
    "Facial IPL Acne": "Terdiri dari 13 langkah. Menurut daftar harga, membantu mencerahkan kulit, mengatasi kemerahan, dan membantu masalah jerawat.",
    "Facial RF/Lifting": "Terdiri dari 13 langkah. Menurut daftar harga, membantu mengencangkan wajah, merangsang kolagen, serta menyamarkan kerutan dan garis halus.",
    "Totok Wajah + Masker Wajah": "Totok wajah sudah termasuk masker wajah gratis. Menurut daftar harga, membantu melancarkan sirkulasi darah dan membuat wajah lebih rileks.",
    "Facial Dermapen + Soft Peel": "Memakai DNA Salmon / Steam Rejuve All. Menurut daftar harga, membantu penyerapan serum, mencerahkan wajah, dan meningkatkan kelembapan.",
    "Facial CC Glow": "Menurut daftar harga, membantu meratakan warna kulit secara instan dan menyamarkan noda atau bekas jerawat. Sebaiknya tidak mencuci muka minimal 4 jam setelah treatment.",
}
ISI_PENDEK = {
    "Gunting Cuci Blow Dry": "Cuci + Gunting + Blow Dry",
    "Lulur (Body Scrub)": "Lulur",
    "Body Steam/Sauna (+ Rempah 10k)": "Sauna Rempah",
    "Hair Mask Natural Non Pijat": "Hair Mask Natural (S/M)",
    "Creambath B": "Creambath B (S/M)",
    "Hair Spa B": "Hair Spa B (S/M)",
    "Catok + Vitamin": "Catok + Vitamin (M/L)",
    "Totok Wajah + Masker Wajah": "Totok Wajah + Masker Wajah",
    "Manicure + Massage Jari + Vitamin Kuku": "Manicure",
    "Gunting rambut": "Gunting Rambut",
}
ISI_KHUSUS = {
    "Paket Hair 1": "Cuci + Gunting + Hair Tonic + Hair Serum + Blow Dry + Catok (M/L)",
    "Paket Hair 2": "Cuci + Hair Tonic + Hair Serum + Blow Dry + Catok (M/L)",
    "Paket Melati 3": "Full Body Massage + Lulur + Ratus V + Hair Spa B (S/M) + Facial + Manicure",
}
DURASI = {"Paket Melati 1": "3,5", "Paket Melati 2": "4,5", "Paket Melati 3": "4,5"}
UKURAN_DI_LUAR = "Ukuran rambut di luar paket dikenakan biaya tambahan sesuai ukuran rambut."

# Panduan yang menyebut menu lama: (kode, teks lama, teks baru).
PANDUAN = [
    ("KB10-003", "tersedia layanan blow atau curly/blow tarik sesuai katalog", "tersedia layanan Cuci Blow Dry atau Catok + Vitamin sesuai katalog"),
    ("KB10-004", "Creambath, Hair Spa, dan cuci rambut", "Creambath, Hair Spa, dan Cuci Blow Dry"),
    ("KB10-007", "menyediakan Cat Rambut dan Bleaching Rambut", "menyediakan Coloring / Cat Rambut Warna, Cat Rambut Tutup Uban, dan Bleaching Rambut"),
    ("KB11-001", "pilihan Facial Acne Tea Tree Oil, Facial Oxy Acne, Facial Laser IPL Acne, dan Only Mask Acne", "pilihan Facial Oxy Acne dan Facial IPL Acne"),
    ("KB11-003", "Facial Detox Glow, Facial Oxy Glow, Facial Whitening, dan paket masker. Namun katalog belum menjelaskan manfaat hidrasi, kandungan, atau", "Facial Detox Glow, Facial Oxy Glow, dan Totok Wajah + Masker Wajah. Namun katalog belum menjelaskan kandungan atau"),
    ("KB11-005", "Facial Detox Glow, Facial Whitening, Facial Oxy Glow", "Facial Detox Glow, Facial Oxy Glow"),
    ("KB11-005", "Facial CC Glow, dan paket masker", "dan Facial CC Glow"),
    ("KB11-006", "dan Totok Aura Wajah", "dan Totok Wajah + Masker Wajah"),
    ("KB13-001", "Gunting Rambut, Cuci, Blow, Curly/Blow Tarik, Cat Rambut, Bleaching Rambut, Smoothing, Creambath, Hair Spa, Hair Mask, dan Therapy Oxygen Rambut", "Gunting Rambut, Cuci Blow Dry, Catok + Vitamin, Cat Rambut, Bleaching Rambut, Smoothing, Creambath, Hair Spa, dan Hair Mask"),
    ("KB13-003", "menyediakan layanan Cat Rambut dan Bleaching Rambut", "menyediakan layanan Coloring / Cat Rambut Warna, Cat Rambut Tutup Uban, dan Bleaching Rambut"),
    ("KB13-004", "dalam rentang Rp295.000–Rp395.000 dan nama layanan mencantumkan keterangan Offer Tebal, Panjang +100", "dalam rentang Rp300.000–Rp600.000 untuk ukuran rambut S sampai L"),
    ("KB13-005", "mencakup Facial Acne Tea Tree Oil, Facial Oxy Acne, Facial Laser IPL Acne, dan Only Mask Acne", "mencakup Facial Oxy Acne dan Facial IPL Acne"),
    ("KB13-005", "mencakup Facial Detox Glow, Facial Whitening, Facial Oxy Glow", "mencakup Facial Standart/HF, Facial Detox Glow, Facial Oxy Glow"),
    ("KB13-005", "Paket Masker + Totok Aura Wajah, Facial Dermapen + Soft Peel, dan Totok Aura Wajah", "Totok Wajah + Masker Wajah, dan Facial Dermapen + Soft Peel"),
    ("KB13-005", "Katalog belum menjelaskan rincian prosedur, kandungan, manfaat spesifik, dan kecocokan", "Untuk yang baru pertama kali, Facial Standart/HF adalah pilihan dasarnya. Katalog belum menjelaskan kandungan dan kecocokan"),
    ("KB13-006", "perbedaan Facial Acne Tea Tree Oil, Facial Oxy Acne, Facial Laser IPL Acne, dan Only Mask Acne, jelaskan bahwa keempatnya", "perbedaan Facial Oxy Acne dan Facial IPL Acne, jelaskan bahwa keduanya"),
    ("KB13-006", "bahan, alat, tahapan, durasi, manfaat, atau", "bahan, alat, durasi, atau"),
    ("KB13-007", "Facial Laser IPL Acne", "Facial IPL Acne"),
    ("KB13-008", "Kerik Badan, Bleaching Tangan & Kaki, Bleaching Full Body", "Kerik Badan, Bleaching Full Body"),
    ("KB13-008", "Full Body Massage, Masker Badan, Kerik Badan, Bleaching Badan, Pijat Tangan", "Full Body Massage, Massage Kaki, Massage Punggung, Pijat Tangan, Kerik Badan, Bleaching Full Body, Lashlift Tint"),
    ("KB13-008", "Paket Manicure + Pedicure + Vit, Manicure", "Manicure"),
    ("KB13-014", "kriteria harga bertingkat/rentang; arti teknis HF dan PDT Light; cakupan dan ketentuan minuman gratis; ", "harga pasti untuk menu dengan rentang; biaya tambahan ukuran rambut di luar paket; harga Soft Couter; "),
    ("KB13-014", "Isi dan harga enam Paket Hemat Shafwah kini sudah tercantum berdasarkan foto New Price List yang dibagikan pengguna.", "Isi dan harga Paket Hair, Paket Rileks, Paket Facial Shafwah, dan Paket Melati sudah tercantum di pricelist."),
]
KUNCI_PANDUAN = {
    "KB13-006": ["beda facial acne", "facial oxy acne atau ipl acne", "facial laser acne atau biasa", "facial untuk jerawat mana"],
}


def rupiah(value: int) -> str:
    return f"Rp{value:,}".replace(",", ".")


def harga(menu: dict) -> str:
    if menu.get("label"):
        return ", ".join(f"{rupiah(h)} ({u})" for h, u in zip(menu["harga"], menu["label"]))
    if menu["jenis"] == "Range":
        return f"{rupiah(menu['harga'][0])}–{rupiah(menu['harga'][1])}"
    prefix = "mulai dari " if mulai_dari(menu) else ""
    return prefix + rupiah(menu["harga"][0])


def mulai_dari(menu: dict) -> bool:
    return menu["nama"].lower().endswith("mulai dari")


def judul(menu: dict) -> str:
    return menu["nama"].rsplit(",", 1)[0] if mulai_dari(menu) else menu["nama"]


def gabung(items: list[str]) -> str:
    return ", ".join(items[:-1]) + f", dan {items[-1]}" if len(items) > 2 else " dan ".join(items)


def potongan(kode: str, nama: str, isi: str, low, high, kunci: list[str], lama: dict | None) -> dict:
    return {
        **(lama or {}),
        "chunk_id": kode,
        "topik": kode[:4].replace("KB", "KB-"),
        "judul": nama,
        "isi": isi,
        "harga_min": low,
        "harga_max": high,
        "kata_kunci": list(dict.fromkeys(kunci)),
        "sumber": SUMBER,
        "status": "VERIFIED",
        "diperbarui": TANGGAL,
        "aktif": True,
        "catatan_status": "Nama dan harga mengikuti pricelist Owner, sama dengan aplikasi Kasir.",
    }


def chunk_menu(menu: dict, lama: dict | None) -> dict:
    nama, kategori = judul(menu), menu["kategori"]
    isi = f"{nama} adalah layanan kategori {kategori} di Salon Shafwah. Harga: {harga(menu)}."
    if menu.get("label"):
        isi += " Harga mengikuti ukuran rambut: S (sampai bahu), M (lewat bahu), L (sepunggung), XL (sepinggang)."
    elif menu["jenis"] == "Range":
        isi += " Harga akhir tergantung panjang dan kondisi rambut, jadi konsultasikan dulu dengan stylist."
    if menu["nama"] in KETERANGAN:
        isi += f" {KETERANGAN[menu['nama']]}"
    # Judul yang berganti arti (mis. Cat Rambut -> Cat Rambut Tutup Uban) tidak memakai kata kunci lama.
    lama_kunci = lama["kata_kunci"] if lama and lama["judul"] == nama else []
    kunci = [nama.lower(), *KATA_KUNCI.get(menu["nama"], []), *lama_kunci, kategori.lower()]
    high = None if mulai_dari(menu) else max(menu["harga"])
    return potongan(ID_MENU[menu["nama"]], nama, isi, min(menu["harga"]), high, kunci, lama)


def isi_paket(paket: dict) -> str:
    return ISI_KHUSUS.get(paket["nama"]) or " + ".join(ISI_PENDEK.get(i, i) for i in paket["isi"])


def chunk_paket(nomor: int, paket: dict) -> dict:
    nama, isi = paket["nama"], isi_paket(paket)
    teks = f"{nama} adalah paket Salon Shafwah seharga {rupiah(paket['harga'])}. Isi paket: {isi}."
    if nama in DURASI:
        teks += f" Daftar harga mencantumkan durasi sekitar {DURASI[nama]} jam. Paket ini termasuk Paket Pra Nikah."
    if "(" in isi:
        teks += f" Daftar harga juga mencantumkan: {UKURAN_DI_LUAR}"
    kunci = [nama.lower(), "paket", "bundling"]
    if "Melati" in nama:
        kunci += ["paket pra nikah", "paket pranikah", "paket pengantin", "calon pengantin"]
    return potongan(f"KB05-{nomor:03d}", nama, teks, paket["harga"], paket["harga"], kunci, None)


def ringkasan(kb: dict, kode: str, kategori: str, menus: list[dict], tambahan: str = "") -> None:
    daftar = [f"{judul(m)} ({harga(m)})" for m in menus if m["kategori"] == kategori]
    angka = [h for m in menus if m["kategori"] == kategori for h in m["harga"]]
    lama = kb[kode]
    isi = f"{kategori} di Salon Shafwah meliputi {gabung(daftar)}.{tambahan}"
    kb[kode] = potongan(kode, lama["judul"], isi, min(angka), max(angka), lama["kata_kunci"], lama)


def main() -> None:
    pricelist = json.loads((DATA / "pricelist-2027.json").read_text(encoding="utf-8"))
    dokumen = json.loads(KB_PATH.read_text(encoding="utf-8"))
    lama = {c["chunk_id"]: c for c in dokumen["chunks"]}
    menus = pricelist["menu"]
    if {m["nama"] for m in menus} != set(ID_MENU):
        raise SystemExit("Menu di pricelist tidak sama dengan ID_MENU. Lengkapi pemetaannya dulu.")

    kb = {k: c for k, c in lama.items() if not k.startswith(LAYANAN) and k not in DIHAPUS}
    for menu in menus:
        chunk = chunk_menu(menu, lama.get(ID_MENU[menu["nama"]]))
        kb[chunk["chunk_id"]] = chunk
    kb[SOFT_COUTER] = potongan(
        SOFT_COUTER, "Soft Couter",
        "Soft Couter adalah layanan di Salon Shafwah untuk skin tag atau pertitik. Harganya belum tercantum di daftar harga, jadi perlu ditanyakan ke staf salon.",
        None, None, ["soft couter", "cauter", "kauter", "skin tag", "tahi lalat", "kutil"], None,
    )
    for nomor, paket in enumerate(pricelist["paket"], 1):
        chunk = chunk_paket(nomor, paket)
        kb[chunk["chunk_id"]] = chunk

    ringkasan(kb, "KB02-C1", "Perawatan Rambut", menus, " Ukuran rambut: S sampai bahu, M lewat bahu, L sepunggung, XL sepinggang.")
    ringkasan(kb, "KB03-C2", "Perawatan Badan", menus)
    ringkasan(kb, "KB04-C3", "Perawatan Facial Acne", menus)
    ringkasan(kb, "KB04-C4", "Perawatan Facial Brightening & Anti Aging", menus)

    for kode, dari, menjadi in PANDUAN:
        chunk = kb[kode]
        if dari not in chunk["isi"]:
            if menjadi in chunk["isi"]:  # sudah diganti pada penjalanan sebelumnya
                continue
            raise SystemExit(f"{kode}: kalimat lama tidak ditemukan: {dari}")
        kb[kode] = {**chunk, "isi": chunk["isi"].replace(dari, menjadi), "diperbarui": TANGGAL}
    for kode, kunci in KUNCI_PANDUAN.items():
        kb[kode]["kata_kunci"] = kunci
    daftar_paket = "; ".join(f"{p['nama']} {rupiah(p['harga'])} ({isi_paket(p)})" for p in pricelist["paket"])
    kb["KB13-010"] = potongan(
        "KB13-010", "FAQ paket Shafwah",
        f"Paket di Salon Shafwah: {daftar_paket}. Paket Melati adalah Paket Pra Nikah. {UKURAN_DI_LUAR} "
        "Paket Shafwah 1–6 dari daftar harga lama sudah tidak berlaku. Jangan menebak ketentuan perubahan isi paket; konfirmasi kepada staf salon.",
        None, None,
        ["paket salon", "paket shafwah", "isi paket", "paket rileks", "paket hair", "paket melati", "paket pra nikah", "beda paket salon"],
        kb["KB13-010"],
    )

    urutan = {kode: i for i, kode in enumerate(lama)}
    chunks = sorted(kb.values(), key=lambda c: (c["chunk_id"][:4], urutan.get(c["chunk_id"], 999), c["chunk_id"]))
    dokumen.update(
        versi="2.0", dibuat=TANGGAL, jumlah_chunk=len(chunks), chunks=chunks,
        catatan="Versi 2.0: seluruh harga, menu, dan paket mengikuti pricelist Desember 2026 - Desember 2027. "
                "Bagian layanan ditulis oleh scripts/perbarui_kb_pricelist.py, jadi ubah harga di data/pricelist-2027.json.",
    )
    KB_PATH.write_text(json.dumps(dokumen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(chunks)} potongan ditulis ke {KB_PATH.name}.")


if __name__ == "__main__":
    main()
