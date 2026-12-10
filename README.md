# RAG Chatbot Salon Muslimah Shafwah

Sistem chatbot berbasis **Retrieval-Augmented Generation (RAG)** yang dikembangkan untuk membantu pelanggan memperoleh informasi mengenai layanan Salon Muslimah Shafwah.

Chatbot menggunakan Knowledge Base sebagai sumber informasi utama dan DeepSeek melalui CosmosIn API sebagai Large Language Model (LLM) untuk menghasilkan jawaban berdasarkan konteks informasi yang ditemukan.

## 1. Fitur Utama

- **Knowledge Base:** Menyimpan informasi layanan dan operasional Salon Muslimah Shafwah.
- **Hybrid Retrieval:** Menggabungkan pencarian semantik dan pencarian berdasarkan kata kunci.
- **Vector Database:** Menggunakan ChromaDB untuk menyimpan dan mencari representasi embedding.
- **LLM Integration:** Menggunakan DeepSeek API melalui CosmosIn.
- **Context-based Response:** Menghasilkan jawaban berdasarkan informasi yang ditemukan dari Knowledge Base.
- **Topic Restriction:** Membatasi percakapan agar tetap berfokus pada layanan salon.
- **WhatsApp Integration:** Mendukung pemberian tautan WhatsApp untuk menghubungi admin salon.
- **API Authorization:** Menggunakan Bearer Token untuk melindungi endpoint tertentu.

## 2. Teknologi yang Digunakan

| Teknologi | Fungsi |
|---|---|
| Python | Bahasa pemrograman |
| FastAPI | Framework REST API |
| ChromaDB | Vector database |
| Sentence Transformers | Embedding teks |
| DeepSeek | Large Language Model |
| CosmosIn API | Provider layanan LLM |
| HTTPX | HTTP client untuk komunikasi API |
| Pydantic | Validasi request dan response |
| Uvicorn | ASGI server |
| Python-dotenv | Pengelolaan environment variable |

## 3. Arsitektur Sistem

Alur kerja sistem:

1. Pengguna mengirim pertanyaan melalui antarmuka chatbot.
2. Backend meneruskan pertanyaan ke API RAG.
3. Sistem memvalidasi pertanyaan dan mengenali FAQ, permintaan reservasi, serta pertanyaan harga yang bisa dijawab langsung dari dokumen terverifikasi.
4. Untuk pertanyaan lain, retriever memilih panduan atau data layanan yang relevan. Pencarian hybrid menggabungkan hasil semantik dan kata kunci, lalu mengurutkannya berdasarkan relevansi.
5. DeepSeek menyusun jawaban dari konteks yang ditemukan bila diperlukan.
6. API mengembalikan jawaban dan referensi sumber ke backend untuk ditampilkan di frontend.

## 4. Struktur Project

Struktur utama project:

```text
rag-salon-shafwah/
│
├── data/
│   ├── chroma_db/
│   ├── processed/
│   ├── kb_publik.json
│   └── kb_publik1.json
│
├── src/
│   ├── chat_service.py
│   ├── retriever.py
│   ├── embedding.py
│   ├── llm_client.py
│   ├── preprocess.py
│   └── vector_store.py
├── scripts/
│   ├── benchmark_latency.py
│   ├── check_chat_scenarios.py
│   ├── check_database.py
│   ├── check_packages.py
│   ├── debug_chroma.py
│   └── legacy_retriever.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Keterangan:

- `data/`: Menyimpan Knowledge Base, hasil preprocessing, dan database ChromaDB.
- `data/chroma_db/`: Menyimpan database vektor.
- `data/processed/`: Menyimpan hasil pengolahan data.
- `src/chat_service.py`: Mengelola logika percakapan chatbot.
- `src/retriever.py`: Mengelola proses pencarian informasi dari Knowledge Base.
- `src/llm_client.py`: Mengelola komunikasi dengan layanan LLM.
- `src/embedding.py`, `src/preprocess.py`, dan `src/vector_store.py`: Memuat model embedding, memproses data sumber, dan menyinkronkan ChromaDB.
- `scripts/`: Alat benchmark dan diagnosis. `legacy_retriever.py` menyimpan versi retriever sebelumnya untuk perbandingan manual.
- `app.py`: Menyediakan endpoint API menggunakan FastAPI.
- `requirements.txt`: Daftar dependensi Python.
- `.env.example`: Contoh konfigurasi environment.
- `.gitignore`: Mengatur file dan folder yang tidak disertakan dalam version control.

Catatan: Struktur di atas merupakan struktur utama. Sesuaikan kembali apabila terdapat modul tambahan pada versi project yang digunakan.

## 5. Persyaratan Sistem

Sebelum menjalankan aplikasi, pastikan perangkat memiliki:

- Python yang kompatibel dengan dependensi project.
- Koneksi internet.
- API Key CosmosIn untuk mengakses DeepSeek.
- Ruang penyimpanan yang cukup.
- Sistem operasi Windows atau Linux yang mendukung Python.

## 6. Instalasi

### 6.1 Menyiapkan Project

Clone repository atau ekstrak file project ke direktori yang diinginkan.

Masuk ke direktori project:

```powershell
cd rag-salon-shafwah
```

### 6.2 Membuat Virtual Environment

Buat virtual environment:

```powershell
python -m venv .venv
```

Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Untuk Linux:

```bash
source .venv/bin/activate
```

### 6.3 Instalasi Dependensi

Jalankan:

```bash
pip install -r requirements.txt
```

Tunggu hingga seluruh dependensi berhasil diinstal.

## 7. Konfigurasi Environment

Buat file `.env` berdasarkan `.env.example`.

Contoh konfigurasi:

```env
KB_INPUT=data/kb_publik.json
KB_OUTPUT=data/processed/kb_chunks.json
CHROMA_PATH=data/chroma_db
CHROMA_COLLECTION=kb_publik

LLM_API_KEY=ISI_API_KEY
LLM_BASE_URL=https://api.cosmosin.io/v1
LLM_MODEL=deepseek-v4-flash
LLM_TEMPERATURE=0.3
LLM_MAX_TOKENS=800
LLM_TIMEOUT=60
CHAT_RESPONSE_TIMEOUT=15

SALON_WHATSAPP=6289618608821

API_ACCESS_TOKEN=ISI_TOKEN_API
ADMIN_API_TOKEN=ISI_TOKEN_ADMIN
```

Keterangan:

| Variabel | Fungsi |
|---|---|
| `KB_INPUT` | Lokasi file Knowledge Base |
| `KB_OUTPUT` | Lokasi hasil preprocessing |
| `CHROMA_PATH` | Lokasi penyimpanan ChromaDB |
| `CHROMA_COLLECTION` | Nama collection ChromaDB |
| `LLM_API_KEY` | API Key CosmosIn |
| `LLM_BASE_URL` | Base URL provider LLM |
| `LLM_MODEL` | Model LLM yang digunakan |
| `LLM_TEMPERATURE` | Pengaturan variasi jawaban |
| `LLM_MAX_TOKENS` | Batas token generasi jawaban |
| `LLM_TIMEOUT` | Batas waktu request LLM |
| `CHAT_RESPONSE_TIMEOUT` | Batas tunggu API chat, termasuk retrieval dan LLM |
| `SALON_WHATSAPP` | Nomor WhatsApp admin salon |
| `API_ACCESS_TOKEN` | Token akses endpoint chat |
| `ADMIN_API_TOKEN` | Token akses endpoint pengujian retrieval |

**Penting:**
- Gunakan API Key dan token yang valid.
- Jangan membagikan file `.env` kepada pihak yang tidak berwenang.
- Jangan memasukkan `.env` ke repository Git.
- Gunakan token baru khusus untuk lingkungan server.

## 8. Menjalankan Aplikasi

Setelah konfigurasi selesai, siapkan indeks ChromaDB dari knowledge base:

```bash
python src/preprocess.py
python src/vector_store.py
```

Jalankan aplikasi menggunakan Uvicorn:

```bash
python -m uvicorn app:app --reload
```

Jika aplikasi berhasil berjalan, akses:

| Layanan | URL |
|---|---|
| API | http://127.0.0.1:8000 |
| Swagger UI | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/api/health |

Opsi `--reload` digunakan untuk pengembangan lokal.

Untuk deployment, jalankan aplikasi tanpa `--reload` dan gunakan pengelolaan proses server yang sesuai.

Worker API memanaskan retrieval semantik di latar belakang saat startup, sehingga endpoint bisa menerima request saat embedding masih dimuat. Gunakan `RAG_WARMUP=false` untuk melewatinya saat pengembangan. Setelah ChromaDB dan model embedding sudah disiapkan di cache akun yang menjalankan server, set `EMBEDDING_LOCAL_FILES_ONLY=true` dan `HF_HUB_OFFLINE=1` agar pemuatan model tetap lokal. Lakukan pemanasan sekali lagi setelah mengganti model.

FAQ menggunakan dokumen ChromaDB yang aktif, berstatus `VERIFIED`, dan layak ditampilkan kepada pelanggan. Contohnya meliputi jam buka, kontak, metode pembayaran, dan cara reservasi.

Untuk variasi pertanyaan kedatangan seperti “bisa langsung datang atau harus reservasi dulu?” dan “kalau belum booking boleh mampir?”, chatbot menjelaskan bahwa knowledge base mengizinkan walk-in dan reservasi bersifat opsional. Jika pelanggan menanyakan slot tertentu, chatbot mengarahkan pelanggan ke WhatsApp agar admin mengonfirmasi ketersediaannya. Permintaan booking yang dikenali oleh API dapat menampilkan formulir.

Konsultasi rambut bergelombang, tebal, atau tipis memakai panduan konsultasi yang relevan. Untuk rambut tipis, chatbot dapat menanyakan apakah rambut sudah tipis sejak dulu atau baru menipis. Jika model gagal atau menolak dan panduan yang diperlukan tersedia, chatbot dapat memberikan pertanyaan klarifikasi yang sesuai. Pencarian hybrid tetap menggunakan hasil kata kunci jika pencarian semantik mengalami error.

`/api/health` melaporkan bahwa proses API merespons. Status indeks, pemuatan model embedding, dan koneksi ke provider LLM perlu dicek terpisah.

## 9. API Endpoint

| Method | Endpoint | Keterangan | Authorization |
|---|---|---|---|
| GET | `/` | Informasi aplikasi | Tidak |
| GET | `/api/health` | Memeriksa status API | Tidak |
| POST | `/api/chat` | Mengirim pertanyaan chatbot | API Token |
| POST | `/api/test-retrieval` | Menguji retrieval | Admin Token |

### 9.1 Chat Endpoint

**Method:** POST

**URL:** `/api/chat`

Request body:

```json
{
  "message": "Apa saja layanan facial di Salon Shafwah?"
}
```

Contoh response:

```json
{
  "answer": "Salon Muslimah Shafwah menyediakan ...",
  "sources": [],
  "has_context": true
}
```

Keterangan response:

- `answer`: Jawaban yang dihasilkan chatbot.
- `sources`: Daftar referensi Knowledge Base.
- `has_context`: Indikator ketersediaan konteks retrieval.

#### Form reservasi untuk frontend

Untuk permintaan seperti “mau reservasi” atau “aku mau booking facial”, respons juga memuat `action`:

```json
{
  "type": "reservation_form",
  "title": "Reservasi Salon Shafwah",
  "fields": [
    {"name": "customer_name", "label": "Nama", "input_type": "text", "required": true},
    {"name": "phone", "label": "Nomor WhatsApp", "input_type": "tel", "required": true},
    {"name": "treatment", "label": "Layanan atau treatment", "input_type": "text", "required": true},
    {"name": "visit_date", "label": "Tanggal kunjungan", "input_type": "date", "required": true}
  ],
  "submit_label": "Lanjut ke WhatsApp",
  "whatsapp_url": "https://wa.me/6289618608821"
}
```

Frontend bisa merender form dari `action.fields` ketika `action.type` bernilai `reservation_form`. Setelah pelanggan menekan tombol, susun isian sebagai pesan dan buka `action.whatsapp_url` dengan parameter `text` yang di-URL-encode. Pelanggan mengirim pesan melalui WhatsApp dan admin mengonfirmasi jadwal. API chat tidak menerima atau menyimpan isian form. Respons chat biasa tidak memuat `action`.

### 9.2 Authorization

API menggunakan metode Bearer Token.

Contoh header:

```http
Authorization: Bearer TOKEN_ANDA
Content-Type: application/json
```

Penggunaan token:

- `API_ACCESS_TOKEN` untuk endpoint `/api/chat`.
- `ADMIN_API_TOKEN` untuk endpoint `/api/test-retrieval`.

Token rahasia tidak boleh ditanam langsung di Frontend atau kode JavaScript yang dikirim ke browser. Backend harus menangani komunikasi terautentikasi dengan API RAG.

### 9.3 HTTP Status

| Status | Keterangan |
|---|---|
| 200 | Request berhasil |
| 400 | Request tidak valid |
| 401 | Authorization tidak valid |
| 500 | Kesalahan internal server |

Jika panggilan LLM gagal atau timeout, `/api/chat` mengembalikan HTTP 200 dengan jawaban cadangan. Bila konteks yang dibutuhkan tersedia, chatbot dapat memberi fakta terverifikasi atau melanjutkan konsultasi dengan pertanyaan klarifikasi. Saat batas waktu keseluruhan request terlampaui, API mengarahkan pelanggan ke admin. Penyebab kegagalan dicatat di log server.

## 10. Deployment

Aplikasi direncanakan untuk dijalankan pada komputer milik ketua tim yang berfungsi sebagai server RAG.

Tahapan deployment:

1. Memindahkan source code project ke komputer server.
2. Memastikan folder `data/` tersedia.
3. Menginstal Python dan dependensi.
4. Membuat virtual environment.
5. Membuat file `.env` khusus server.
6. Memastikan API Key CosmosIn dapat digunakan.
7. Menjalankan FastAPI.
8. Menguji endpoint API.
9. Menghubungkan API RAG dengan Backend.

Untuk akses dari komputer lain dalam jaringan lokal, aplikasi dapat dijalankan menggunakan:

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Penggunaan alamat `0.0.0.0` perlu disertai pengaturan firewall dan pembatasan akses jaringan.

Untuk akses melalui internet, diperlukan konfigurasi HTTPS, reverse proxy atau tunnel, serta mekanisme keamanan tambahan.

## 11. Integrasi dengan Backend dan Frontend

### Backend

Backend bertugas menghubungkan aplikasi utama dengan API RAG.

Informasi integrasi:

- Base URL API RAG.
- Endpoint `/api/chat`.
- Format request dan response.
- Bearer Token.
- Penanganan error.
- Pengelolaan komunikasi antarserver.

### Frontend

Frontend bertugas menyediakan tampilan chatbot kepada pelanggan.

Informasi integrasi:

- Mengirim pesan pengguna melalui Backend.
- Menerima dan menampilkan field `answer`.
- Menampilkan referensi dari `sources` apabila diperlukan.
- Mengelola loading dan error.
- Menampilkan tautan WhatsApp apabila tersedia.

## 12. Catatan Keamanan

- Simpan API Key dan token pada environment variable.
- Jangan menyertakan `.env` dalam file ZIP atau repository.
- Jangan menampilkan token rahasia di Frontend.
- Batasi akses endpoint pengujian retrieval.
- Gunakan HTTPS untuk komunikasi melalui internet.
- Terapkan rate limiting untuk mengendalikan penggunaan API.
- Batasi akses jaringan komputer server.

## 13. Pengujian Awal

Hasil pengujian awal pengembangan:

| Pengujian | Hasil |
|---|---|
| Knowledge Base Retrieval | Berhasil |
| Hybrid Retrieval | Berhasil diuji |
| Integrasi DeepSeek API | Berhasil diuji |
| Pembatasan konteks chatbot | Berhasil diuji |
| Authorization tanpa token | HTTP 401 |
| Waktu retrieval | Di bawah 3 detik |
| Waktu respons chatbot | Sekitar 5–15 detik |

Hasil waktu pengujian dapat berubah sesuai kondisi jaringan, provider LLM, ukuran konteks, dan beban server.

Pengujian ulang tetap diperlukan setelah deployment.

Untuk memeriksa 55 skenario pelanggan lewat API lokal, jalankan `python scripts/check_chat_scenarios.py`. Tes memakai ChromaDB yang dikonfigurasi di proyek dan menyimulasikan respons DeepSeek. Cakupannya meliputi FAQ, perhitungan budget, pembatasan topik, konsultasi tipe rambut dan fallback-nya, variasi pertanyaan walk-in dan slot, serta aksi formulir booking.

Variasi kalimat di luar skenario tersebut masih bisa terlewat, terutama permintaan ubah jadwal, booking dengan tanggal atau layanan tertentu, dan pesan yang menggabungkan beberapa pertanyaan. Data publik juga masih perlu diselaraskan untuk rentang harga smoothing, sementara sumber kebijakan walk-in dan saluran reservasi mencantumkan kebutuhan konfirmasi dari pihak salon.

Jika katalog berubah, jalankan `python src/preprocess.py`, lalu `python src/vector_store.py` untuk menyinkronkan dokumen dan metadata harga sebelum menjalankan API.

Jalankan benchmark dari direktori proyek untuk membandingkan waktu panggilan LLM langsung, retrieval pertama dan berikutnya, serta panggilan LLM dengan prompt RAG.

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_latency.py "Berapa harga smoothing rambut?"
```

## 14. Pengembangan Selanjutnya

Beberapa pengembangan yang dapat dilakukan:

- Pengujian kualitas jawaban chatbot secara menyeluruh.
- Pengukuran performa pada komputer server.
- Implementasi rate limiting.
- Pengujian beberapa pengguna secara bersamaan.
- Penyempurnaan fallback ketika layanan LLM mengalami gangguan.
- Integrasi penuh dengan Backend dan Frontend.
- Monitoring dan logging aplikasi.

---

**Project:** RAG Chatbot Salon Muslimah Shafwah  
**Framework API:** FastAPI  
**LLM Utama:** DeepSeek melalui CosmosIn API  
**Vector Database:** ChromaDB  
**Status:** Pengembangan dan persiapan integrasi serta deployment.
