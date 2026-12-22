# Terjemah E-Book Universal (EN -> ID)

Alat baris perintah (CLI) untuk menerjemahkan e-book dan dokumen ilmiah (**PDF, EPUB, DOCX, ODT, RTF, FB2, MOBI, XPS, CBZ, TXT**) dari Bahasa Inggris ke Bahasa Indonesia dengan hasil akhir berupa 1 file PDF (`<nama_buku> - ID_Rapi.pdf`).

## Fitur Utama

1. **Pra-Analisis DNA Buku (2-Pass Profiling)**
   - Memindai statistik font di seluruh buku untuk membedakan teks prosa vs notasi/rumus/kode.
   - Mendeteksi disiplin ilmu secara otomatis (Matematika, Fisika/Teknik, Kimia, Biologi/Kedokteran, Ekonomi/Keuangan, Hukum/Filsafat/Sejarah, Pemrograman/IT, atau Umum).
   - Menjaga halaman Daftar Pustaka (*Bibliography/References*) tetap utuh.
2. **AI Visual Layout Detector (Opsional)**
   - Menggunakan DocLayout-YOLO ONNX (jika model tersedia) untuk mendeteksi `isolate_formula`, `figure`, `table`, header/footer, dan tata letak multi-kolom.
3. **Perlindungan Rumus & Kode**
   - Blok persamaan matematika/fisika/kimia dan blok kode pemrograman dipertahankan di koordinat aslinya.
   - Mendukung `<sup>`, `<sub>`, serta pengunci kode/rumus inline.
4. **Multi-Engine Translation + Cache Atomic**
   - Mendukung rotasi multi-key **Gemini AI**, estafet **DeepL API**, serta cadangan **Google Translate / Lingva / MyMemory**.
   - Menyimpan progres secara *atomic* di `*- cache_terjemahan.json` agar aman jika proses dihentikan di tengah jalan.

## Struktur Proyek

```text
terjemah-pdf/
├── terjemah_pdf.py              # Entrypoint CLI (argparse)
├── terjemah_pdf_pkg/
│   ├── __init__.py
│   ├── config.py                # Konfigurasi env/.env & state runtime
│   ├── patterns.py              # Regex, kamus disiplin ilmu, & detektor kode/rumus
│   ├── text_utils.py            # Pelindung kode inline, pembersih teks, & cache atomic
│   ├── translator.py            # Klien HTTP aman & mesin Gemini/DeepL/Google/Lingva/MyMemory
│   ├── layout_pdf.py            # Font archive, VisualLayoutDetector, ekstraksi & render PDF
│   ├── epub_converter.py        # Konverter EPUB & LibreOffice headless
│   └── pipeline.py              # Orkestrasi 2-pass & penyambung kalimat lintas halaman
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE
```

## Instalasi

```bash
git clone <url-repo-anda>
cd terjemah-pdf
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Prasyarat Opsional
- **LibreOffice**: dibutuhkan hanya jika mengonversi format `.docx`, `.odt`, `.rtf`, `.doc`, dll.
- **DocLayout-YOLO ONNX**: pasang `onnxruntime`, `opencv-python-headless`, `numpy`, dan `onnx` jika ingin menggunakan deteksi tata letak visual (`--visual`).

## Konfigurasi API Key

Salin `.env.example` menjadi `.env`, lalu isi API key Anda:

```bash
cp .env.example .env
```

Atau ekspor langsung melalui environment variable:

```bash
export GEMINI_API_KEY="key_anda_1,key_anda_2"
export DEEPL_API_KEY="deepl_key_anda"
```

> **Catatan Keamanan:** Jangan pernah menuliskan API key secara langsung di dalam kode sumber atau melakukan commit file `.env`.

## Cara Penggunaan

```bash
# Menerjemahkan seluruh dokumen
python3 terjemah_pdf.py "buku.pdf"

# Menerjemahkan rentang halaman/bab tertentu (misal halaman 1 sampai 20)
python3 terjemah_pdf.py "buku.pdf" 1 20

# Opsi lanjutan
python3 terjemah_pdf.py "buku.pdf" --cepat         # Nonaktifkan AI Visual Layout
python3 terjemah_pdf.py "buku.pdf" --visual        # Paksa AI Visual Layout di semua halaman
python3 terjemah_pdf.py "buku.pdf" --deepl         # Prioritaskan DeepL sebagai mesin utama
python3 terjemah_pdf.py "buku.pdf" --gemini-only   # Hanya gunakan Gemini AI
python3 terjemah_pdf.py "buku.pdf" --reset-cache   # Ulangi dari awal tanpa cache lama
python3 terjemah_pdf.py --help                    # Lihat semua opsi CLI
```
