"""Analisis DNA buku, AI Visual Layout Detector (DocLayout-YOLO ONNX), ekstraksi blok presisi, dan penulisan PDF."""

import html as html_lib
import os
import re
import fitz

from terjemah_pdf_pkg import config
from terjemah_pdf_pkg.patterns import (
    KAMUS_BIDANG_ILMU,
    KAMUS_SEL_TABEL_CS,
    KATA_UMUM_INGGRIS,
    RE_AWAL_POIN,
    RE_PENANDA_POIN_SAJA,
    SIMBOL_MATEMATIKA_KIMIA,
    apakah_blok_kode,
    apakah_blok_rumus_sains,
    is_span_bold,
    is_span_italic,
    is_span_math_font,
    is_span_monospace,
    is_span_sans,
)
from terjemah_pdf_pkg.text_utils import (
    bersihkan_simbol,
    haluskan_sapaan,
    lindungi_kode_inline,
    pecah_kalimat_cerdas,
    perlu_diterjemahkan,
    pulihkan_kode_inline,
    simpan_cache,
)
from terjemah_pdf_pkg.translator import terjemahkan_daftar_item

def bangun_font_archive():
    """Bangun fitz.Archive dan CSS @font-face dari font sistem Linux agar tampilan mirip cetakan penerbit."""
    dirs = list(config.FONT_DIRS)
    dirs_ada = [d for d in dirs if os.path.isdir(d)]
    if not dirs_ada:
        return None, ""
    try:
        arch = fitz.Archive(dirs_ada)
    except Exception:
        return None, ""

    css_aturan = []
    peta_font = [
        ("PubPalatino", "P052-Roman.otf", "P052-Bold.otf", "P052-Italic.otf", "P052-BoldItalic.otf"),
        ("PubCentury", "C059-Roman.otf", "C059-Bold.otf", "C059-Italic.otf", "C059-BdIta.otf"),
        ("PubBookman", "URWBookman-Light.otf", "URWBookman-Demi.otf", "URWBookman-LightItalic.otf", "URWBookman-DemiItalic.otf"),
        ("PubSerif", "LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf", "LiberationSerif-Italic.ttf", "LiberationSerif-BoldItalic.ttf"),
        ("PubSans", "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf", "LiberationSans-BoldItalic.ttf"),
        ("PubMono", "LiberationMono-Regular.ttf", "LiberationMono-Bold.ttf", "LiberationMono-Italic.ttf", "LiberationMono-BoldItalic.ttf"),
    ]
    semua_file = set()
    for d in dirs_ada:
        try:
            semua_file.update(os.listdir(d))
        except OSError:
            pass

    for nama, reg, bld, ita, bdi in peta_font:
        if reg in semua_file:
            css_aturan.append(f"@font-face {{ font-family: {nama}; src: url({reg}); }}")
        if bld in semua_file:
            css_aturan.append(f"@font-face {{ font-family: {nama}; src: url({bld}); font-weight: bold; }}")
        if ita in semua_file:
            css_aturan.append(f"@font-face {{ font-family: {nama}; src: url({ita}); font-style: italic; }}")
        if bdi in semua_file:
            css_aturan.append(f"@font-face {{ font-family: {nama}; src: url({bdi}); font-weight: bold; font-style: italic; }}")

    if "DejaVuMathTeXGyre.ttf" in semua_file:
        css_aturan.append("@font-face { font-family: PubMath; src: url(DejaVuMathTeXGyre.ttf); }")
    elif "DejaVuSerif.ttf" in semua_file:
        css_aturan.append("@font-face { font-family: PubMath; src: url(DejaVuSerif.ttf); }")

    return arch, "\n".join(css_aturan)


FONT_ARCHIVE, FONT_CSS_BASE = bangun_font_archive()


def cocokkan_keluarga_font_css(nama_font_pdf, sans_dominan):
    """Petakan nama font asli di PDF ke keluarga font sistem yang paling identik secara visual."""
    fn = (nama_font_pdf or "").lower()
    if any(k in fn for k in ("palat", "p052", "minion", "sabon", "garamond", "bembo", "caslon", "charis", "pagella", "georgia")):
        return "PubPalatino, PubSerif, PubMath, serif"
    if any(k in fn for k in ("century", "c059", "schoolbook", "schola", "computer modern", "cmr", "lmroman", "latinmodern")):
        return "PubCentury, PubSerif, PubMath, serif"
    if any(k in fn for k in ("bookman", "bonum", "antiqua")):
        return "PubBookman, PubSerif, PubMath, serif"
    if sans_dominan or any(k in fn for k in ("sans", "helv", "arial", "calibri", "myriad", "frutiger", "roboto", "inter", "lato", "futura", "gill")):
        return "PubSans, PubMath, sans-serif"
    return "PubSerif, PubMath, serif"


# AI Visual Layout Detector (DocLayout-YOLO ONNX)

class VisualLayoutDetector:
    """
    Pembungkus ringan untuk DocLayout-YOLO ONNX (CPU Ryzen 4-thread).
    Mendeteksi kotak visual: `isolate_formula`, `figure`, `table`, `abandon`, `title`, `plain text`.
    """
    def __init__(self):
        self.aktif = False
        self.sess = None
        self.names = {}
        self.stride = 32

    def muat(self):
        if self.aktif:
            return True
        model_path = next((p for p in config.DOCLAYOUT_ONNX_CANDIDATES if os.path.exists(p)), None)
        if not model_path:
            return False
        try:
            import ast, cv2, numpy as np, onnx, onnxruntime
            m = onnx.load(model_path)
            meta = {d.key: d.value for d in m.metadata_props}
            self.stride = ast.literal_eval(meta.get("stride", "32"))
            self.names = ast.literal_eval(meta.get("names", "{}"))
            so = onnxruntime.SessionOptions()
            so.intra_op_num_threads = min(4, os.cpu_count() or 4)
            so.inter_op_num_threads = 1
            so.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = onnxruntime.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
            self._cv2 = cv2
            self._np = np
            self.aktif = True
            return True
        except Exception:
            self.aktif = False
            return False

    def deteksi_halaman(self, page, conf_min=0.35):
        """Kembalikan list dict `{'label': str, 'conf': float, 'rect': fitz.Rect}` dalam koordinat PDF."""
        if not self.aktif:
            return []
        cv2 = self._cv2
        np = self._np
        pix = page.get_pixmap(dpi=120, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        orig_h, orig_w = img.shape[:2]
        imgsz = 1024
        r = min(imgsz / orig_h, imgsz / orig_w)
        rh, rw = int(round(orig_h * r)), int(round(orig_w * r))
        resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
        pad_w = (imgsz - rw) % self.stride
        pad_h = (imgsz - rh) % self.stride
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        left, right = pad_w // 2, pad_w - pad_w // 2
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        new_h, new_w = padded.shape[:2]
        inp = np.expand_dims(np.transpose(padded, (2, 0, 1)), axis=0).astype(np.float32) / 255.0
        preds = self.sess.run(None, {"images": inp})[0]
        preds = preds[preds[..., 4] >= conf_min]

        gain = min(new_h / orig_h, new_w / orig_w)
        pad_x = round((new_w - orig_w * gain) / 2 - 0.1)
        pad_y = round((new_h - orig_h * gain) / 2 - 0.1)

        sx = page.rect.width / orig_w
        sy = page.rect.height / orig_h
        hasil = []
        for row in preds:
            x0 = (row[0] - pad_x) / gain * sx
            y0 = (row[1] - pad_y) / gain * sy
            x1 = (row[2] - pad_x) / gain * sx
            y1 = (row[3] - pad_y) / gain * sy
            lbl = self.names.get(int(row[5]), "unknown")
            hasil.append({
                "label": lbl,
                "conf": float(row[4]),
                "rect": fitz.Rect(x0, y0, x1, y1) & page.rect,
            })
        return hasil


VISUAL_DETECTOR = VisualLayoutDetector()


def analisis_dna_buku_pdf(doc, mulai, selesai):
    """
    Memindai buku SEBELUM terjemahan dimulai untuk mengenali:
      1. Disiplin ilmu buku (Matematika / Fisika / Kimia / Biologi / Pemrograman / Ekonomi / Filsafat-Hukum).
      2. Font notasi/rumus/kode unik yang belum pernah terdaftar di daftar manual (berdasarkan profil statistik font).
      3. Halaman Daftar Pustaka (Bibliography / References) yang sebaiknya dijaga utuh referensinya.
      4. Apakah buku memiliki tata letak multi-kolom (2 kolom) atau banyak simbol matematika/gambar kompleks
         (untuk memutuskan apakah AI Visual Layout DocLayout-YOLO perlu diaktifkan otomatis).
    """
    total = len(doc)
    # Ambil sampel halaman merata (maks 40 halaman) agar hanya butuh ~0.5 - 1.5 detik bahkan untuk buku 600 halaman!
    langkah = max(1, (selesai - mulai) // 40)
    sampel_idx = list(range(mulai, selesai, langkah))[:40]

    teks_sampel = []
    stat_font = {}       # font_name -> {"chars": int, "simbol": int, "kata_prose": int, "blok": int}
    hal_multi_kolom = 0
    hal_ada_rumus = 0

    for idx in sampel_idx:
        page = doc[idx]
        info = page.get_text("dict")
        lebar = page.rect.width
        blok_kiri, blok_kanan = 0, 0

        for b in info.get("blocks", []):
            if b.get("type") != 0:
                continue
            bx0, by0, bx1, by1 = b["bbox"]
            if (bx1 - bx0) < lebar * 0.46 and (by1 - by0) > 25:
                if bx1 < lebar * 0.52:
                    blok_kiri += 1
                elif bx0 > lebar * 0.48:
                    blok_kanan += 1

            for ln in b.get("lines", []):
                for sp in ln.get("spans", []):
                    t = sp.get("text", "").strip()
                    if not t:
                        continue
                    fn = (sp.get("font") or "unknown").split("+")[-1]
                    st = stat_font.setdefault(fn, {"chars": 0, "simbol": 0, "kata_prose": 0})
                    st["chars"] += len(t)
                    st["simbol"] += sum(1 for c in t if c in SIMBOL_MATEMATIKA_KIMIA or c in "{}[]=<>;\\")
                    st["kata_prose"] += sum(1 for w in re.findall(r"\b[a-zA-Z]{3,}\b", t.lower()) if w in KATA_UMUM_INGGRIS)
                    if len(teks_sampel) < 3000:
                        teks_sampel.append(t)

        if blok_kiri >= 2 and blok_kanan >= 2:
            hal_multi_kolom += 1

    gabungan_sampel_asli = " ".join(teks_sampel)
    gabungan_sampel = gabungan_sampel_asli.lower()

    # 1. Klasifikasi Disiplin Ilmu Otomatis (WAJIB pakai word-boundary `\b...\b` agar 'api' tidak cocok di 'capital' & 'git' tidak cocok di 'digital'!)
    skor_bidang = {}
    for nama_bidang, cfg in KAMUS_BIDANG_ILMU.items():
        skor = sum(len(re.findall(rf"\b{re.escape(k)}\b", gabungan_sampel)) for k in cfg["sinyal"])
        skor_bidang[nama_bidang] = skor

    bidang_terbaik = max(skor_bidang.items(), key=lambda kv: kv[1])
    if bidang_terbaik[1] >= 6:
        nama_bidang = bidang_terbaik[0]
        panduan_istilah = KAMUS_BIDANG_ILMU[nama_bidang]["panduan"]
    else:
        nama_bidang = "Akademik Umum"
        panduan_istilah = "Gunakan padanan istilah ilmiah baku KBBI yang konsisten di seluruh bab."

    # 1b. Deteksi Novel / Buku Naratif Berdialog (dijalankan SEBELUM Auto-NER agar buku teknis tidak salah mengunci kata judul!)
    jml_kutip_dialog = len(re.findall(r'["“][^"”\n]{4,140}["”]', gabungan_sampel_asli))
    jml_narasi_aku = len(re.findall(r"\bI\s+(?:ask|asked|say|said|tell|told|think|thought|look|looked|walk|walked|hear|heard|feel|felt|nod|nodded|sigh|sighed)\b", gabungan_sampel_asli))
    adalah_novel = (jml_kutip_dialog >= 16 and jml_narasi_aku >= 5)

    # 1c. Auto-NER (Deteksi Otomatis Nama Tokoh, Perusahaan, & Lokasi Unik Buku Ini)
    #     PENTING: Pada buku teknis/akademik non-novel, judul subbab & Daftar Isi berformat Title Case akan memunculkan
    #     kata benda bahasa Inggris berulang ("Processing", "Storage", "Databases", "Systems", "Data") yang jika dikunci
    #     ke [[KODE_i]] akan menyebabkan duplikasi bilingual ("Pemrosesan Transaksi Processing", "Basis Data Databases")!
    #     Karena itu, Auto-NER penuh HANYA dijalankan untuk novel/narasi, sedangkan buku teknis hanya mengunci nama bergelar (Mr./Dr.).
    STOP_KAPITAL_BUKAN_NAMA = {
        "I", "The", "This", "That", "These", "Those", "There", "Here", "What", "When", "Where", "Why", "How",
        "And", "But", "For", "Not", "All", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
        "Yes", "No", "Well", "Now", "Then", "Just", "Even", "Still", "Only", "Also", "Very", "Much", "More", "Most",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
        "Chapter", "Part", "Section", "Figure", "Table", "Appendix", "Note", "Page", "Book", "Edition", "Press",
        "Preface", "Introduction", "Summary", "References", "Index", "Glossary", "Example", "Listing", "Foundation",
        "English", "American", "French", "German", "Japanese", "Chinese", "Russian", "Latin", "Greek", "God",
        "Board", "Development", "Marketing", "Operations", "Finance", "Security", "Audit", "Payroll", "Project",
        "Company", "Office", "Department", "Team", "Manager", "Director", "President", "Vice", "Chief", "Senior",
        "Data", "Database", "Databases", "System", "Systems", "Storage", "Processing", "Service", "Services",
        "Server", "Servers", "Network", "Cloud", "Query", "Models", "Model", "Stream", "Batch", "Warehouse",
        "Replication", "Partitioning", "Transaction", "Transactions", "Consistency", "Consensus", "Encoding", "Evolution",
        "True", "False", "None", "Null", "From", "Subject", "Date", "Sent", "Dear", "Best", "Thanks", "Sorry", "Hey", "Hello",
    }
    hitung_frasa_nama = {}
    hitung_kata_nama = {}
    # Tangkap nama setelah sapaan/gelar (`Mr. Mason`, `Ms. Paige`, `Dr. Smith`) — aman untuk semua jenis buku
    for m_gl in re.finditer(r"\b(?:Mr|Mrs|Ms|Dr)\.\s+([A-Z][a-z]{2,14})\b", gabungan_sampel_asli):
        kn = m_gl.group(1)
        if kn not in STOP_KAPITAL_BUKAN_NAMA:
            hitung_kata_nama[kn] = hitung_kata_nama.get(kn, 0) + 3

    if adalah_novel:
        # Saring hanya segmen prosa biasa (bukan baris Title Case seperti judul/TOC)
        teks_prosa_ner = " ".join(
            seg for seg in teks_sampel
            if len(seg.split()) >= 4 and (sum(1 for w in seg.split() if w[:1].isupper()) / len(seg.split())) < 0.45
        )
        for m_fn in re.finditer(r"(?<=[a-z,;]\s)([A-Z][a-z]{2,14}\s+[A-Z][a-z]{2,14})\b", teks_prosa_ner):
            fr = m_fn.group(1)
            bag = fr.split()
            if all(w not in STOP_KAPITAL_BUKAN_NAMA and w.lower() not in KATA_UMUM_INGGRIS for w in bag):
                hitung_frasa_nama[fr] = hitung_frasa_nama.get(fr, 0) + 1

        for m_kn in re.finditer(r"(?<=[a-z,;]\s)([A-Z][a-z]{2,14})\b", teks_prosa_ner):
            kn = m_kn.group(1)
            if kn not in STOP_KAPITAL_BUKAN_NAMA and kn.lower() not in KATA_UMUM_INGGRIS:
                hitung_kata_nama[kn] = hitung_kata_nama.get(kn, 0) + 1

    entitas_otomatis = [fr for fr, c in hitung_frasa_nama.items() if c >= 2]
    entitas_otomatis += [kn for kn, c in hitung_kata_nama.items() if c >= 3]
    entitas_otomatis = sorted(set(entitas_otomatis), key=len, reverse=True)[:80]

    # 2. Deteksi Font Notasi/Rumus/Kode Unik Secara Statistik (tanpa bergantung nama font!)
    total_chars_buku = sum(v["chars"] for v in stat_font.values()) or 1
    font_notasi_otomatis = set()
    for fn, st in stat_font.items():
        rasio_simbol = st["simbol"] / max(1, st["chars"])
        rasio_prose = st["kata_prose"] / max(1, st["chars"] / 6.0)
        porsi_buku = st["chars"] / total_chars_buku
        # Font minoritas (<20% buku) yang sangat padat simbol dan hampir tidak pernah dipakai menulis kalimat Inggris
        if porsi_buku < 0.22 and st["chars"] >= 40 and rasio_simbol >= 0.14 and rasio_prose < 0.05:
            font_notasi_otomatis.add(fn)
            hal_ada_rumus += 1

    # 3. Deteksi Halaman Daftar Pustaka (Bibliography) DAN Halaman Daftar Isi Multi-Halaman (TOC)
    halaman_bibliografi = set()
    halaman_daftar_isi = set()
    sedang_di_biblio = False
    sedang_di_toc = False

    for idx in range(mulai, selesai):
        teks_hal = doc[idx].get_text("text")
        baris_non_kosong = [b.strip() for b in teks_hal.splitlines() if b.strip()]
        baris_awal = [b.lower() for b in baris_non_kosong[:6]]

        # Deteksi Daftar Pustaka
        if any(re.match(r"^(?:\d+\.?\s*)?(?:bibliography|references|works cited|further reading|daftar pustaka)$", b) for b in baris_awal):
            sedang_di_biblio = True
        elif sedang_di_biblio:
            if any(re.match(r"^(?:index|appendix|glossary|chapter\s+\d+|about the author)", b) for b in baris_awal):
                sedang_di_biblio = False
        if sedang_di_biblio and len(re.findall(r"\b(?:18|19|20)\d{2}\b", teks_hal)) >= 4:
            halaman_bibliografi.add(idx)

        # Deteksi Daftar Isi (termasuk halaman lanjutan TOC ke-2, ke-3, dst.!)
        if idx < min(selesai, 35) and any(re.match(r"^(?:table of contents|contents|daftar isi|brief contents)$", b) for b in baris_awal):
            sedang_di_toc = True
            halaman_daftar_isi.add(idx)
        elif sedang_di_toc:
            # Tetap di halaman lanjutan TOC selama halamannya didominasi baris pendek bernomor / tautan (<= 15 halaman TOC)
            baris_pendek = sum(1 for b in baris_non_kosong if len(b) < 75)
            ada_nomor_bab = sum(1 for b in baris_non_kosong if re.match(r"^(?:\d{1,3}[\.\s]|[IVX]{1,5}\.\s|chapter\s+\d+|part\s+[IVX\d])", b, re.IGNORECASE))
            if len(halaman_daftar_isi) < 15 and baris_non_kosong and (baris_pendek / len(baris_non_kosong)) >= 0.72 and ada_nomor_bab >= 2:
                halaman_daftar_isi.add(idx)
            else:
                sedang_di_toc = False

    buku_kompleks = (hal_multi_kolom >= 2) or (nama_bidang in ("Matematika & Statistika", "Fisika & Teknik", "Kimia")) or (hal_ada_rumus >= 1)

    return {
        "bidang": nama_bidang,
        "panduan_istilah": panduan_istilah,
        "font_notasi_otomatis": font_notasi_otomatis,
        "halaman_bibliografi": halaman_bibliografi,
        "halaman_daftar_isi": halaman_daftar_isi,
        "is_multi_kolom": hal_multi_kolom >= 2,
        "buku_kompleks": buku_kompleks,
        "entitas_otomatis": entitas_otomatis,
        "adalah_novel": adalah_novel,
    }


def cari_indeks_blok_akhir_prosa(daftar_blok, tinggi_hal):
    """Cari blok prosa utama terakhir di sebuah halaman (melewati catatan kaki kecil & sel tabel di paling bawah)."""
    if not daftar_blok:
        return None
    ukuran_prosa = [b["font_asli"] for b in daftar_blok if b["jml_baris"] >= 2 and not b["bold_dominan"]]
    med_font = sorted(ukuran_prosa)[len(ukuran_prosa) // 2] if ukuran_prosa else 10.0
    for i in range(len(daftar_blok) - 1, max(-1, len(daftar_blok) - 5), -1):
        blk = daftar_blok[i]
        if blk.get("is_table_cell", False):
            continue
        # Lewati catatan kaki di 25% bawah halaman yang ukuran hurufnya jelas lebih kecil dari teks isi
        if blk["bbox"][1] > tinggi_hal * 0.72 and blk["font_asli"] <= med_font - 1.2:
            continue
        return i
    return len(daftar_blok) - 1


def cari_indeks_blok_awal_prosa(daftar_blok):
    """Cari blok prosa utama pertama di halaman berikutnya (melewati running header/caption/tabel di paling atas)."""
    if not daftar_blok:
        return None
    for i in range(0, min(len(daftar_blok), 4)):
        blk = daftar_blok[i]
        if blk.get("is_table_cell", False):
            continue
        if blk["bbox"][3] < 66.0 and blk["jml_baris"] == 1:
            continue
        t_polos = re.sub(r"</?(?:i|b|sup|sub|code)>", "", blk["kunci"]).strip()
        if re.match(r"^(?:Figure|Table|Example|Listing)\s+\d+", t_polos, re.IGNORECASE):
            continue
        return i
    return 0


def apakah_kalimat_menggantung(blk_akhir, blk_awal_berikutnya):
    if blk_akhir["bold_dominan"] or blk_awal_berikutnya["bold_dominan"]:
        return False
    if blk_akhir.get("is_table_cell", False) or blk_awal_berikutnya.get("is_table_cell", False):
        return False
    # Jangan menyambung jika blok pertama halaman berikutnya adalah running header di ujung paling atas halaman!
    if blk_awal_berikutnya["bbox"][3] < 66.0 and blk_awal_berikutnya["jml_baris"] == 1:
        return False
    # Buang tag gaya & angka superscript catatan kaki di ujung kalimat (mis. "C.<sup>14</sup>" -> "C.")
    t1 = re.sub(r"<sup>\s*\d+\s*</sup>\s*$", "", blk_akhir["kunci"])
    t1 = re.sub(r"</?(?:i|b|sup|sub|code)>", "", t1).strip()
    t2 = re.sub(r"</?(?:i|b|sup|sub|code)>", "", blk_awal_berikutnya["kunci"]).strip()
    if not t1 or not t2:
        return False

    # Kasus 1: Kata terpenggal tanda hubung lintas halaman (`data-` + `base.`, `per-` + `formance.`, `com-` + `mand,`, `po-` + `tial`)
    # Wajib disambung walaupun potongan halaman berikutnya sangat pendek (< 15 karakter) atau berada di dalam bullet list!
    if re.search(r"[a-zA-Z]-$", t1) and re.match(r"^[a-z]", t2) and len(t1) >= 8 and len(t2) >= 2:
        return True

    # Kasus 2: Kalimat biasa menggantung lintas halaman tanpa tanda akhir kalimat
    if blk_awal_berikutnya.get("is_list_item", False):
        return False
    if blk_awal_berikutnya["indentasi"] > 0:
        return False
    if len(t1) < 20 or len(t2) < 6:
        return False
    if t1[-1] not in ".!?:;\"')]" and re.match(r"^[a-z]", t2):
        return True
    return False


def bagi_dua_proporsional(teks_gabung_id, rasio_hal_pertama):
    token_kata = re.findall(r"\x01CODE_OPEN\x02.*?\x01CODE_CLOSE\x02|<(?:i|b|sup|sub|code)>.*?</(?:i|b|sup|sub|code)>|\S+", teks_gabung_id)
    if len(token_kata) < 4:
        return teks_gabung_id, ""
    target_len = max(15, int(len(teks_gabung_id) * min(0.85, max(0.20, rasio_hal_pertama))))
    bag1, bag2 = [], []
    panjang_jalan = 0
    sudah_lewat = False
    for tok in token_kata:
        if not sudah_lewat and (panjang_jalan + len(tok) <= target_len or not bag1):
            bag1.append(tok)
            panjang_jalan += len(tok) + 1
        else:
            sudah_lewat = True
            bag2.append(tok)
    if not bag2:
        bag2.append(bag1.pop())
    return " ".join(bag1), " ".join(bag2)


# Analisis Tata Letak, Multi-Kolom, Sup/Sub & Visual AI

def pilih_font_pdf(is_sans, is_bold, is_italic):
    if is_sans:
        if is_bold and is_italic:
            return "hebi"
        if is_bold:
            return "hebo"
        if is_italic:
            return "heit"
        return "helv"
    if is_bold and is_italic:
        return "tibi"
    if is_bold:
        return "tibo"
    if is_italic:
        return "tiit"
    return "tiro"


def tumpang_tindih_visual(rect_blok, kotak_visual, label_terlarang):
    """Cek apakah sebuah blok teks berada di dalam kotak visual terlarang (mis. isolate_formula / figure / table / abandon)."""
    luas_blok = max(1.0, rect_blok.get_area())
    for kv in kotak_visual:
        if kv["label"] not in label_terlarang:
            continue
        irisan = rect_blok & kv["rect"]
        if not irisan.is_empty and (irisan.get_area() / luas_blok) >= 0.45:
            return kv["label"]
    return None


def urutkan_dan_kelompokkan_kolom(daftar_blok, lebar_hal, izinkan_dua_kolom=False):
    """
    Deteksi apakah halaman bertata letak 1 Kolom atau 2 Kolom (seperti jurnal ilmiah/buku teks sains).
    Untuk buku 1-kolom (novel, buku teknis 1 kolom), mode 2-kolom DIMATIKAN (`izinkan_dua_kolom=False`)
    agar halaman email / dialog pendek tidak pernah diacak urutannya!
    """
    if not izinkan_dua_kolom:
        for blk in daftar_blok:
            blk["kolom"] = 0
        daftar_blok.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        return daftar_blok, False

    tengah_x = lebar_hal / 2.0
    kiri, kanan, penuh = [], [], []

    for blk in daftar_blok:
        x0, y0, x1, y1 = blk["bbox"]
        lebar_b = x1 - x0
        if lebar_b < lebar_hal * 0.48 and x1 <= tengah_x + 12.0:
            kiri.append(blk)
        elif lebar_b < lebar_hal * 0.48 and x0 >= tengah_x - 12.0:
            kanan.append(blk)
        else:
            penuh.append(blk)

    kiri_prosa = [b for b in kiri if b["jml_baris"] >= 2 and not b.get("is_table_cell")]
    kanan_prosa = [b for b in kanan if b["jml_baris"] >= 2 and not b.get("is_table_cell")]
    is_dua_kolom = (len(kiri_prosa) >= 2 and len(kanan_prosa) >= 2)
    if not is_dua_kolom:
        for blk in daftar_blok:
            blk["kolom"] = 0
        daftar_blok.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        return daftar_blok, False

    for blk in penuh:
        blk["kolom"] = 0
    for blk in kiri:
        blk["kolom"] = 1
    for blk in kanan:
        blk["kolom"] = 2

    # Pisahkan judul/header penuh yang berada di atas kolom vs footer penuh di bawah kolom
    y_mulai_kolom = min(b["bbox"][1] for b in (kiri + kanan))
    penuh_atas = sorted([b for b in penuh if b["bbox"][1] < y_mulai_kolom], key=lambda x: (x["bbox"][1], x["bbox"][0]))
    penuh_bawah = sorted([b for b in penuh if b["bbox"][1] >= y_mulai_kolom], key=lambda x: (x["bbox"][1], x["bbox"][0]))
    kiri.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
    kanan.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))

    return penuh_atas + kiri + kanan + penuh_bawah, True


def deteksi_kotak_diagram_vektor(page):
    """
    Deteksi area diagram vektor (kotak + panah/garis konektor seperti Gambar 2-6 aturan Datalog)
    secara langsung dari `page.get_drawings()` tanpa bergantung model AI eksternal.
    Mengembalikan daftar `(fitz.Rect, ada_kurva_atau_panah)` agar diagram dilindungi utuh
    sementara kotak callout/sidebar prosa (1 kotak border) tetap diterjemahkan!
    """
    try:
        drawings = page.get_drawings()
    except Exception:
        return []
    if not drawings:
        return []

    w_hal = page.rect.width
    h_hal = page.rect.height
    luas_hal = max(1.0, w_hal * h_hal)

    elemen = []
    for d in drawings:
        r = d.get("rect")
        if r is None:
            continue
        rect = fitz.Rect(r) & page.rect
        if rect.is_empty or (rect.width < 1.5 and rect.height < 1.5):
            continue
        # Abaikan bingkai satu halaman penuh & garis tipis pemisah header/footer
        if rect.get_area() > luas_hal * 0.85:
            continue
        if rect.height < 2.5 and rect.width > w_hal * 0.62:
            continue
        items = d.get("items") or []
        ada_kurva = any(it and it[0] in ("c", "qu") for it in items)
        elemen.append((rect, ada_kurva))

    if len(elemen) < 6:
        return []

    # Kelompokkan elemen vektor berdekatan (padding 10pt) menjadi klaster diagram
    pad = 10.0
    n = len(elemen)
    visited = [False] * n
    hasil = []
    for i in range(n):
        if visited[i]:
            continue
        antrean = [i]
        visited[i] = True
        grup = []
        while antrean:
            cur = antrean.pop()
            grup.append(cur)
            rc = elemen[cur][0]
            rc_exp = fitz.Rect(rc.x0 - pad, rc.y0 - pad, rc.x1 + pad, rc.y1 + pad)
            for j in range(n):
                if not visited[j] and not (rc_exp & elemen[j][0]).is_empty:
                    visited[j] = True
                    antrean.append(j)
        if len(grup) >= 6:
            union_r = fitz.Rect(elemen[grup[0]][0])
            ada_kurva_grup = False
            for idx_g in grup:
                union_r |= elemen[idx_g][0]
                if elemen[idx_g][1]:
                    ada_kurva_grup = True
            if union_r.width >= 70.0 and union_r.height >= 45.0 and union_r.get_area() <= luas_hal * 0.88:
                hasil.append((union_r, ada_kurva_grup))
    return hasil


def gabung_baris_sejajar_inline(lines, dx_maks=14.0):
    """
    Gabungkan `line` PyMuPDF yang sebenarnya berada di 1 baris visual yang sama (tumpang tindih Y > 3.5pt
    dan jarak horizontal `dx < dx_maks`), misalnya span superscript `53` pada `2^53` atau span miring/kode
    yang dipisah PyMuPDF menjadi `line` tersendiri karena baseline Y sedikit bergeser!
    Tidak menggabungkan simbol bullet berdiri sendiri (`•`) yang berjarak >= 6pt dari teksnya.
    """
    if len(lines) <= 1:
        return lines
    urut = sorted(lines, key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
    hasil = []
    for ln in urut:
        lb = ln["bbox"]
        t_ln = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
        is_marker_ln = bool(RE_PENANDA_POIN_SAJA.match(t_ln))
        digabung = False
        for target in reversed(hasil):
            tb = target["bbox"]
            tumpang_y = min(lb[3], tb[3]) - max(lb[1], tb[1])
            jarak_x = max(lb[0] - tb[2], tb[0] - lb[2])
            t_tg = "".join(s.get("text", "") for s in target.get("spans", [])).strip()
            is_marker_tg = bool(RE_PENANDA_POIN_SAJA.match(t_tg))
            if (is_marker_ln or is_marker_tg) and jarak_x >= 6.0:
                continue
            if tumpang_y > 3.5 and jarak_x < dx_maks:
                spans_gab = sorted(target.get("spans", []) + ln.get("spans", []), key=lambda s: s["bbox"][0])
                target["spans"] = spans_gab
                target["bbox"] = (
                    min(tb[0], lb[0]),
                    min(tb[1], lb[1]),
                    max(tb[2], lb[2]),
                    max(tb[3], lb[3]),
                )
                digabung = True
                break
        if not digabung:
            hasil.append(dict(ln))
    hasil.sort(key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
    return hasil


def pecah_baris_kolom_horizontal(ln, gap_min=22.0):
    """
    Pecah sebuah `line` PyMuPDF menjadi beberapa sel kolom horizontal jika terdapat
    celah kosong horizontal `dx >= gap_min` antar-span (khas tabel tanpa garis vertikal seperti Tabel 5.1, 6.1, 7.1!).
    PENTING: JANGAN memecah baris bullet/daftar (`•   Teks poin...`) sebagai tabel multi-kolom!
    """
    spans = [sp for sp in ln.get("spans", []) if sp.get("text", "").strip()]
    if len(spans) <= 1:
        return [ln], False

    kelompok_spans = [[spans[0]]]
    for sp in spans[1:]:
        prev_sp = kelompok_spans[-1][-1]
        dx = sp["bbox"][0] - prev_sp["bbox"][2]
        if dx >= gap_min:
            kelompok_spans.append([sp])
        else:
            kelompok_spans[-1].append(sp)

    if len(kelompok_spans) == 1:
        return [ln], False

    # Jika kelompok pertama hanyalah simbol peluru / nomor poin (`•`, `1.`, `a)`), itu BUKAN tabel!
    teks_grup_pertama = "".join(s.get("text", "") for s in kelompok_spans[0]).strip()
    if len(kelompok_spans) == 2 and RE_PENANDA_POIN_SAJA.match(teks_grup_pertama):
        return [ln], False

    hasil_ln = []
    for grup in kelompok_spans:
        gx0 = min(s["bbox"][0] for s in grup)
        gy0 = min(s["bbox"][1] for s in grup)
        gx1 = max(s["bbox"][2] for s in grup)
        gy1 = max(s["bbox"][3] for s in grup)
        ln_baru = dict(ln)
        ln_baru["bbox"] = (gx0, gy0, gx1, gy1)
        ln_baru["spans"] = grup
        hasil_ln.append(ln_baru)
    return hasil_ln, True


def ekstrak_blok_presisi(page, dna_buku, pakai_visual_ai=False, paksa_daftar_isi=False):
    """
    Ekstrak blok teks presisi dengan menggabungkan:
      - DNA Buku (font notasi/rumus unik yang ditemukan secara statistik)
      - AI Visual Layout DocLayout-YOLO (bila aktif) -> melindungi `isolate_formula`, `figure`, `table`, `abandon`
      - Deteksi Diagram Vektor (`page.get_drawings()`) -> melindungi diagram panah/kotak seperti Gambar 2-6
      - Deteksi blok kode pemrograman & blok rumus Matematika/Fisika/Kimia
      - Pengelompokan Bullet List multi-baris (tidak lagi memecah 1 poin menjadi 1-baris bertumpuk!)
      - Deteksi inline `<i>`, `<b>`, `<sup>` (pangkat `2^53`/footnote), `<sub>` (rumus kimia/indeks), & `<code>` monospace
      - Deteksi tata letak 1 Kolom vs 2 Kolom + line-height asli & keluarga font penerbit!
    """
    info = page.get_text("dict")
    lebar_hal = page.rect.width
    tinggi_hal = page.rect.height
    font_notasi_auto = dna_buku.get("font_notasi_otomatis", set())

    kotak_visual = VISUAL_DETECTOR.deteksi_halaman(page) if (pakai_visual_ai and VISUAL_DETECTOR.aktif) else []
    kotak_diagram_vektor = deteksi_kotak_diagram_vektor(page)

    # Kumpulkan koordinat Y nomor halaman berdiri sendiri di tepi atas/bawah untuk deteksi running header O'Reilly (`Reliability | 7`)
    y_nomor_halaman_tepi = []
    for b_cek in info.get("blocks", []):
        if b_cek.get("type") != 0:
            continue
        bx0_c, by0_c, bx1_c, by1_c = b_cek["bbox"]
        if by1_c < min(66.0, tinggi_hal * 0.10) or by0_c > tinggi_hal - min(56.0, tinggi_hal * 0.09):
            for ln_c in b_cek.get("lines", []):
                t_c = "".join(sp.get("text", "") for sp in ln_c.get("spans", [])).strip()
                if 1 <= len(t_c) <= 8 and re.match(r"^[ivxlcdmIVXLCDM0-9]+(?:\s*[|•·\-]\s*)?$", t_c):
                    lb_c = ln_c["bbox"]
                    y_nomor_halaman_tepi.append((lb_c[1] + lb_c[3]) / 2.0)

    daftar_blok = []
    semua_font_isi = []
    jml_dilindungi = 0
    jml_gambar = sum(1 for b in info.get("blocks", []) if b.get("type") == 1)

    # 1. Deteksi area tabel dengan PyMuPDF (`find_tables`) agar sel tabel TIDAK melebur jadi 1 paragraf datar!
    #    Abaikan hasil `find_tables` yang sebenarnya adalah diagram panah/kurva vektor (seperti Gambar 2-6!).
    kotak_tabel = []
    try:
        tf = page.find_tables()
        if tf and tf.tables:
            for tb in tf.tables:
                rt = fitz.Rect(tb.bbox)
                adalah_diagram_kurva = any(
                    ada_krv and not (rt & rd).is_empty and ((rt & rd).get_area() / max(1.0, rt.get_area())) >= 0.50
                    for rd, ada_krv in kotak_diagram_vektor
                )
                if not adalah_diagram_kurva:
                    kotak_tabel.append(rt)
    except Exception:
        pass

    # Deteksi apakah halaman ini adalah halaman Daftar Isi (termasuk halaman lanjutan TOC ke-2/ke-3 dari DNA buku!)
    teks_halaman_awal = page.get_text("text")[:400].lower()
    is_halaman_daftar_isi = paksa_daftar_isi or bool(re.search(r"\b(?:table of contents|contents|daftar isi)\b", teks_halaman_awal))

    blok_mentah_list = []
    for b in info.get("blocks", []):
        if b.get("type") != 0:
            continue
        lines = b.get("lines", [])
        if not lines:
            continue

        # Gabungkan dulu span inline yang terpisah menjadi `line` terpisah karena superscript/subscript (`2` + `53` + `cannot...`)
        # agar `2^53` terdeteksi 100% utuh sebagai `2<sup>53</sup>` dan tidak dipecah sebagai sel tabel!
        lines = gabung_baris_sejajar_inline(lines, dx_maks=14.0)

        # === PENANGANAN BULLET / NOMOR POIN TERPISAH (KHAS PDF O'REILLY / ANTENNA HOUSE / DOCBOOK) ===
        # Sering kali PyMuPDF menyimpan simbol `•` sebagai `line` terpisah sejajar di kiri baris teks poin (`dx >= 12pt`).
        # Jika tidak dipisahkan dulu, Hukum Geometri Tabel (`ada_lines_sejajar_y`) akan MENGHANCURKAN seluruh bullet list
        # menjadi potongan 1-baris `is_table_cell` yang saling bertumpuk!
        penanda_poin_terpisah = set()
        y_mulai_poin = []
        if len(lines) >= 2:
            for idx_l, ln_cek in enumerate(lines):
                t_cek = "".join(sp.get("text", "") for sp in ln_cek.get("spans", [])).strip()
                if not RE_PENANDA_POIN_SAJA.match(t_cek):
                    continue
                la = ln_cek["bbox"]
                for j_l, ln_lain in enumerate(lines):
                    if j_l == idx_l:
                        continue
                    lb = ln_lain["bbox"]
                    tumpang_y = min(la[3], lb[3]) - max(la[1], lb[1])
                    jarak_x = lb[0] - la[2]
                    if tumpang_y > 3.0 and 0.0 <= jarak_x <= 50.0:
                        penanda_poin_terpisah.add(idx_l)
                        y_mulai_poin.append((la[1] + la[3]) / 2.0)
                        break

        if penanda_poin_terpisah:
            # Buang baris simbol peluru berdiri sendiri (biarkan simbol asli PDF tetap utuh & tajam!)
            # lalu kelompokkan baris-baris teks menjadi 1 blok multi-baris per poin!
            lines_teks_saja = [ln for i_l, ln in enumerate(lines) if i_l not in penanda_poin_terpisah]
            if lines_teks_saja:
                lines_teks_saja.sort(key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
                grup_poin = [[lines_teks_saja[0]]]
                for ln_k in lines_teks_saja[1:]:
                    ym_k = (ln_k["bbox"][1] + ln_k["bbox"][3]) / 2.0
                    t_k = "".join(sp.get("text", "") for sp in ln_k.get("spans", [])).strip()
                    cocok_penanda = any(abs(ym_k - yp) <= 6.0 for yp in y_mulai_poin)
                    if cocok_penanda or RE_AWAL_POIN.match(t_k):
                        grup_poin.append([ln_k])
                    else:
                        grup_poin[-1].append(ln_k)
                for grp in grup_poin:
                    gx0 = min(ln["bbox"][0] for ln in grp)
                    gy0 = min(ln["bbox"][1] for ln in grp)
                    gx1 = max(ln["bbox"][2] for ln in grp)
                    gy1 = max(ln["bbox"][3] for ln in grp)
                    blok_mentah_list.append({
                        "type": 0,
                        "bbox": (gx0, gy0, gx1, gy1),
                        "lines": grp,
                        "is_list_item": True,
                        "is_table_cell": False,
                    })
                continue

        # Hukum Geometri Tabel 1: Cek apakah PyMuPDF menggabungkan 2+ `line` yang berada SEJAJAR HORIZONTAL
        # pada baris Y yang sama (tumpang tindih vertikal > 4pt & berjarak X >= 12pt, khas baris Tabel 7.1 `Lox type | Java representation`)!
        # Harus dipecah per sel SEBELUM cek rasio monospace gabungan agar sel kiri prosa tidak ikut tertelan oleh sel kanan monospace!
        ada_lines_sejajar_y = False
        if len(lines) >= 2:
            for idx_l in range(len(lines) - 1):
                la = lines[idx_l]["bbox"]
                lb = lines[idx_l + 1]["bbox"]
                tumpang_y_ln = min(la[3], lb[3]) - max(la[1], lb[1])
                jarak_x_ln = max(lb[0] - la[2], la[0] - lb[2])
                if tumpang_y_ln > 4.0 and jarak_x_ln >= 12.0:
                    ada_lines_sejajar_y = True
                    break

        if ada_lines_sejajar_y:
            for ln in lines:
                daftar_sel_ln, _ = pecah_baris_kolom_horizontal(ln, gap_min=18.0)
                for ln_sel in daftar_sel_ln:
                    teks_ln_cek = "".join(sp.get("text", "") for sp in ln_sel.get("spans", [])).strip()
                    if teks_ln_cek:
                        blok_mentah_list.append({
                            "type": 0,
                            "bbox": ln_sel["bbox"],
                            "lines": [ln_sel],
                            "is_list_item": False,
                            "is_table_cell": True,
                        })
            continue

        # PENTING: Cek pada BLOK UTUH (yang berbaris vertikal normal) apakah blok ini adalah KODE PEMROGRAMAN atau RUMUS SAINS!
        # Jangan pernah memecah blok kode berlatar belang/kotak sebagai "tabel" (mencegah kode C/Java pecah 1 huruf vertikal)!
        baris_utuh = []
        p_mono_u, p_math_u, p_tot_u = 0, 0, 0
        x0_u = []
        for ln_u in lines:
            t_u = "".join(sp_u.get("text", "") for sp_u in ln_u.get("spans", []))
            if t_u.strip():
                baris_utuh.append(t_u.rstrip())
                x0_u.append(ln_u.get("bbox", b["bbox"])[0])
            for sp_u in ln_u.get("spans", []):
                ts = sp_u.get("text", "").strip()
                if not ts:
                    continue
                n_u = len(ts)
                p_tot_u += n_u
                fn_u = (sp_u.get("font") or "").split("+")[-1]
                if is_span_monospace(sp_u):
                    p_mono_u += n_u
                if is_span_math_font(sp_u) or fn_u in font_notasi_auto:
                    p_math_u += n_u

        if baris_utuh and p_tot_u > 0:
            r_mono_u = p_mono_u / p_tot_u
            r_math_u = p_math_u / p_tot_u
            ind_var_u = len(x0_u) >= 3 and len({round(x / 4.0) for x in x0_u}) >= 3
            if apakah_blok_kode(baris_utuh, rasio_mono=r_mono_u, indent_bervariasi=ind_var_u) or apakah_blok_rumus_sains(baris_utuh, rasio_math_font=r_math_u):
                jml_dilindungi += 1
                continue

        rect_b = fitz.Rect(b["bbox"])
        di_dalam_tabel = any(not (rect_b & rt).is_empty and ((rect_b & rt).get_area() / max(1.0, rect_b.get_area())) >= 0.45 for rt in kotak_tabel)

        # Cek apakah sebuah `line` memiliki celah kolom horizontal lebar antar-span (`dx >= 22pt`)
        pecahan_per_baris = [pecah_baris_kolom_horizontal(ln, gap_min=(16.0 if di_dalam_tabel else 22.0)) for ln in lines]
        ada_kolom_horizontal = any(terpecah for _, terpecah in pecahan_per_baris)

        if di_dalam_tabel or ada_kolom_horizontal:
            for daftar_sel_ln, _ in pecahan_per_baris:
                for ln_sel in daftar_sel_ln:
                    teks_ln_cek = "".join(sp.get("text", "") for sp in ln_sel.get("spans", [])).strip()
                    if teks_ln_cek:
                        blok_mentah_list.append({
                            "type": 0,
                            "bbox": ln_sel["bbox"],
                            "lines": [ln_sel],
                            "is_list_item": False,
                            "is_table_cell": True,
                        })
            continue

        # Cek apakah blok ini adalah KOLOM TABEL VERTIKAL SEMPIT, DAFTAR ISI (TOC), atau DAFTAR POIN (BULLET LIST)!
        if len(lines) >= 2:
            baris_aktif_l = [ln for ln in lines if "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()]
            baris_str = ["".join(sp.get("text", "") for sp in ln.get("spans", [])).strip() for ln in baris_aktif_l]
            jml_item_bernomor = sum(
                1 for s in baris_str
                if RE_AWAL_POIN.match(s) or re.match(r"^[IVX]{1,5}\.\s+", s)
            )
            lebar_b = max(1.0, b["bbox"][2] - b["bbox"][0])
            rata_kata_baris = sum(len(s.split()) for s in baris_str) / max(1, len(baris_str))
            jml_akhir_titik = sum(1 for s in baris_str if s.endswith((".", "?", "!")))
            adalah_kolom_tabel_sempit = (
                len(baris_str) >= 3
                and lebar_b < lebar_hal * 0.36
                and rata_kata_baris <= 3.2
                and jml_akhir_titik <= 1
                and jml_item_bernomor == 0
            )
            if adalah_kolom_tabel_sempit or is_halaman_daftar_isi:
                for ln in baris_aktif_l:
                    blok_mentah_list.append({
                        "type": 0,
                        "bbox": ln["bbox"],
                        "lines": [ln],
                        "is_list_item": bool(is_halaman_daftar_isi and not adalah_kolom_tabel_sempit),
                        "is_table_cell": bool(adalah_kolom_tabel_sempit),
                    })
                continue

            # Jika blok berisi 2+ poin daftar (bullet/bernomor), KELOMPOKKAN PER POIN (multi-baris tetap utuh 1 blok!),
            # JANGAN dipecah per baris!
            if jml_item_bernomor >= 2:
                grup_poin = [[baris_aktif_l[0]]]
                for ln_k, s_k in zip(baris_aktif_l[1:], baris_str[1:]):
                    if RE_AWAL_POIN.match(s_k) or re.match(r"^[IVX]{1,5}\.\s+", s_k):
                        grup_poin.append([ln_k])
                    else:
                        grup_poin[-1].append(ln_k)
                for grp in grup_poin:
                    gx0 = min(ln["bbox"][0] for ln in grp)
                    gy0 = min(ln["bbox"][1] for ln in grp)
                    gx1 = max(ln["bbox"][2] for ln in grp)
                    gy1 = max(ln["bbox"][3] for ln in grp)
                    blok_mentah_list.append({
                        "type": 0,
                        "bbox": (gx0, gy0, gx1, gy1),
                        "lines": grp,
                        "is_list_item": True,
                        "is_table_cell": False,
                    })
                continue

        # Pecah blok prosa multi-baris menjadi PARAGRAF & DIALOG TERPISAH berdasarkan:
        #   1. Indentasi baris pertama paragraf baru (x0 >= x0_body + 5.5pt — dengan perlindungan HANGING INDENT bullet!)
        #   2. Baris sebelumnya berhenti pendek di tengah halaman dengan tanda akhir kalimat/dialog (. ? ! " ” ' ’ :)
        #   3. Jarak vertikal antar-baris lebih lebar dari median (jeda paragraf / email / adegan)
        #   4. Baris header email (`From:`, `To:`, `Cc:`, `Subject:`, `>>> Begin forwarded message:`) atau awal poin baru
        if len(lines) >= 2:
            baris_aktif = [ln for ln in lines if "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()]
            if len(baris_aktif) >= 2:
                t_baris0 = "".join(sp.get("text", "") for sp in baris_aktif[0].get("spans", [])).strip()
                adalah_hanging_bullet = (
                    bool(RE_AWAL_POIN.match(t_baris0))
                    and (baris_aktif[1]["bbox"][0] - baris_aktif[0]["bbox"][0] >= 4.0)
                )
                x0_semua = sorted(ln["bbox"][0] for ln in (baris_aktif[1:] if adalah_hanging_bullet else baris_aktif))
                x1_semua = sorted(ln["bbox"][2] for ln in baris_aktif)
                x0_body = x0_semua[len(x0_semua) // 4]
                x1_body = x1_semua[(len(x1_semua) * 3) // 4]
                gaps_v = [baris_aktif[k]["bbox"][1] - baris_aktif[k - 1]["bbox"][3] for k in range(1, len(baris_aktif))]
                med_gap = sorted(gaps_v)[len(gaps_v) // 2] if gaps_v else 0.0

                re_hdr_email = re.compile(r"^(?:From|To|Cc|Bcc|Date|Sent|Subject|>>>\s*Begin\s+forwarded\s+message)\s*:", re.IGNORECASE)
                grup_paragraf = [[baris_aktif[0]]]
                for k in range(1, len(baris_aktif)):
                    ln_prev = baris_aktif[k - 1]
                    ln_kini = baris_aktif[k]
                    t_prev = "".join(sp.get("text", "") for sp in ln_prev.get("spans", [])).strip()
                    t_kini = "".join(sp.get("text", "") for sp in ln_kini.get("spans", [])).strip()

                    # Jangan pernah memisahkan baris ke-2 dari baris ke-1 pada bullet hanging-indent!
                    if adalah_hanging_bullet and k == 1 and not RE_AWAL_POIN.match(t_kini):
                        grup_paragraf[-1].append(ln_kini)
                        continue

                    poin_baru = bool(RE_AWAL_POIN.match(t_kini))
                    indent_baru = (not adalah_hanging_bullet) and (ln_kini["bbox"][0] >= x0_body + 5.5) and (
                        ln_kini["bbox"][0] - ln_prev["bbox"][0] >= 4.5
                        or ln_prev["bbox"][2] <= x1_body - 12.0
                        or bool(re.search(r'[.?!:"”\'’]\s*$', t_prev))
                    )
                    akhir_pendek = (ln_prev["bbox"][2] <= x1_body - 20.0) and bool(re.search(r'[.?!:"”\'’]\s*$', t_prev))
                    celah_kosong = (ln_kini["bbox"][1] - ln_prev["bbox"][3]) > max(med_gap + 4.5, 6.0)
                    batas_email = bool(re_hdr_email.match(t_kini)) or bool(re_hdr_email.match(t_prev))

                    if poin_baru or indent_baru or akhir_pendek or celah_kosong or batas_email:
                        grup_paragraf.append([ln_kini])
                    else:
                        grup_paragraf[-1].append(ln_kini)

                if len(grup_paragraf) >= 2:
                    for grp in grup_paragraf:
                        gx0 = min(ln["bbox"][0] for ln in grp)
                        gy0 = min(ln["bbox"][1] for ln in grp)
                        gx1 = max(ln["bbox"][2] for ln in grp)
                        gy1 = max(ln["bbox"][3] for ln in grp)
                        t_g0 = "".join(sp.get("text", "") for sp in grp[0].get("spans", [])).strip()
                        blok_mentah_list.append({
                            "type": 0,
                            "bbox": (gx0, gy0, gx1, gy1),
                            "lines": grp,
                            "is_list_item": bool(RE_AWAL_POIN.match(t_g0)),
                            "is_table_cell": False,
                        })
                    continue

        b_salin = dict(b)
        b_salin["lines"] = lines
        t_first_b = "".join(sp.get("text", "") for sp in lines[0].get("spans", [])).strip()
        b_salin["is_list_item"] = bool(RE_AWAL_POIN.match(t_first_b))
        b_salin["is_table_cell"] = False
        blok_mentah_list.append(b_salin)

    # Hukum Geometri Tabel 2: Blok 1-baris pendek yang duduk sejajar pada baris Y yang sama dengan blok 1-baris lain
    # di kiri/kanannya (mis. sel `Associates`, `Left`, `Right` pada Tabel 6.1) ditandai sebagai `is_table_cell = True`!
    for i_m, bm in enumerate(blok_mentah_list):
        if bm.get("is_table_cell") or len(bm.get("lines", [])) != 1:
            continue
        ax0, ay0, ax1, ay1 = bm["bbox"]
        if (ax1 - ax0) > lebar_hal * 0.45:
            continue
        for j_m, bm2 in enumerate(blok_mentah_list):
            if i_m == j_m or len(bm2.get("lines", [])) != 1:
                continue
            bx0, by0, bx1, by1 = bm2["bbox"]
            if min(ay1, by1) - max(ay0, by0) > 4.0 and max(bx0 - ax1, ax0 - bx1) >= 10.0:
                bm["is_table_cell"] = True
                break

    for b in blok_mentah_list:
        lines = b.get("lines", [])
        if not lines:
            continue

        rect_blok = fitz.Rect(b["bbox"])

        # 1. Cek AI Visual Layout & Diagram Vektor:
        #    - `isolate_formula`: selalu dilindungi 100%.
        #    - `figure` & diagram vektor: lindungi label diagram/gambar, TETAPI JANGAN pernah melewati paragraf prosa penuh
        #      (seperti teks sampul belakang atau epigraf kutipan pembuka bab yang sering terserempet kotak `figure`!).
        #    - `abandon`: HANYA dilewati bila di tepi atas/bawah dan pendek (< 90 karakter).
        teks_blok_mentah_cek = " ".join(
            sp.get("text", "") for ln in lines for sp in ln.get("spans", [])
        ).strip()
        kata_prosa_vis = sum(
            1 for w in re.findall(r"\b[a-zA-Z]{2,}\b", teks_blok_mentah_cek.lower())
            if w in KATA_UMUM_INGGRIS
        )
        adalah_prosa_utuh = (
            (len(teks_blok_mentah_cek) >= 150 and kata_prosa_vis >= 8)
            or (kata_prosa_vis >= 10 and bool(re.search(r"[.!?][\"')\]]*\s*$", teks_blok_mentah_cek)))
        )
        adalah_caption = bool(re.match(r"^(?:Figure|Table|Example|Listing)\s+\d+", teks_blok_mentah_cek, re.IGNORECASE))

        if kotak_visual:
            lbl_vis = tumpang_tindih_visual(rect_blok, kotak_visual, {"isolate_formula", "figure", "abandon"})
            if lbl_vis == "isolate_formula":
                jml_dilindungi += 1
                continue
            elif lbl_vis == "figure" and not adalah_prosa_utuh and not adalah_caption:
                jml_dilindungi += 1
                continue
            elif lbl_vis == "abandon":
                di_tepi = (rect_blok.y1 < 64.0) or (rect_blok.y0 > tinggi_hal - 55.0)
                if di_tepi and len(teks_blok_mentah_cek) < 90:
                    jml_dilindungi += 1
                    continue

        # Lindungi label teks pendek di dalam Diagram Vektor (mis. Gambar 2-6 aturan Datalog)
        if kotak_diagram_vektor and not adalah_prosa_utuh and not adalah_caption and len(lines) <= 4 and len(teks_blok_mentah_cek) < 130:
            luas_blk_v = max(1.0, rect_blok.get_area())
            di_dalam_diagram = any(
                not (rect_blok & r_diag).is_empty and ((rect_blok & r_diag).get_area() / luas_blk_v) >= 0.50
                for r_diag, _ in kotak_diagram_vektor
            )
            if di_dalam_diagram:
                jml_dilindungi += 1
                continue

        baris_mentah = []
        baris_dengan_placeholder = []
        tokens_inline = []
        indeks_mono_set = set()

        ukuran_spans = []
        warna_spans = {}
        nama_font_spans = {}
        panjang_bold, panjang_italic, panjang_mono, panjang_math, panjang_sans, panjang_total = 0, 0, 0, 0, 0, 0
        x0_baris, x1_baris, y0_baris = [], [], []

        for ln in lines:
            teks_ln_mentah = ""
            for sp in ln.get("spans", []):
                t = sp.get("text", "")
                teks_ln_mentah += t
                t_strip = t.strip()
                if not t_strip:
                    continue
                n = len(t_strip)
                panjang_total += n
                ukuran_spans.append((sp.get("size", 10.0), n))

                c_int = sp.get("color", 0)
                warna_spans[c_int] = warna_spans.get(c_int, 0) + n

                fn_pendek = (sp.get("font") or "").split("+")[-1]
                nama_font_spans[fn_pendek] = nama_font_spans.get(fn_pendek, 0) + n

                if is_span_bold(sp):
                    panjang_bold += n
                if is_span_italic(sp):
                    panjang_italic += n
                if is_span_monospace(sp):
                    panjang_mono += n
                if is_span_math_font(sp) or fn_pendek in font_notasi_auto:
                    panjang_math += n
                elif not is_span_monospace(sp) and is_span_sans(sp):
                    panjang_sans += n

            if teks_ln_mentah.strip():
                baris_mentah.append(teks_ln_mentah.rstrip())
                lb = ln.get("bbox", b["bbox"])
                x0_baris.append(lb[0])
                x1_baris.append(lb[2])
                y0_baris.append(lb[1])

        if not baris_mentah or panjang_total == 0:
            continue

        rasio_mono = panjang_mono / max(1, panjang_total)
        rasio_math = panjang_math / max(1, panjang_total)
        indent_bervariasi = len(x0_baris) >= 3 and len({round(x / 4.0) for x in x0_baris}) >= 3

        # 2. Lewati 100% Blok Kode Pemrograman ATAU Blok Rumus Matematika/Fisika/Kimia!
        teks_sel_kecil = " ".join(baris_mentah).strip().lower() if b.get("is_table_cell", False) else ""
        if not (teks_sel_kecil and teks_sel_kecil in KAMUS_SEL_TABEL_CS and KAMUS_SEL_TABEL_CS[teks_sel_kecil] != teks_sel_kecil):
            if apakah_blok_kode(baris_mentah, rasio_mono=rasio_mono, indent_bervariasi=indent_bervariasi):
                jml_dilindungi += 1
                continue
        if apakah_blok_rumus_sains(baris_mentah, rasio_math_font=rasio_math):
            jml_dilindungi += 1
            continue

        bold_dominan = (panjang_bold / panjang_total) > 0.55
        italic_dominan = (panjang_italic / panjang_total) > 0.55
        sans_dominan = (panjang_sans / panjang_total) > 0.50

        # Pass 2: Susun teks beserta pengunci monospace inline + tag <i>, <b>, <sup>, <sub>!
        for ln in lines:
            # Hitung ukuran & garis dasar (baseline y) dominan pada baris ini untuk mendeteksi <sup> / <sub>!
            spans_ln = [sp for sp in ln.get("spans", []) if sp.get("text", "").strip()]
            if not spans_ln:
                continue
            sp_terbesar = max(spans_ln, key=lambda s: len(s.get("text", "").strip()))
            size_baris = max(sp.get("size", 10.0) for sp in spans_ln)
            origin_y_baris = sp_terbesar.get("origin", (0.0, ln["bbox"][3]))[1]

            potongan_ln = []
            prev_sp_x1 = None
            prev_sp_akhir_spasi = True
            for sp in ln.get("spans", []):
                t = sp.get("text", "")
                if not t:
                    continue
                if not t.strip():
                    potongan_ln.append(t)
                    prev_sp_akhir_spasi = True
                    continue

                sp_x0 = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[0]
                sp_x1 = sp.get("bbox", (0.0, 0.0, 0.0, 0.0))[2]
                kiri = len(t) - len(t.lstrip())
                kanan = len(t) - len(t.rstrip())
                spasi_kiri = t[:kiri]
                spasi_kanan = t[len(t) - kanan:] if kanan else ""
                # Sisipkan spasi pemisah bila dua span hasil penggabungan inline memiliki jarak horizontal jelas (>= 1.8pt)
                if prev_sp_x1 is not None and not prev_sp_akhir_spasi and not spasi_kiri and (sp_x0 - prev_sp_x1) >= 1.8:
                    spasi_kiri = " "
                prev_sp_x1 = sp_x1
                prev_sp_akhir_spasi = bool(spasi_kanan)
                inti = bersihkan_simbol(t.strip())
                fn_pendek = (sp.get("font") or "").split("+")[-1]

                # Deteksi Superscript (pangkat `2^53`/footnote) & Subscript (rumus kimia/indeks) SEBELUM cek mono/math
                # agar pangkat berfont math/mono tidak pernah luruh menjadi angka biasa (`253`)!
                sp_size = sp.get("size", size_baris)
                sp_y = sp.get("origin", (0.0, origin_y_baris))[1]
                dy = sp_y - origin_y_baris
                is_sup = config.PAKAI_HTMLBOX and len(inti) <= 16 and (
                    (sp_size <= size_baris * 0.90 and dy <= -1.2)
                    or (dy <= -2.2 and sp_size <= size_baris * 0.98)
                )
                is_sub = config.PAKAI_HTMLBOX and len(inti) <= 16 and (
                    (sp_size <= size_baris * 0.90 and dy >= 1.2)
                    or (dy >= 2.2 and sp_size <= size_baris * 0.98)
                )

                sp_mono = is_span_monospace(sp)
                sp_math = is_span_math_font(sp) or (fn_pendek in font_notasi_auto)
                if (sp_mono or sp_math) and rasio_mono < 0.55:
                    idx_tok = len(tokens_inline)
                    tokens_inline.append(inti)
                    # Hanya span Monospace murni yang dibungkus <code> (PubMono); simbol Math dibiarkan memakai fallback PubMath!
                    if sp_mono and not sp_math:
                        indeks_mono_set.add(idx_tok)
                    tok_ph = f"[[KODE_{idx_tok}]]"
                    if is_sup:
                        tok_ph = f"<sup>{tok_ph}</sup>"
                    elif is_sub:
                        tok_ph = f"<sub>{tok_ph}</sub>"
                    potongan_ln.append(f"{spasi_kiri}{tok_ph}{spasi_kanan}")
                    continue

                if is_sup:
                    inti = f"<sup>{inti}</sup>"
                elif is_sub:
                    inti = f"<sub>{inti}</sub>"
                else:
                    sp_bold = is_span_bold(sp) and not bold_dominan
                    sp_ital = is_span_italic(sp) and not italic_dominan
                    if config.PAKAI_HTMLBOX and sp_bold and sp_ital and len(inti) <= 80:
                        inti = f"<b><i>{inti}</i></b>"
                    elif config.PAKAI_HTMLBOX and sp_ital and len(inti) <= 80:
                        inti = f"<i>{inti}</i>"
                    elif config.PAKAI_HTMLBOX and sp_bold and len(inti) <= 80:
                        inti = f"<b>{inti}</b>"
                potongan_ln.append(f"{spasi_kiri}{inti}{spasi_kanan}")

            gab_ln = "".join(potongan_ln).strip()
            if gab_ln:
                baris_dengan_placeholder.append(gab_ln)

        teks_gabung_aman = "\n".join(baris_dengan_placeholder)
        teks_input = re.sub(r"(\w)-\n(\w)", r"\1\2", teks_gabung_aman)
        teks_input = bersihkan_simbol(re.sub(r"\s+", " ", teks_input).strip())
        teks_input = re.sub(r"</i>\s+<i>", " ", teks_input)
        teks_input = re.sub(r"</b>\s+<b>", " ", teks_input)

        teks_kunci = pulihkan_kode_inline(teks_input, tokens_inline, indeks_mono=None)

        # Jika blok adalah sel tabel pendek CS (mis. "Right" di Tabel 6.1, "number"/"string" di Tabel 7.1),
        # kunci langsung terjemahan bakunya agar "Right" tidak pernah menjadi "Benar" dan "string" tidak menjadi "tali"!
        if b.get("is_table_cell", False) and config.KONTEKS_BIDANG_AKTIF.get("bidang") in ("Pemrograman & Ilmu Komputer", "Akademik Umum"):
            polos_sel = re.sub(r"</?(?:i|b|sup|sub|code)>", "", teks_kunci).strip().lower()
            if polos_sel in KAMUS_SEL_TABEL_CS:
                terj_sel = KAMUS_SEL_TABEL_CS[polos_sel]
                if terj_sel == polos_sel:
                    # Biarkan sel tipe kode murni ('number', 'string', 'Terminal') utuh tanpa menyentuhnya!
                    jml_dilindungi += 1
                    continue
                idx_sel = len(tokens_inline)
                tokens_inline.append(terj_sel)
                teks_input = f"[[KODE_{idx_sel}]]"
                teks_kunci = terj_sel

        if not teks_kunci or teks_kunci.isdigit() or (not b.get("is_table_cell", False) and not perlu_diterjemahkan(teks_input)):
            continue

        x0, y0, x1, y1 = b["bbox"]
        teks_polos = re.sub(r"</?(?:i|b|sup|sub|code)[^>]*>", "", teks_kunci).strip()

        # Lewati daftar kota penerbit berpemisah peluru/titik tengah (mis. "Beijing • Boston • Farnham • Sebastopol • Tokyo")
        # agar huruf akhir nama kota tidak pernah terpotong redaksi!
        if len(baris_mentah) == 1 and (teks_polos.count("•") + teks_polos.count("·")) >= 2:
            seg_kota = [s.strip() for s in re.split(r"[•·]", teks_polos) if s.strip()]
            if seg_kota and all(1 <= len(s.split()) <= 3 and s[:1].isupper() for s in seg_kota):
                continue

        # Lewati nomor halaman & running header/footer di tepi atas/bawah halaman
        # (termasuk header halaman ganjil O'Reilly seperti "Reliability | 7", "Preface | xiii", "Summary | 22")
        # agar tidak terpotong ("Penganta", "Keandal", "Ringka") atau menghalangi sambungan lintas halaman!
        if (y1 < min(64.0, tinggi_hal * 0.098) or y0 > tinggi_hal - min(54.0, tinggi_hal * 0.085)) and len(baris_mentah) == 1 and len(teks_polos) <= 75:
            y_mid_hdr = (y0 + y1) / 2.0
            sejajar_no_hal = any(abs(y_mid_hdr - yn) <= 6.5 for yn in y_nomor_halaman_tepi)
            if (
                len(teks_polos) <= 6 and re.match(r"^[ivxlcdmIVXLCDM0-9\-\s.]+$", teks_polos)
                or "•" in teks_polos
                or "|" in teks_polos
                or re.match(r"^(?:chapter|bab|part|bagian|section)\s+\d+", teks_polos, re.IGNORECASE)
                or (teks_polos.isupper() and len(teks_polos) <= 45)
                or sejajar_no_hal
            ):
                continue

        jml_baris = len(baris_mentah)
        font_asli = sum(sz * w for sz, w in ukuran_spans) / panjang_total
        fontname = pilih_font_pdf(sans_dominan, bold_dominan, italic_dominan)
        nama_font_dominan = max(nama_font_spans.items(), key=lambda kv: kv[1])[0] if nama_font_spans else ""
        keluarga_css = cocokkan_keluarga_font_css(nama_font_dominan, sans_dominan)

        # Ukur rasio line-height asli dari jarak vertikal antar-baris PDF!
        if len(y0_baris) >= 2:
            jarak_list = [y0_baris[k + 1] - y0_baris[k] for k in range(len(y0_baris) - 1) if y0_baris[k + 1] > y0_baris[k] + 2.0]
            line_height_asli = (sum(jarak_list) / len(jarak_list)) / max(6.0, font_asli) if jarak_list else 1.15
            line_height_asli = max(1.06, min(1.38, line_height_asli))
        else:
            line_height_asli = 1.15

        warna_int_dominan = max(warna_spans.items(), key=lambda kv: kv[1])[0] if warna_spans else 0
        warna_pdf = fitz.sRGB_to_pdf(warna_int_dominan)

        indentasi = 0.0
        if jml_baris >= 2:
            x0_utama = min(x0_baris[1:])
            selisih_indent = x0_baris[0] - x0_utama
            if 6.0 <= selisih_indent <= 36.0:
                indentasi = round(selisih_indent, 1)
                x0 = min(x0, x0_utama)

        if jml_baris >= 2 and len(teks_polos) > 70 and not bold_dominan:
            semua_font_isi.append(font_asli)

        daftar_blok.append({
            "bbox": (x0, y0, x1, y1),
            "bbox_asli": tuple(b["bbox"]),
            "x0_baris": x0_baris,
            "x1_baris": x1_baris,
            "kunci": teks_kunci,
            "teks_input": teks_input,
            "tokens": tokens_inline,
            "indeks_mono": indeks_mono_set,
            "jml_baris": jml_baris,
            "font_asli": font_asli,
            "line_height": line_height_asli,
            "fontname": fontname,
            "keluarga_css": keluarga_css,
            "sans_dominan": sans_dominan,
            "bold_dominan": bold_dominan,
            "italic_dominan": italic_dominan,
            "warna": warna_pdf,
            "indentasi": indentasi,
            "align": fitz.TEXT_ALIGN_LEFT,
            "kolom": 0,
            "is_list_item": b.get("is_list_item", False),
            "is_table_cell": b.get("is_table_cell", False),
        })

    # Urutkan sesuai tata letak 1 Kolom atau 2 Kolom (hanya izinkan 2-kolom bila DNA buku memang multi-kolom!)
    daftar_blok, is_dua_kolom = urutkan_dan_kelompokkan_kolom(
        daftar_blok, lebar_hal, izinkan_dua_kolom=bool(dna_buku.get("is_multi_kolom", False))
    )
    median_font_isi = sorted(semua_font_isi)[len(semua_font_isi) // 2] if semua_font_isi else 10.5

    margin_per_kolom = {}  # kolom -> {"x0": [], "x1": []}
    for blk in daftar_blok:
        x0, y0, x1, y1 = blk["bbox"]
        jml_baris = blk["jml_baris"]
        lebar_blok = x1 - x0
        tengah_blok = (x0 + x1) / 2.0
        tengah_hal = lebar_hal / 2.0
        teks_polos = re.sub(r"</?(?:i|b|sup|sub)>", "", blk["kunci"])

        baris_simetris = True
        if len(blk["x0_baris"]) >= 2:
            tengah_per_baris = [(a + c) / 2.0 for a, c in zip(blk["x0_baris"], blk["x1_baris"])]
            if max(tengah_per_baris) - min(tengah_per_baris) > 14.0:
                baris_simetris = False

        ciri_judul = (
            blk["bold_dominan"]
            or blk["font_asli"] > median_font_isi + 1.2
            or teks_polos.isupper()
            or jml_baris == 1
        )
        is_centered = (
            not blk.get("is_list_item", False)
            and not blk.get("is_table_cell", False)
            and blk["kolom"] == 0
            and jml_baris <= 3
            and lebar_blok < lebar_hal * 0.68
            and abs(tengah_blok - tengah_hal) < 14.0
            and baris_simetris
            and ciri_judul
            and blk["indentasi"] == 0.0
        )

        if blk.get("is_list_item", False) or blk.get("is_table_cell", False):
            blk["align"] = fitz.TEXT_ALIGN_LEFT
        elif is_centered:
            blk["align"] = fitz.TEXT_ALIGN_CENTER
        elif jml_baris >= 2 and len(teks_polos) > 75 and not ciri_judul:
            blk["align"] = fitz.TEXT_ALIGN_JUSTIFY
            mk = margin_per_kolom.setdefault(blk["kolom"], {"x0": [], "x1": []})
            mk["x0"].append(x0)
            mk["x1"].append(x1)
        else:
            blk["align"] = fitz.TEXT_ALIGN_LEFT
            if jml_baris >= 2 and not ciri_judul:
                mk = margin_per_kolom.setdefault(blk["kolom"], {"x0": [], "x1": []})
                mk["x0"].append(x0)

    # Selaraskan margin kiri & kanan PER KOLOM (aman untuk jurnal 2 kolom & tidak menyentuh sel tabel!)
    for kol, mk in margin_per_kolom.items():
        if len(mk["x0"]) >= 2:
            m_kiri = sorted(mk["x0"])[len(mk["x0"]) // 4]
            m_kanan = sorted(mk["x1"])[(len(mk["x1"]) * 3) // 4] if len(mk["x1"]) >= 2 else None
            for blk in daftar_blok:
                if blk.get("is_table_cell", False):
                    continue
                if blk["kolom"] == kol and blk["align"] in (fitz.TEXT_ALIGN_JUSTIFY, fitz.TEXT_ALIGN_LEFT) and not blk["bold_dominan"]:
                    bx0, by0, bx1, by1 = blk["bbox"]
                    if abs(bx0 - m_kiri) <= 14.0:
                        bx0 = min(bx0, m_kiri)
                    if m_kanan and blk["align"] == fitz.TEXT_ALIGN_JUSTIFY and abs(bx1 - m_kanan) <= 18.0:
                        bx1 = max(bx1, m_kanan)
                    blk["bbox"] = (bx0, by0, bx1, by1)

    halaman_scan = (len(daftar_blok) == 0 and jml_dilindungi == 0 and jml_gambar >= 1)
    return daftar_blok, jml_dilindungi, halaman_scan, is_dua_kolom


def konversi_sup_sub_ke_teks_polos(teks):
    """Konversi <sup>/<sub> ke karakter Unicode pangkat/indeks (atau `^`) agar fallback teks polos TIDAK meluruhkan `2<sup>53</sup>` jadi `253`!"""
    peta_sup = str.maketrans("0123456789+-=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ")
    peta_sub = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")

    def _ganti_sup(m):
        isi = m.group(1).strip()
        if isi and all(c in "0123456789+-=()n" for c in isi):
            return isi.translate(peta_sup)
        return f"^{isi}"

    def _ganti_sub(m):
        isi = m.group(1).strip()
        if isi and all(c in "0123456789+-=()" for c in isi):
            return isi.translate(peta_sub)
        return f"_{isi}"

    s = re.sub(r"<sup>(.*?)</sup>", _ganti_sup, teks, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<sub>(.*?)</sub>", _ganti_sub, s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"(</?(?:i|b|code)[^>]*>|\x01CODE_(?:OPEN|CLOSE)\x02)", "", s, flags=re.IGNORECASE)
    return s


def hitung_batas_bawah_aman(kotak_terlindungi, batas_hal, idx_blok, daftar_blok, daftar_batas_kanan=None):
    """
    Hitung batas bawah vertikal aman TANPA PERNAH menabrak blok di bawahnya:
      - Memeriksa semua blok lain di `daftar_blok` dengan syarat `by0 > y0 + 2.5` (BUKAN `by0 > y1 - 1.5` yang dulu
        melewatkan baris tetangga yang descender-nya bersinggungan sehingga teks bertumpuk masif!).
      - Memeriksa semua blok terlindungi (kode, rumus, diagram, bullet, gambar) di `kotak_terlindungi`.
    """
    blk_kini = daftar_blok[idx_blok]
    x0, y0, x1, y1 = blk_kini["bbox"]
    x_kanan_kini = daftar_batas_kanan[idx_blok] if daftar_batas_kanan else x1
    is_sel_tabel = blk_kini.get("is_table_cell", False)
    is_daftar = blk_kini.get("is_list_item", False)
    batas_bawah = y1 + (2.5 if is_sel_tabel else (4.0 if is_daftar else 9.0))

    for j, blk_lain in enumerate(daftar_blok):
        if j == idx_blok:
            continue
        bx0, by0, bx1, by1 = blk_lain["bbox"]
        # Blok di bawah adalah blok yang titik atasnya benar-benar di bawah titik atas blok kini (> 2.5pt)
        if by0 <= y0 + 2.5:
            continue
        # Jika dua blok sejajar pada baris yang sama (pusat Y berdekatan), abaikan untuk batas bawah
        y_mid_kini = (y0 + y1) / 2.0
        y_mid_lain = (by0 + by1) / 2.0
        if y_mid_lain <= y_mid_kini + 2.5 and by0 < y0 + 5.0:
            continue
        bx_kanan = daftar_batas_kanan[j] if daftar_batas_kanan else bx1
        tumpang_x = min(x_kanan_kini, bx_kanan) - max(x0, bx0)
        if tumpang_x > 2.0 or (is_daftar and not is_sel_tabel and blk_lain.get("kolom", 0) == blk_kini.get("kolom", 0)):
            batas_bawah = min(batas_bawah, max(y0 + 6.5, by0 - 0.8))

    for r_prot in kotak_terlindungi:
        bx0, by0, bx1, by1 = r_prot.x0, r_prot.y0, r_prot.x1, r_prot.y1
        if by0 <= y0 + 2.5:
            continue
        tumpang_x = min(x_kanan_kini, bx1) - max(x0, bx0)
        if tumpang_x > 4.0:
            batas_bawah = min(batas_bawah, max(y0 + 6.5, by0 - 1.2))

    return max(y0 + 6.5, min(batas_hal.y1 - 2.0, batas_bawah))


def hitung_batas_kanan_aman(kotak_terlindungi, batas_hal, idx_blok, daftar_blok):
    """
    Hitung batas horizontal aman `(x_kiri, x_kanan)` bagi setiap blok:
      - Mencegah sel tabel Kolom 1 menabrak Kolom 2!
      - Memperluas judul rata-tengah (`CENTER`) secara simetris kiri-kanan selama ruang di kiri & kanan kosong!
      - Memberi ruang napas ke kanan pada bullet list & baris pendek selama tidak menabrak tetangga!
    """
    blk_kini = daftar_blok[idx_blok]
    x0, y0, x1, y1 = blk_kini["bbox"]
    x_tetangga_kiri = 28.0
    x_tetangga_kanan = batas_hal.x1 - 28.0

    for j, blk_lain in enumerate(daftar_blok):
        if j == idx_blok:
            continue
        bx0, by0, bx1, by1 = blk_lain["bbox"]
        tumpang_y = min(y1, by1) - max(y0, by0)
        if tumpang_y > 2.5:
            if bx0 >= x1 - 1.5:
                x_tetangga_kanan = min(x_tetangga_kanan, bx0 - 3.0)
            if bx1 <= x0 + 1.5:
                x_tetangga_kiri = max(x_tetangga_kiri, bx1 + 3.0)

    for r_prot in kotak_terlindungi:
        bx0, by0, bx1, by1 = r_prot.x0, r_prot.y0, r_prot.x1, r_prot.y1
        tumpang_y = min(y1, by1) - max(y0, by0)
        if tumpang_y > 2.5:
            if bx0 >= x1 + 0.5:
                x_tetangga_kanan = min(x_tetangga_kanan, bx0 - 3.0)
            if bx1 <= x0 - 0.5:
                x_tetangga_kiri = max(x_tetangga_kiri, bx1 + 3.0)

    if blk_kini["align"] == fitz.TEXT_ALIGN_CENTER and blk_kini["kolom"] == 0:
        # Perluas judul rata-tengah secara simetris agar judul lebih panjang tidak terpotong atau bertabrakan!
        ruang_kiri = max(0.0, x0 - x_tetangga_kiri)
        ruang_kanan = max(0.0, x_tetangga_kanan - x1)
        ekspansi = min(48.0, ruang_kiri, ruang_kanan)
        return max(6.0, x0 - ekspansi), min(batas_hal.x1 - 6.0, x1 + ekspansi)

    if blk_kini.get("is_table_cell", False):
        target_lebar = max(x1 + 55.0, x0 + 36.0)
        return x0, max(x1 + 1.5, min(x_tetangga_kanan, target_lebar))
    if blk_kini.get("is_list_item", False):
        return x0, max(x1 + 1.5, x_tetangga_kanan)
    if blk_kini["jml_baris"] == 1 and blk_kini["align"] == fitz.TEXT_ALIGN_LEFT and blk_kini["kolom"] == 0:
        return x0, max(x1 + 1.5, min(x_tetangga_kanan, x1 + 54.0))
    return x0, min(batas_hal.x1 - 6.0, max(x1 + 1.5, min(x_tetangga_kanan, x0 + 32.0)))


def siapkan_html_aman(teks_terjemahan):
    """
    Konversi string terjemahan menjadi HTML aman & seimbang mendukung <i>, <b>, <sup>, <sub>, <code>.
    Juga memperbaiki tag HTML yang diberi spasi liar oleh Google/Lingva (mis. `< i >`, `</ sub >`, `< /b >`)!
    """
    s = teks_terjemahan
    # Dukungan mundur untuk cache lama yang masih memakai \x01CODE_OPEN\x02
    s = s.replace("\x01CODE_OPEN\x02", "<code>").replace("\x01CODE_CLOSE\x02", "</code>")

    # Tangkap tag pembuka & penutup bahkan jika mesin translate menyisipkan spasi liar seperti `< i >` atau `</ sub >`
    pola_tag = [
        (r"<\s*(?:i|em)\s*>", "\x01I_O\x02"),
        (r"<\s*/\s*(?:i|em)\s*>", "\x01I_C\x02"),
        (r"<\s*(?:b|strong)\s*>", "\x01B_O\x02"),
        (r"<\s*/\s*(?:b|strong)\s*>", "\x01B_C\x02"),
        (r"<\s*sup\s*>", "\x01SUP_O\x02"),
        (r"<\s*/\s*sup\s*>", "\x01SUP_C\x02"),
        (r"<\s*sub\s*>", "\x01SUB_O\x02"),
        (r"<\s*/\s*sub\s*>", "\x01SUB_C\x02"),
        (r"<\s*code\s*>", "\x01CODE_O\x02"),
        (r"<\s*/\s*code\s*>", "\x01CODE_C\x02"),
    ]
    for pola, marker in pola_tag:
        s = re.sub(pola, marker, s, flags=re.IGNORECASE)

    # Escape semua `<`, `>`, `&` asli di dalam teks (mis. operator `x < 0` atau `a & b`)
    s = html_lib.escape(s, quote=False)

    # Pulihkan hanya tag yang jumlah pembuka & penutupnya seimbang
    for o_tok, c_tok, buka_html, tutup_html in [
        ("\x01I_O\x02", "\x01I_C\x02", "<i>", "</i>"),
        ("\x01B_O\x02", "\x01B_C\x02", "<b>", "</b>"),
        ("\x01SUP_O\x02", "\x01SUP_C\x02", "<sup>", "</sup>"),
        ("\x01SUB_O\x02", "\x01SUB_C\x02", "<sub>", "</sub>"),
        ("\x01CODE_O\x02", "\x01CODE_C\x02", '<code style="font-family:PubMono, monospace; font-size:0.93em;">', "</code>"),
    ]:
        if s.count(o_tok) == s.count(c_tok):
            s = s.replace(o_tok, buka_html).replace(c_tok, tutup_html)
        else:
            s = s.replace(o_tok, "").replace(c_tok, "")

    return s


def warna_pdf_ke_hex(warna_tuple):
    r = max(0, min(255, int(round(warna_tuple[0] * 255))))
    g = max(0, min(255, int(round(warna_tuple[1] * 255))))
    b = max(0, min(255, int(round(warna_tuple[2] * 255))))
    return f"#{r:02x}{g:02x}{b:02x}"


def tulis_blok_rapi(page, daftar_blok, hasil_semua):
    batas_hal = page.rect
    semua_kotak_mentah = page.get_text("blocks")

    # Identifikasi kotak-kotak yang DILINDUNGI (tidak diterjemahkan: kode, rumus, diagram, gambar, header/footer)
    # agar blok hasil terjemahan tidak pernah menabrak atau menggunting huruf blok terlindungi!
    rect_blok_terjemah = [fitz.Rect(blk["bbox"]) for blk in daftar_blok]
    kotak_terlindungi = []
    for b_raw in semua_kotak_mentah:
        r_raw = fitz.Rect(b_raw[:4]) & batas_hal
        if r_raw.is_empty:
            continue
        tumpang_dengan_terjemah = any(
            not (r_raw & rt).is_empty and ((r_raw & rt).get_area() / max(1.0, min(r_raw.get_area(), rt.get_area()))) >= 0.45
            for rt in rect_blok_terjemah
        )
        if not tumpang_dengan_terjemah:
            kotak_terlindungi.append(r_raw)

    batas_horiz = [hitung_batas_kanan_aman(kotak_terlindungi, batas_hal, i, daftar_blok) for i in range(len(daftar_blok))]
    daftar_batas_kiri = [h[0] for h in batas_horiz]
    daftar_batas_kanan = [h[1] for h in batas_horiz]
    daftar_batas_bawah = [
        hitung_batas_bawah_aman(kotak_terlindungi, batas_hal, i, daftar_blok, daftar_batas_kanan=daftar_batas_kanan)
        for i in range(len(daftar_blok))
    ]

    # Bangun seluruh kotak tujuan tulis dan jalankan PENJAGA ANTI-TABRAKAN BERPASANGAN (Pairwise Collision Guard)
    # sehingga secara matematis MUSTAHIL ada dua blok terjemahan yang saling tumpang tindih!
    daftar_rect_tulis = []
    for idx_b, blk in enumerate(daftar_blok):
        x0, y0, x1, y1 = blk["bbox"]
        xk = daftar_batas_kiri[idx_b]
        xr = min(batas_hal.x1 - 6.0, daftar_batas_kanan[idx_b])
        yb = daftar_batas_bawah[idx_b]
        r_tulis = fitz.Rect(xk, max(0.0, y0 - 0.8), max(xk + 14.0, xr), max(y0 + 6.5, yb)) & batas_hal
        daftar_rect_tulis.append(r_tulis)

    for i in range(len(daftar_rect_tulis)):
        ri = daftar_rect_tulis[i]
        if ri.is_empty:
            continue
        for j in range(len(daftar_rect_tulis)):
            if i == j:
                continue
            rj = daftar_rect_tulis[j]
            if rj.is_empty:
                continue
            irisan = ri & rj
            if irisan.is_empty or irisan.width <= 1.5 or irisan.height <= 1.5:
                continue
            # Jika blok i berada di atas blok j, potong batas bawah blok i tepat sebelum tepi atas blok j!
            if ri.y0 < rj.y0 - 2.0:
                ri.y1 = max(ri.y0 + 6.0, rj.y0 - 0.8)
            # Jika sejajar secara vertikal dan blok i di kiri blok j, potong batas kanan blok i sebelum blok j!
            elif ri.x0 < rj.x0 - 2.0 and abs(ri.y0 - rj.y0) <= 6.0:
                ri.x1 = max(ri.x0 + 10.0, rj.x0 - 2.0)

    # Redaksi presisi (padding kecil 0.35pt agar TIDAK menggunting huruf terakhir blok tetangga seperti "Boston" -> "Bostoi"!)
    for blk in daftar_blok:
        x0, y0, x1, y1 = blk["bbox"]
        ax0, ay0, ax1, ay1 = blk.get("bbox_asli", blk["bbox"])
        rx0, ry0, rx1, ry1 = min(x0, ax0), min(y0, ay0), max(x1, ax1), max(y1, ay1)
        rect_hapus = fitz.Rect(rx0 - 0.35, ry0 - 0.35, rx1 + 0.35, ry1 + 0.5) & batas_hal
        if not rect_hapus.is_empty and not rect_hapus.is_infinite:
            page.add_redact_annot(rect_hapus, fill=None)
    page.apply_redactions(
        images=fitz.PDF_REDACT_IMAGE_NONE,
        graphics=fitz.PDF_REDACT_LINE_ART_NONE
    )

    for blk, hasil_id, rect_tulis in zip(daftar_blok, hasil_semua, daftar_rect_tulis):
        if rect_tulis.is_empty or rect_tulis.is_infinite or rect_tulis.width < 10.0 or rect_tulis.height < 4.0:
            x0, y0, x1, y1 = blk["bbox"]
            rect_tulis = fitz.Rect(x0, y0, max(x0 + 24.0, x1), max(y0 + 8.0, y1 + 1.5)) & batas_hal
        if rect_tulis.is_empty or rect_tulis.is_infinite:
            continue

        ukuran_awal = min(26.0, max(6.5, blk["font_asli"]))

        if config.PAKAI_HTMLBOX:
            if blk["align"] == fitz.TEXT_ALIGN_CENTER:
                perataan_css = "center"
            elif blk["align"] == fitz.TEXT_ALIGN_JUSTIFY:
                perataan_css = "justify"
            else:
                perataan_css = "left"

            gaya_dasar = [
                f"font-family:{blk['keluarga_css']}",
                f"font-size:{ukuran_awal:.2f}pt",
                f"line-height:{blk['line_height']:.2f}",
                f"text-align:{perataan_css}",
                f"color:{warna_pdf_ke_hex(blk['warna'])}",
                "margin:0",
                "padding:0",
            ]
            if blk["bold_dominan"]:
                gaya_dasar.append("font-weight:bold")
            if blk["italic_dominan"]:
                gaya_dasar.append("font-style:italic")
            if blk["indentasi"] > 0:
                gaya_dasar.append(f"text-indent:{blk['indentasi']:.1f}pt")

            isi_html = f'<div style="{"; ".join(gaya_dasar)}">{siapkan_html_aman(hasil_id)}</div>'
            sisa_tinggi, _ = page.insert_htmlbox(
                rect_tulis,
                isi_html,
                css=FONT_CSS_BASE if FONT_ARCHIVE else None,
                archive=FONT_ARCHIVE,
                scale_low=0,
            )
            if sisa_tinggi >= 0:
                continue

        # Fallback ke insert_textbox (pertahankan pangkat Unicode `2⁵³`, JANGAN luruhkan jadi `253`!)
        teks_polos = konversi_sup_sub_ke_teks_polos(hasil_id)
        teks_tulis = ("     " + teks_polos) if blk["indentasi"] > 0 else teks_polos
        ukuran_font = ukuran_awal
        ukuran_min = max(4.5, ukuran_awal * 0.50)
        while ukuran_font >= ukuran_min:
            sisa = page.insert_textbox(
                rect_tulis, teks_tulis, fontsize=ukuran_font, fontname=blk["fontname"],
                lineheight=blk["line_height"], align=blk["align"], color=blk["warna"]
            )
            if sisa >= 0:
                break
            ukuran_font -= 0.35


# Penerjemah Daftar Isi / Bookmark PDF (TOC)

def terjemahkan_daftar_isi_pdf(doc, cache, file_cache):
    try:
        toc = doc.get_toc()
    except Exception:
        return
    if not toc:
        return

    entri_bersih = []
    daftar_item_toc = []
    for lvl, judul_mentah, hal in toc:
        judul = html_lib.unescape(judul_mentah or "").replace("\xa0", " ")
        judul = bersihkan_simbol(re.sub(r"\s+", " ", judul).strip())
        entri_bersih.append([lvl, judul, hal])
        if len(judul) >= 3 and perlu_diterjemahkan(judul) and not apakah_blok_kode([judul]):
            daftar_item_toc.append({
                "kunci": judul,
                "teks_input": judul,
                "tokens": [],
                "indeks_mono": None,
            })

    if not daftar_item_toc:
        doc.set_toc(entri_bersih)
        return

    perlu_api = any(it["kunci"] not in cache for it in daftar_item_toc)
    print(f"[*] Merapikan & menerjemahkan Daftar Isi / Bookmark PDF ({len(toc)} entri)...", flush=True)
    terjemahkan_daftar_item(daftar_item_toc, cache)
    if perlu_api:
        simpan_cache(file_cache, cache)

    for entri in entri_bersih:
        judul_asli = entri[1]
        if judul_asli in cache:
            judul_id = konversi_sup_sub_ke_teks_polos(cache[judul_asli]).strip()
            if judul_id:
                entri[1] = judul_id

    try:
        doc.set_toc(entri_bersih)
    except Exception:
        pass


