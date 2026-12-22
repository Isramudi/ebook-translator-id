"""Utilitas perlindungan kode inline, pembersihan teks/markup, pemecah kalimat, dan cache atomic."""

import json
import os
import random
import re
import time

from terjemah_pdf_pkg import config
from terjemah_pdf_pkg.patterns import (
    AKRONIM_TEKNIS,
    FRASA_TERKUNCI_CS,
    KATA_UMUM_INGGRIS,
    KOREKSI_POST_EDIT_CS,
    RE_AKSARA_NON_LATIN,
    RE_AKRONIM_TI_CASE,
    RE_BACKTICK_KODE,
    RE_CACHE_REGRESI_BUSUK,
    RE_EMAIL_URL_HEADER,
    RE_GIBBERISH_KAPITAL,
    RE_HALUSINASI_RALAT,
    RE_INLINE_KODE,
    RE_NAMA_DAN_ISTILAH_KUNCI,
    RE_RUMUS_KIMIA_INLINE,
    SINGKATAN_TITIK,
    apakah_teks_kode_murni,
    sub_preserve_case,
)

def lindungi_kode_inline(teks, token_awal=None):
    """
    Kunci seluruh kode inline, keyword backtick (`try` -> try tanpa backtick mentah!), nama bahasa/tokoh,
    frasa teknis baku CS (dengan preserve-case!), rumus kimia, & angka Romawi menjadi placeholder netral `[[KODE_i]]`!
    Dengan cara ini, Google Translate TIDAK PERNAH BISA mengubah "statis" -> "statistik", `try` -> `coba`, atau `downcasts` -> `downdown`!
    """
    mapping = list(token_awal) if token_awal else []

    def simpan_token(nilai_asli):
        idx = len(mapping)
        mapping.append(nilai_asli)
        return f"[[KODE_{idx}]]"

    def ganti(m):
        tok = m.group(0)
        if re.match(r"^\[\[(?:KODE|TAGKODE)_\d+\]\]$", tok):
            return tok
        if "(" in tok and not ("_" in tok or "." in tok):
            nama_fn = tok.split("(", 1)[0]
            isi_arg = tok.split("(", 1)[1].rstrip(")")
            if nama_fn.lower() in KATA_UMUM_INGGRIS or (" " in isi_arg and "," not in isi_arg and len(isi_arg) > 15):
                return tok
        return simpan_token(tok)

    # 0. Kunci angka Romawi penomoran bab di awal baris (mis. "I. ", "II. ", "III. ", "IV. ")
    teks_aman = re.sub(r"^(?:[IVX]{1,5}\.)(?=\s+)", ganti, teks)

    # 0a. Kunci alamat email (orders@itrevolution.net), URL, & header email (From:/To:/Cc:/Subject:) secara universal!
    teks_aman = RE_EMAIL_URL_HEADER.sub(ganti, teks_aman)

    # 0a2. Kunci nama tokoh, perusahaan, & lokasi hasil Auto-NER Tahap 1 secara CASE-SENSITIVE!
    #      Mencegah 'Dick' -> kata kasar, 'Bill' -> 'Tagihan', 'Wes' -> 'Kami', 'Mason' -> 'Tukang batu', 'Parts Unlimited' -> 'BAGIAN TIDAK TERBATAS'!
    entitas_buku = config.KONTEKS_BIDANG_AKTIF.get("entitas_otomatis") or []
    if entitas_buku:
        pola_ent = config.KONTEKS_BIDANG_AKTIF.get("_regex_entitas")
        if pola_ent is None:
            pola_ent = re.compile(r"\b(?:" + "|".join(re.escape(e) for e in entitas_buku) + r")\b")
            config.KONTEKS_BIDANG_AKTIF["_regex_entitas"] = pola_ent
        teks_aman = pola_ent.sub(ganti, teks_aman)

    # 0b. Kunci frasa teknis baku CS / Manajemen TI & DevOps langsung ke dalam placeholder [[KODE_i]]
    #     dengan menjaga kapitalisasi huruf awal kalimat (Preserve Case)!
    if config.KONTEKS_BIDANG_AKTIF.get("bidang") in ("Pemrograman & Ilmu Komputer", "Manajemen TI & DevOps", "Akademik Umum"):
        for pola_frasa, terj_baku in FRASA_TERKUNCI_CS:
            def _kunci_frasa(m, tb=terj_baku):
                asli_m = m.group(0)
                di_awal = (m.start() == 0) or bool(re.search(r"(?:[.!?:\"\n]\s*|^\d+(?:\.\d+)*\.?\s+)$", teks_aman[:m.start()]))
                if tb and not tb[0].isupper() and asli_m and asli_m[0].isupper() and di_awal:
                    tb_final = tb[0].upper() + tb[1:]
                else:
                    tb_final = tb
                return simpan_token(tb_final)
            teks_aman = re.sub(pola_frasa, _kunci_frasa, teks_aman, flags=re.IGNORECASE)

    # 0b2. Kunci akronim TI case-sensitive (`IT`, `Sev 1`, `CAB`, `NOC`, `SOX-404`, `PCI`, `WIP`, `ITIL`)
    teks_aman = RE_AKRONIM_TI_CASE.sub(ganti, teks_aman)

    # 0c. Kunci isi di dalam backtick (mis. `try` -> token "try", membuang tanda ` mentah agar tidak jadi `coba`!)
    teks_aman = RE_BACKTICK_KODE.sub(lambda m: simpan_token(m.group(1)), teks_aman)

    # 0d. Kunci ekspresi aritmatika mini (`1 - (2 * 3)`)
    teks_aman = re.sub(r"\b\d+(?:\.\d+)?\s*[-+*/]\s*\([^)\n]{1,30}\)", ganti, teks_aman)

    # 0e. Kunci pangkat & indeks matematika/sains (`2<sup>53</sup>`, `10<sup>-19</sup>`, `x<sup>2</sup>`, `v<sub>0</sub>`)
    #     agar mesin terjemah TIDAK PERNAH meluruhkan `2<sup>53</sup>` menjadi `253`!
    teks_aman = re.sub(
        r"\b(?:\d+(?:\.\d+)?(?:<sup>[^<\n]{1,14}</sup>|<sub>[^<\n]{1,14}</sub>)+"
        r"|[a-zA-Z](?:<sup>[0-9+\-−nijkxy*/().,\s]{1,12}</sup>|<sub>[0-9a-zA-Z+\-−,]{1,12}</sub>)+)",
        ganti,
        teks_aman,
    )

    # 1. Kunci kode inline (obj.method(), snake_case, camelCase, %10.2f)
    teks_aman = RE_INLINE_KODE.sub(ganti, teks_aman)
    # 2. Kunci nama bahasa pemrograman, tipe data, tokoh kunci, downcasts/upcasts, & operator berkutip / && / ||
    teks_aman = RE_NAMA_DAN_ISTILAH_KUNCI.sub(ganti, teks_aman)
    # 3. Kunci rumus kimia & satuan ilmiah (H2O, H2SO4, CO2, kJ/mol, m/s^2, pH, pKa)
    teks_aman = RE_RUMUS_KIMIA_INLINE.sub(ganti, teks_aman)
    return teks_aman, mapping


def pulihkan_kode_inline(teks_terjemahan, mapping, indeks_mono=None):
    """
    Kembalikan placeholder `[[KODE_i]]` ke ekspresi kode aslinya.
    Token yang berasal dari span Monospace PDF dibungkus tag bersih `<code>...</code>` (bukan karakter kontrol `\x01`),
    sehingga file cache JSON bersih dan mudah dibaca manusia!
    """
    if not mapping:
        return teks_terjemahan
    set_mono = set(indeks_mono) if indeks_mono else set()
    hasil = teks_terjemahan
    for idx in range(len(mapping) - 1, -1, -1):
        asli = mapping[idx]
        pola = re.compile(rf"\[\s*\[\s*(?:KODE|CODE)\s*[_\-\s]*{idx}\s*\]\s*\]", re.IGNORECASE)
        if idx in set_mono:
            pengganti = f"<code>{asli}</code>"
        else:
            pengganti = asli
        hasil = pola.sub(lambda _, s=pengganti: s, hasil)
    return hasil


def masih_bahasa_inggris(asli, terjemahan):
    a = re.sub(r"(\[\[(?:KODE|TAGKODE)_\d+\]\]|</?(?:i|b|sup|sub|code)[^>]*>|\x01CODE_(?:OPEN|CLOSE)\x02)", "", asli).strip()
    b = re.sub(r"(\[\[(?:KODE|TAGKODE)_\d+\]\]|</?(?:i|b|sup|sub|code)[^>]*>|\x01CODE_(?:OPEN|CLOSE)\x02)", "", terjemahan).strip()
    semua_kata_b = re.findall(r"\b[a-zA-Z]{2,}\b", b.lower())
    kata_en_b = [w for w in semua_kata_b if w in KATA_UMUM_INGGRIS]
    if len(semua_kata_b) >= 6 and len(kata_en_b) >= 5 and (len(kata_en_b) / len(semua_kata_b)) >= 0.34:
        return True
    # Deteksi klausa bahasa Inggris yang lolos tidak diterjemahkan di tengah kalimat Indonesia
    # (mis. "...negara bagian Washington dapat Washington (which is not apparent from...)")
    b_tanpa_kutip = re.sub(r'"[^"\n]{1,140}"', " ", b)
    a_norm = re.sub(r"\s+", " ", a.lower())
    for m_run in re.finditer(r"(?:\b[a-zA-Z]{2,}\b[\s,;:'\-]*){5,}", b_tanpa_kutip):
        kata_run = re.findall(r"\b[a-zA-Z]{2,}\b", m_run.group(0).lower())
        if len(kata_run) >= 5:
            en_hits = sum(1 for w in kata_run if w in KATA_UMUM_INGGRIS)
            if en_hits >= 3:
                frasa_5 = " ".join(kata_run[:5])
                if frasa_5 in a_norm:
                    return True
    if not a or len(a) < 18:
        return False
    kata_en = [w for w in re.findall(r"\b[a-zA-Z]{2,}\b", a.lower()) if w in KATA_UMUM_INGGRIS]
    if len(kata_en) < 2:
        return False
    if a.lower() == b.lower():
        return True
    kata_b = set(semua_kata_b)
    tersisa = sum(1 for w in set(kata_en) if w in kata_b)
    if len(set(kata_en)) >= 4 and (tersisa / len(set(kata_en))) >= 0.72:
        return True
    return False


def buat_instruksi_sistem():
    """Bangun System Prompt dinamis yang ketat (anti-Markdown, anti-LaTeX, anti-halusinasi ralat, & konsisten pronomina/glosarium)!"""
    bidang = config.KONTEKS_BIDANG_AKTIF.get("bidang", "Akademik Umum")
    panduan = config.KONTEKS_BIDANG_AKTIF.get("panduan_istilah", "")
    adalah_novel = config.KONTEKS_BIDANG_AKTIF.get("adalah_novel", False)
    if adalah_novel:
        aturan_gaya = (
            'Gunakan gaya bahasa novel/naratif Bahasa Indonesia yang hidup dan alami. '
            'KONSISTENSI PRONOMINA WAJIB: narasi orang pertama ("I") HARUS konsisten memakai "aku" di seluruh buku (JANGAN berganti-ganti aku/saya). '
            'Dialog dengan pasangan/istri/keluarga/rekan dekat memakai "aku/kamu" ("Love you" = "Aku mencintaimu", BUKAN "Cinta Anda"). '
            'Dialog formal dengan CEO/atasan memakai "saya/Anda/Pak/Bu". '
            'Terjemahkan SEMUA idiom Amerika secara MAKNAWI & NATURAL (JANGAN harfiah, dan DILARANG over-lokalisasi religius seperti menerjemahkan "Here goes nothing" menjadi "Bismillah").'
        )
    else:
        aturan_gaya = (
            'Gunakan Bahasa Indonesia ragam ilmiah/akademik yang baku (sesuai PUEBI/EYD), elegan, dan mengalir alami. '
            'KONSISTENSI PRONOMINA WAJIB: penulis ("I"/"we") = "saya"/"kita" (atau "kami"), pengguna ("the user"/"users") = "pengguna"/"para pengguna", pembaca ("you") = "Anda". '
            'DILARANG KERAS menggeser "we" atau "the user" menjadi "Anda"! '
            'Terjemahkan idiom secara MAKNAWI & NATURAL.'
        )
    return f"""Anda adalah penerjemah buku senior spesialis bidang: {bidang}.
Terjemahkan setiap elemen teks Bahasa Inggris berikut ke dalam Bahasa Indonesia dengan kriteria WAJIB ini:
1. GAYA BAHASA, IDIOM, & SAPAAN: {aturan_gaya}
2. AKURASI LOGIKA, NEGASI, & FAKTA: Jaga 100% ketepatan negasi ("but not" = tetapi bukan, "neither" = tidak satu pun dari keduanya — JANGAN balik makna 180°!), subjek-objek ("your wife" = istrimu, BUKAN ibumu; "your folks" di konteks kerja = timmu, BUKAN orang tua; "Marines" = Marinir, BUKAN Angkatan Laut; "intra-system" = intra-sistem, BUKAN antar-sistem; "Type I" != "Type II"), dan angka/pangkat matematika (WAJIB pertahankan tag <sup>/<sub> seperti 2<sup>53</sup>, JANGAN ubah menjadi 253!).
3. TERMINOLOGI BIDANG ({bidang}): {panduan} Pertahankan istilah teknis baku secara konsisten di seluruh buku: cache/caching tetap cache/caching (BUKAN singgahan/tembolok/penelusuran), disk tetap disk (BUKAN diska/diskan/disik), throughput tetap throughput (BUKAN melalui-put/kapasitas salur), server/web server=server/server web (BUKAN peladen/pelonjak web), bug=bug (BUKAN serangga), graph=graf (BUKAN grafik), fault=kesalahan/gangguan (fault) BEDA dengan failure=kegagalan (failure), evolvability=kemudahan evolusi, indirection=indireksi (BUKAN tipuan), overload/overloading=overloading (BUKAN kelebihan beban), double=double (BUKAN ganda), cast=cast/konversi tipe (BUKAN pemeran/transmisi), regular=reguler (BUKAN biasa), imperative=imperatif (BUKAN keharusan), closure=closure, bottleneck=bottleneck (BUKAN susut botol), firewall=firewall (BUKAN tembok api), mock/stub/test double tetap asli.
4. JANGAN TERJEMAHKAN KODE, NAMA TOKOH/PERUSAHAAN, EMAIL, RUMUS, & PLACEHOLDER: Pertahankan SEMUA token placeholder seperti [[KODE_0]], [[KODE_1]], [[TAGKODE_0]] PERSIS seperti aslinya (JANGAN hapus, JANGAN ubah nomornya, dan JANGAN ulangi/duplikasi kata yang sudah diwakili placeholder!). Pertahankan nama lengkap tokoh, nama perusahaan, alamat email, operator berkutip, rumus kimia, satuan SI, keyword kode, dan akronim TI tetap asli.
5. LARANGAN MUTLAK AKSARA NON-LATIN, MARKUP, & HALUSINASI: DILARANG KERAS mengeluarkan aksara asing non-Latin apa pun (Sirilik/Rusia, Thailand, Jepang Katakana/Hiragana/Kanji, Mandarin, Korea, Arab, Turki İ, dll.) kecuali memang ada di teks input! DILARANG menulis sintaks Markdown (*miring*, **tebal**, _miring_, `kode`), DILARANG menulis backslash LaTeX (tulis "$4 miliar", BUKAN "\\$4 miliar"), dan DILARANG menulis koreksi diri atau catatan penerjemah (seperti "—ralat, ..." atau "(catatan: ...)"). Gunakan HANYA tag HTML `<i>...</i>`, `<b>...</b>`, `<sup>...</sup>`, `<sub>...</sub>` jika memang ada di teks input.
6. JANGAN POTONG KALIMAT & JANGAN TINGGALKAN BAHASA INGGRIS: Terjemahkan SELURUH kalimat dan klausa dalam tanda kurung pada setiap elemen secara utuh ke Bahasa Indonesia tanpa membuang, meringkas, atau membiarkan klausa berbahasa Inggris tersisa.
7. KEPADATAN TEKS: Gunakan pilihan kata Indonesia yang ringkas dan padat agar panjang kalimat mendekati teks Inggris asli sehingga muat rapi di margin PDF.
8. FORMAT KELUARAN: Input berupa JSON array berisi N string. Kembalikan HANYA JSON array valid berisi tepat N string hasil terjemahan dengan urutan SAMA PERSIS."""


def bersihkan_markup_llm(teks):
    """Bersihkan kebocoran Markdown (*kata*, **kata**, _kata_, `kode`) dan escape LaTeX (\\$4 miliar, \\*kata\\*) dari output LLM tanpa merusak isi `<code>...</code>`!"""
    if not teks:
        return teks

    def _olah_segmen_prosa(seg):
        # 1. Bersihkan escape LaTeX/Markdown seperti `\$4 miliar`, `\%`, `\&`, `\*`, `\_`, `\#`
        seg = re.sub(r"\\([$%&*_#])", r"\1", seg)
        # 2. Hapus pembungkus LaTeX inline `\( ... \)` jika lolos dari LLM
        seg = re.sub(r"\\[\(\)]", "", seg)
        # 3. Konversi Markdown **tebal** dan *miring* ke tag HTML aman (wajib menempel ke huruf/angka agar tidak ganggu `a * b`)
        seg = re.sub(r"\*\*([^\s*][^*\n]{0,120}?[^\s*]|[^\s*])\*\*", r"<b>\1</b>", seg)
        seg = re.sub(r"(?<!\*)\*([^\s*][^*\n]{0,100}?[^\s*]|[^\s*])\*(?!\*)", r"<i>\1</i>", seg)
        # 4. Konversi Markdown _miring_ (hanya jika di batas kata, TIDAK menyentuh snake_case seperti product_sk!)
        seg = re.sub(r"(?<![a-zA-Z0-9_])_([^\s_][^_\n]{0,80}?[^\s_]|[^\s_])_(?![a-zA-Z0-9_])", r"<i>\1</i>", seg)
        # 5. Bersihkan underscore yatim sisa Markdown (mis. "melakukan _restart" -> "melakukan restart") di luar snake_case
        seg = re.sub(r"(?<=\s)_([a-zA-Z]{3,24})\b(?![_a-zA-Z0-9])", r"\1", seg)
        # 6. Hapus backtick mentah sisa LLM (mis. `commit` -> commit)
        seg = re.sub(r"`([^`\n]{1,60})`", r"\1", seg)
        return seg

    # Lindungi segmen `<code>...</code>` dan placeholder `[[KODE_i]]` agar tidak tersentuh pembersih Markdown
    bagian = re.split(r"(<code[^>]*>.*?</code>|\[\[(?:KODE|TAGKODE)_\d+\]\])", teks, flags=re.IGNORECASE | re.DOTALL)
    for i in range(0, len(bagian), 2):
        if bagian[i]:
            bagian[i] = _olah_segmen_prosa(bagian[i])
    return "".join(bagian)


def terjemahan_cacat_llm(asli, terjemahan):
    """
    Quality Gate ketat anti-korupsi, anti-aksara-asing, anti-terpotong, & anti-hilang-placeholder:
      1. Deteksi kebocoran aksara asing non-Latin (Sirilik, Thailand, Katakana/Kanji, Arab, dll.) yang tidak ada di asli.
      2. Deteksi gibberish / karakter acak korup (mis. 'menciptakArAAT', 'LAyeYanga').
      3. Deteksi halusinasi koreksi diri LLM (mis. '—ralat, ...').
      4. Deteksi placeholder [[KODE_i]] atau tag <sup>/<sub> penting yang dihilangkan oleh mesin terjemah.
      5. Deteksi kalimat yang dipotong ekstrem (mis. asli 100 karakter, hasil cuma 'Python memiliki').
    """
    if not terjemahan or not terjemahan.strip():
        return True
    if RE_HALUSINASI_RALAT.search(terjemahan):
        return True

    # 1. Blokir kebocoran aksara asing non-Latin yang tidak berasal dari teks asli!
    aksara_terj = set(RE_AKSARA_NON_LATIN.findall(terjemahan))
    if aksara_terj:
        aksara_asli = set(RE_AKSARA_NON_LATIN.findall(asli))
        if aksara_terj - aksara_asli:
            return True

    # 2. Blokir gibberish huruf kapital campur-aduk yang tidak ada di teks asli!
    terj_non_kode = re.sub(r"(<code[^>]*>.*?</code>|\[\[(?:KODE|TAGKODE)_\d+\]\])", " ", terjemahan, flags=re.IGNORECASE | re.DOTALL)
    for m_gib in RE_GIBBERISH_KAPITAL.finditer(terj_non_kode):
        tok_gib = m_gib.group(0)
        if tok_gib not in asli:
            return True

    # 3. Pastikan semua placeholder [[KODE_i]] / [[TAGKODE_i]] yang ada di input tetap utuh di output!
    kode_asli = re.findall(r"\[\[(KODE|TAGKODE)_(\d+)\]\]", asli)
    if kode_asli:
        for jenis_k, num_k in kode_asli:
            pola_k = rf"\[\s*\[\s*(?:{jenis_k}|CODE)\s*[_\-\s]*{num_k}\s*\]\s*\]"
            if not re.search(pola_k, terjemahan, re.IGNORECASE):
                return True

    # 4. Pastikan tag <sup> / <sub> matematika/sains yang ada di input tidak diluruhkan menjadi angka biasa (2^53 -> 253)!
    if "<sup>" in asli.lower() and "<sup>" not in terjemahan.lower():
        return True
    if "<sub>" in asli.lower() and "<sub>" not in terjemahan.lower():
        return True

    # 5. Deteksi kalimat terpotong / terbuang sebagian!
    a = re.sub(r"(\[\[(?:KODE|TAGKODE)_\d+\]\]|</?(?:i|b|sup|sub|code)[^>]*>)", "", asli).strip()
    b = re.sub(r"(\[\[(?:KODE|TAGKODE)_\d+\]\]|</?(?:i|b|sup|sub|code)[^>]*>)", "", terjemahan).strip()
    if len(a) >= 40 and len(b) < max(16, int(len(a) * 0.45)):
        return True
    if 20 <= len(a) < 40 and len(b) < max(8, int(len(a) * 0.35)):
        return True
    return False


def bersihkan_simbol(teks):
    pengganti = {
        "\u2018": "'", "\u2019": "'", "\u201a": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"',
        "\u00a0": " ", "\ufb01": "fi", "\ufb02": "fl",
        "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl",
        "\u2212": "-", "\u2010": "-", "\u2011": "-", "\u0131": "i", "\u0113": "e",
        "\u00ad": "", "\u200b": "", "\ufeff": "",
        "\ufffd": "",
    }
    if not config.PAKAI_HTMLBOX:
        pengganti.update({"\u2014": " -- ", "\u2013": " - ", "\u2212": "-", "\u2026": "..."})
    for asli, baru in pengganti.items():
        teks = teks.replace(asli, baru)
    # Bersihkan karakter kontrol rusak dari PDF hasil OCR lama
    teks = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", teks)
    return teks


def haluskan_sapaan(teks):
    """Bersihkan markup LLM, seragamkan sapaan (kecuali novel berdialog), hapus kata ganda, jaga kapitalisasi judul, & post-editing aman!"""
    teks = bersihkan_markup_llm(teks)
    if not config.KONTEKS_BIDANG_AKTIF.get("adalah_novel", False):
        teks = re.sub(r"\bkamu\b", "Anda", teks)
        teks = re.sub(r"\bKamu\b", "Anda", teks)
    teks = re.sub(r"\b(Ada|ada|akan|yang|dari|untuk|dengan|di|dan|ke|kita|kami)\s+\1\b", r"\1", teks, flags=re.IGNORECASE)
    if config.KONTEKS_BIDANG_AKTIF.get("bidang") in ("Pemrograman & Ilmu Komputer", "Manajemen TI & DevOps", "Matematika & Statistika", "Fisika & Teknik"):
        for pola, pengganti in KOREKSI_POST_EDIT_CS:
            teks = sub_preserve_case(pola, pengganti, teks)
    # Jaga kapitalisasi huruf pertama setelah penomoran bab/subbab (mencegah "26. pengumpulan sampah" / "4.3 bahasa reguler")!
    teks = re.sub(r"^(\s*(?:[IVX]{1,5}\.|\d+(?:\.\d+)*\.?)\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), teks)
    return teks


def jeda():
    time.sleep(random.uniform(config.JEDA_MIN, config.JEDA_MAX))


def pecah_kalimat_cerdas(teks):
    potongan = []
    awal = 0
    for m in re.finditer(r"([.!?;:])\s+", teks):
        akhir_tanda = m.end(1)
        kandidat = teks[awal:akhir_tanda].strip()
        kata_split = kandidat.split()
        kata_akhir = re.sub(r"^[\(\[\"'`]+", "", kata_split[-1].lower()) if kata_split else ""
        if kata_akhir in SINGKATAN_TITIK or re.match(r"^[a-z]\.$", kata_akhir):
            continue
        potongan.append(kandidat)
        awal = m.end()
    sisa = teks[awal:].strip()
    if sisa:
        potongan.append(sisa)
    return potongan if potongan else [teks]


def pecah(teks, batas, pakai_byte=False):
    ukur = (lambda s: len(s.encode("utf-8"))) if pakai_byte else len
    if ukur(teks) <= batas:
        return [teks]
    potongan, buf = [], ""
    for kal in pecah_kalimat_cerdas(teks):
        if ukur(kal) > batas:
            for kata in re.findall(r"\[\[(?:KODE|TAGKODE)_\d+\]\]|<[^>]+>|\S+", kal):
                calon = f"{buf} {kata}".strip()
                if ukur(calon) > batas and buf:
                    potongan.append(buf)
                    buf = kata
                else:
                    buf = calon
            continue
        calon = f"{buf} {kal}".strip()
        if ukur(calon) > batas and buf:
            potongan.append(buf)
            buf = kal
        else:
            buf = calon
    if buf:
        potongan.append(buf)
    return potongan


def perlu_diterjemahkan(teks):
    tanpa_placeholder = re.sub(r"(\[\[(?:KODE|TAGKODE)_\d+\]\]|</?(?:i|b|sup|sub)>)", "", teks).strip()
    if len(tanpa_placeholder) < 2:
        return False
    if not re.search(r"[a-zA-Z]{2,}", tanpa_placeholder):
        return False
    return True


def bersihkan_cache_lama(cache):
    kunci_hapus = []
    kunci_perbarui = {}
    for asli, terj in cache.items():
        if not isinstance(terj, str) or not terj.strip():
            kunci_hapus.append(asli)
        elif apakah_teks_kode_murni(asli):
            kunci_hapus.append(asli)
        elif masih_bahasa_inggris(asli, terj):
            kunci_hapus.append(asli)
        elif terjemahan_cacat_llm(asli, terj):
            kunci_hapus.append(asli)
        elif RE_CACHE_REGRESI_BUSUK.search(terj):
            kunci_hapus.append(asli)
        elif "`" in asli and ("`try`" in asli or "`finally`" in asli or "`for`" in asli or "`this`" in asli or "`fun`" in asli or "`else`" in asli or "`then`" in asli):
            # Paksa terjemah ulang kalimat ber-backtick lama yang dulu bocor tanda backtick mentahnya
            if "`" in terj:
                kunci_hapus.append(asli)
        else:
            halus = haluskan_sapaan(terj)
            if halus != terj:
                kunci_perbarui[asli] = halus
    for k in kunci_hapus:
        del cache[k]
    cache.update(kunci_perbarui)
    return len(kunci_hapus)


def simpan_cache(path, cache):
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=0)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def muat_cache_aman(file_cache):
    if not os.path.exists(file_cache):
        return {}
    try:
        with open(file_cache, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        cadangan_rusak = f"{file_cache}.corrupt.{int(time.time())}"
        try:
            os.replace(file_cache, cadangan_rusak)
        except OSError:
            pass
        print(f"[!] File cache lama rusak ({e}), dipindahkan ke {os.path.basename(cadangan_rusak)} & memulai cache bersih.")
        return {}


