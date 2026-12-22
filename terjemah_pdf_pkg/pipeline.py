"""Orkestrasi 2-pass penerjemahan dokumen (pra-analisis DNA, sambungan lintas-halaman, & render PDF)."""

import os
import re
import sys
import time
import fitz

from terjemah_pdf_pkg import config
from terjemah_pdf_pkg.epub_converter import BS4_TERSEDIA, konversi_via_libreoffice, proses_epub_ke_pdf
from terjemah_pdf_pkg.layout_pdf import (
    VISUAL_DETECTOR,
    analisis_dna_buku_pdf,
    apakah_kalimat_menggantung,
    bagi_dua_proporsional,
    cari_indeks_blok_akhir_prosa,
    cari_indeks_blok_awal_prosa,
    ekstrak_blok_presisi,
    terjemahkan_daftar_isi_pdf,
    tulis_blok_rapi,
)
from terjemah_pdf_pkg.patterns import FORMAT_LIBREOFFICE
from terjemah_pdf_pkg.text_utils import (
    bersihkan_cache_lama,
    bersihkan_simbol,
    haluskan_sapaan,
    muat_cache_aman,
    simpan_cache,
)
from terjemah_pdf_pkg.translator import (
    terjemahkan_daftar_item,
    verifikasi_deepl_api_key,
    verifikasi_gemini_api_key,
)

def proses_dokumen(file_input, hal_awal=None, hal_akhir=None, paksa_visual=None, reset_cache=False):
    if not os.path.exists(file_input):
        sys.exit(f"[!] File tidak ditemukan: {file_input}")

    nama_dasar, ekstensi = os.path.splitext(file_input)
    ekstensi_kecil = ekstensi.lower()
    file_cache = f"{nama_dasar} - cache_terjemahan.json"

    if hal_awal is not None or hal_akhir is not None:
        label_awal = hal_awal if hal_awal is not None else 1
        label_akhir = hal_akhir if hal_akhir is not None else "Akhir"
        satuan = "Bab" if ekstensi_kecil == ".epub" else "Hal"
        file_mono = f"{nama_dasar} - ID_Rapi ({satuan} {label_awal}-{label_akhir}).pdf"
    else:
        file_mono = f"{nama_dasar} - ID_Rapi.pdf"

    verifikasi_gemini_api_key()
    verifikasi_deepl_api_key()

    if reset_cache and os.path.exists(file_cache):
        cadangan = f"{file_cache}.old.{int(time.time())}"
        os.replace(file_cache, cadangan)
        print(f"[*] --reset-cache aktif: Cache lama dipindahkan ke {os.path.basename(cadangan)}.")

    cache = muat_cache_aman(file_cache)
    if cache:
        dihapus = bersihkan_cache_lama(cache)
        # Terapkan pembersihan post-editing terbaru ke nilai cache lama agar perbaikan langsung terasa!
        diperbarui = 0
        for k_c, v_c in list(cache.items()):
            v_baru = haluskan_sapaan(bersihkan_simbol(v_c))
            if v_baru != v_c:
                cache[k_c] = v_baru
                diperbarui += 1
        info_bersih = f" ({dihapus} entri gagal dibersihkan, {diperbarui} istilah diperbarui)" if (dihapus or diperbarui) else ""
        print(f"[*] Cache ditemukan: {len(cache)} paragraf valid siap dipakai{info_bersih}.")
        if dihapus or diperbarui:
            simpan_cache(file_cache, cache)

    mesin_bagian = []
    if config.PRIORITAS_DEEPL and config.DEEPL_API_KEY and not config.DEEPL_HABIS:
        mesin_bagian.append("DeepL API (Utama)")
    if config.GEMINI_API_KEY:
        mesin_bagian.append(f"Gemini AI ({config.GEMINI_MODELS[0]})")
    if not config.PRIORITAS_DEEPL and config.DEEPL_API_KEY and not config.DEEPL_HABIS and not config.GEMINI_ONLY:
        mesin_bagian.append("DeepL API (Estafet)")
    if not config.GEMINI_ONLY:
        mesin_bagian.append("Google/Lingva (Cadangan)")
    mesin_aktif = " -> ".join(mesin_bagian) if mesin_bagian else "Google/Lingva Multi-Jalur"
    print(f"[*] Mesin Utama   : {mesin_aktif}")
    print(f"[*] File Input    : {os.path.basename(file_input)} ({ekstensi_kecil.upper()} -> Output PDF)")
    print(f"[*] File Output   : {os.path.basename(file_mono)}")

    # 1. INPUT .EPUB -> Output Hanya 1 File PDF
    if ekstensi_kecil == ".epub" and BS4_TERSEDIA:
        try:
            proses_epub_ke_pdf(file_input, file_mono, cache, file_cache, hal_awal, hal_akhir)
            print(f"\n[✓] SELESAI! Buka file PDF hasil terjemahan yang sudah bersih di:\n    {file_mono}")
            return
        except (config.TerjemahGagal, KeyboardInterrupt) as e:
            simpan_cache(file_cache, cache)
            alasan = "dihentikan pengguna" if isinstance(e, KeyboardInterrupt) else f"semua mesin gagal pada: {e}..."
            print(f"\n[!!] Berhenti ({alasan}).")
            print(f"     Progres tersimpan aman di: {file_cache} ({len(cache)} paragraf)")
            sys.exit(1)

    # 2. INPUT PDF / DOCX / ODT / RTF / FB2 / MOBI / XPS / CBZ / TXT
    if ekstensi_kecil in FORMAT_LIBREOFFICE:
        print(f"[*] Mengonversi dokumen {ekstensi_kecil.upper()} ke struktur PDF dengan LibreOffice...", flush=True)
        pdf_bytes = konversi_via_libreoffice(file_input)
        doc = fitz.open("pdf", pdf_bytes)
    else:
        doc_asli = fitz.open(file_input)
        if not doc_asli.is_pdf:
            print(f"[*] Mengonversi dokumen {ekstensi_kecil.upper()} ke struktur halaman PDF di memori...", flush=True)
            pdf_bytes = doc_asli.convert_to_pdf()
            doc_asli.close()
            doc = fitz.open("pdf", pdf_bytes)
        else:
            doc = doc_asli

    total_hal = len(doc)
    mulai = max(0, (hal_awal - 1)) if hal_awal else 0
    selesai = min(total_hal, hal_akhir) if hal_akhir else total_hal

    # === TAHAP 1: PRA-ANALISIS DNA SELURUH BUKU ===
    print("[*] Tahap 1: Menganalisis DNA buku (bidang ilmu, font notasi unik, kolom, & daftar pustaka)...", flush=True)
    dna_buku = analisis_dna_buku_pdf(doc, mulai, selesai)
    config.KONTEKS_BIDANG_AKTIF["bidang"] = dna_buku["bidang"]
    config.KONTEKS_BIDANG_AKTIF["panduan_istilah"] = dna_buku["panduan_istilah"]
    config.KONTEKS_BIDANG_AKTIF["entitas_otomatis"] = dna_buku.get("entitas_otomatis", [])
    config.KONTEKS_BIDANG_AKTIF["adalah_novel"] = dna_buku.get("adalah_novel", False)
    config.KONTEKS_BIDANG_AKTIF.pop("_regex_entitas", None)

    # Putuskan aktivasi AI Visual Layout (DocLayout-YOLO ONNX):
    # - `--visual` -> paksa aktif di semua halaman
    # - `--cepat`  -> paksa nonaktif (hanya pakai analisis font & sintaks super cepat)
    # - Default    -> aktif otomatis bila buku terdeteksi kompleks (Sains/Matematika/Fisika/Kimia/2-Kolom)!
    if paksa_visual is True:
        pakai_visual = VISUAL_DETECTOR.muat()
    elif paksa_visual is False:
        pakai_visual = False
    else:
        pakai_visual = VISUAL_DETECTOR.muat() if dna_buku["buku_kompleks"] else False

    print(f"    -> Bidang Ilmu       : {dna_buku['bidang']}{' (Mode Novel/Dialog)' if dna_buku.get('adalah_novel') else ''}")
    if dna_buku.get("entitas_otomatis"):
        print(f"    -> Kunci Nama/Entitas: {len(dna_buku['entitas_otomatis'])} nama otomatis dikunci ({', '.join(dna_buku['entitas_otomatis'][:8])}...)")
    print(f"    -> Tata Letak        : {'Multi-Kolom (2 Kolom)' if dna_buku['is_multi_kolom'] else '1 Kolom Standar'}")
    if dna_buku["font_notasi_otomatis"]:
        print(f"    -> Font Rumus/Notasi : {', '.join(sorted(dna_buku['font_notasi_otomatis'])[:6])} (otomatis dilindungi)")
    if dna_buku.get("halaman_daftar_isi"):
        print(f"    -> Daftar Isi (TOC)  : {len(dna_buku['halaman_daftar_isi'])} halaman (mode per-baris rata kiri)")
    if dna_buku["halaman_bibliografi"]:
        print(f"    -> Daftar Pustaka    : {len(dna_buku['halaman_bibliografi'])} halaman referensi dijaga asli")
    print(f"    -> AI Visual Layout  : {'AKTIF (DocLayout-YOLO ONNX 4-core)' if pakai_visual else 'Mode Cepat (Analisis Font/Sintaks)'}")
    print(f"[*] Rentang Hal          : {mulai + 1} s/d {selesai} (Dari total {total_hal} halaman)\n")

    # Ekstrak struktur blok semua halaman target
    peta_blok_halaman = {}
    halaman_scan_list = []
    for idx in range(mulai, selesai):
        if idx in dna_buku["halaman_bibliografi"]:
            peta_blok_halaman[idx] = ([], 0, False, True)  # (blok, jml_dilindungi, is_2col, is_biblio)
            continue
        is_hal_toc = idx in dna_buku.get("halaman_daftar_isi", set())
        daftar_blok, jml_dilindungi, is_scan, is_2col = ekstrak_blok_presisi(
            doc[idx], dna_buku, pakai_visual_ai=pakai_visual, paksa_daftar_isi=is_hal_toc
        )
        peta_blok_halaman[idx] = (daftar_blok, jml_dilindungi, is_2col, False)
        if is_scan:
            halaman_scan_list.append(idx + 1)

    if halaman_scan_list:
        contoh_scan = ", ".join(str(x) for x in halaman_scan_list[:10])
        ekor = "..." if len(halaman_scan_list) > 10 else ""
        print(f"[!] Info: Terdeteksi {len(halaman_scan_list)} halaman berupa gambar/scan tanpa teks digital (Hal: {contoh_scan}{ekor}).\n")

    # Tandai sambungan kalimat & kata terpenggal lintas-halaman (melewati catatan kaki & running header!)
    sambungan_lintas_hal = {}
    for idx in range(mulai, selesai - 1):
        blok_kini = peta_blok_halaman[idx][0]
        blok_besok = peta_blok_halaman[idx + 1][0]
        if not blok_kini or not blok_besok:
            continue
        pos_b1 = cari_indeks_blok_akhir_prosa(blok_kini, doc[idx].rect.height)
        pos_b2 = cari_indeks_blok_awal_prosa(blok_besok)
        if pos_b1 is None or pos_b2 is None:
            continue
        b1, b2 = blok_kini[pos_b1], blok_besok[pos_b2]
        if apakah_kalimat_menggantung(b1, b2):
            offset = len(b1["tokens"])
            t2_geser = re.sub(
                r"\[\[KODE_(\d+)\]\]",
                lambda m: f"[[KODE_{int(m.group(1)) + offset}]]",
                b2["teks_input"]
            )
            tokens_gab = b1["tokens"] + b2["tokens"]
            indeks_mono_gab = set(b1.get("indeks_mono") or set()) | {i + offset for i in (b2.get("indeks_mono") or set())}
            # De-hyphenation lintas halaman (mis. "data-" + "base.", "per-" + "formance.", "com-" + "mand,", termasuk jika terbungkus tag gaya!)
            if re.search(r"[a-zA-Z]-(?:</(?:i|b|code)>)*$", b1["teks_input"]) and re.match(r"^(?:<(?:i|b|code)>)*[a-z]", t2_geser):
                t1_tanpa_hub = re.sub(r"-((?:</(?:i|b|code)>)*)$", r"\1", b1["teks_input"])
                k1_tanpa_hub = re.sub(r"-((?:</(?:i|b|code)>)*)$", r"\1", b1["kunci"])
                teks_input_gab = f"{t1_tanpa_hub}{t2_geser}"
                kunci_gab = f"{k1_tanpa_hub}{b2['kunci']}"
            else:
                teks_input_gab = f"{b1['teks_input']} {t2_geser}"
                kunci_gab = f"{b1['kunci']} {b2['kunci']}"
            rasio_b1 = len(b1["kunci"]) / max(1, len(b1["kunci"]) + len(b2["kunci"]))
            sambungan_lintas_hal[idx] = {
                "kunci": kunci_gab,
                "teks_input": teks_input_gab,
                "tokens": tokens_gab,
                "indeks_mono": indeks_mono_gab,
                "rasio_b1": rasio_b1,
                "pos_b1": pos_b1,
                "pos_b2": pos_b2,
            }

    hasil_potongan_awal_hal = {}  # idx_hal -> (pos_b2, teks_bag2)

    try:
        for idx in range(mulai, selesai):
            page = doc[idx]
            daftar_blok, jml_dilindungi, is_2col, is_biblio = peta_blok_halaman[idx]

            if is_biblio:
                print(f" -> Halaman {idx + 1}/{selesai} [Daftar Pustaka - dijaga asli]...", flush=True)
                continue

            if not daftar_blok:
                info_lind = f" ({jml_dilindungi} rumus/kode utuh)" if jml_dilindungi else ""
                print(f" -> Memproses Halaman {idx + 1}/{selesai} (0 paragraf prosa{info_lind})...", flush=True)
                continue

            potongan_masuk = hasil_potongan_awal_hal.pop(idx, None)
            pos_masuk = potongan_masuk[0] if potongan_masuk is not None else -1
            sambung_keluar = sambungan_lintas_hal.get(idx)
            pos_keluar = sambung_keluar["pos_b1"] if sambung_keluar is not None else -1
            # Jika blok yang sama adalah masuk sekaligus keluar (1 paragraf penuh lintas 3 halaman), jangan bentrok
            if pos_masuk == pos_keluar and pos_masuk != -1:
                sambung_keluar = None
                pos_keluar = -1

            item_halaman = []
            peta_posisi_item = []
            for pos in range(len(daftar_blok)):
                if pos == pos_masuk:
                    continue
                if pos == pos_keluar:
                    item_halaman.append(sambung_keluar)
                    peta_posisi_item.append((pos, True))
                else:
                    item_halaman.append(daftar_blok[pos])
                    peta_posisi_item.append((pos, False))

            perlu_api = any(it["kunci"] not in cache for it in item_halaman)
            status_hal = "" if perlu_api else " [dari cache]"
            info_lind = f", {jml_dilindungi} kode/rumus utuh" if jml_dilindungi else ""
            info_kol = ", 2-kolom" if is_2col else ""
            info_sambung = ", +sambung" if (sambung_keluar is not None or potongan_masuk is not None) else ""
            print(f" -> Memproses Halaman {idx + 1}/{selesai} ({len(daftar_blok)} paragraf{info_lind}{info_kol}{info_sambung}){status_hal}...", flush=True)

            hasil_item = terjemahkan_daftar_item(item_halaman, cache) if item_halaman else []
            if perlu_api:
                simpan_cache(file_cache, cache)

            hasil_semua = [""] * len(daftar_blok)
            if potongan_masuk is not None:
                hasil_semua[pos_masuk] = potongan_masuk[1]
            for (pos, is_samb), terj_val in zip(peta_posisi_item, hasil_item):
                if is_samb:
                    bag_kini, bag_besok = bagi_dua_proporsional(terj_val, sambung_keluar["rasio_b1"])
                    hasil_semua[pos] = bag_kini
                    hasil_potongan_awal_hal[idx + 1] = (sambung_keluar["pos_b2"], bag_besok)
                else:
                    hasil_semua[pos] = terj_val

            tulis_blok_rapi(page, daftar_blok, hasil_semua)

        if hal_awal is None and hal_akhir is None:
            terjemahkan_daftar_isi_pdf(doc, cache, file_cache)
        else:
            doc_ringkas = fitz.open()
            doc_ringkas.insert_pdf(doc, from_page=mulai, to_page=selesai - 1)
            doc.close()
            doc = doc_ringkas

    except (config.TerjemahGagal, KeyboardInterrupt) as e:
        simpan_cache(file_cache, cache)
        doc.close()
        alasan = "dihentikan pengguna" if isinstance(e, KeyboardInterrupt) else f"semua mesin gagal pada: {e}..."
        print(f"\n[!!] Berhenti ({alasan}).")
        print(f"     Progres tersimpan aman di: {file_cache} ({len(cache)} paragraf)")
        sys.exit(1)

    # garbage=4 WAJIB untuk men-deduplikasi ribuan salinan biner font dari insert_htmlbox agar ukuran PDF tetap kecil (~15MB, bukan 1.7GB!)
    doc.save(file_mono, garbage=4, deflate=True)
    doc.close()
    print(f"\n[✓] SELESAI! Buka file PDF hasil terjemahan yang sudah bersih di:\n    {file_mono}")

