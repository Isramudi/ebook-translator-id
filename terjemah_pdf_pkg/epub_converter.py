"""Pemrosesan EPUB ke PDF dan konversi format dokumen via LibreOffice."""

import html as html_lib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
import fitz

try:
    from bs4 import BeautifulSoup, NavigableString, Tag
    BS4_TERSEDIA = True
except ImportError:
    BS4_TERSEDIA = False

from terjemah_pdf_pkg import config
from terjemah_pdf_pkg.layout_pdf import FONT_ARCHIVE, FONT_CSS_BASE, siapkan_html_aman, terjemahkan_daftar_isi_pdf
from terjemah_pdf_pkg.patterns import (
    FORMAT_LIBREOFFICE,
    KAMUS_BIDANG_ILMU,
    KATA_CLASS_KODE,
    TAG_BLOK_EPUB,
    TAG_KODE_EPUB,
    apakah_blok_kode,
    apakah_blok_rumus_sains,
    apakah_teks_kode_murni,
)
from terjemah_pdf_pkg.text_utils import bersihkan_simbol, perlu_diterjemahkan, pulihkan_kode_inline, simpan_cache
from terjemah_pdf_pkg.translator import terjemahkan_daftar_item

def elemen_berkelas_kode(el):
    curr = el
    while curr is not None and isinstance(curr, Tag):
        if curr.name in TAG_KODE_EPUB:
            return True
        kelas = " ".join(curr.get("class") or []) if isinstance(curr.get("class"), list) else str(curr.get("class") or "")
        id_attr = str(curr.get("id") or "")
        gab = f"{kelas} {id_attr}".lower()
        if any(k in gab for k in KATA_CLASS_KODE):
            return True
        curr = curr.parent
    return False


def urutkan_xhtml_dari_opf(zin, daftar_info):
    semua_nama = {info.filename for info in daftar_info}
    opf_files = [info.filename for info in daftar_info if info.filename.lower().endswith(".opf")]
    urutan_spine = []

    if opf_files:
        try:
            opf_path = opf_files[0]
            opf_dir = os.path.dirname(opf_path)
            root = ET.fromstring(zin.read(opf_path))
            manifest = {}
            for item in root.findall(".//{*}manifest/{*}item"):
                item_id = item.attrib.get("id")
                href = urllib.parse.unquote(item.attrib.get("href", "")).split("#")[0]
                if item_id and href:
                    full_path = os.path.normpath(os.path.join(opf_dir, href)).replace("\\", "/")
                    if full_path.startswith("./"):
                        full_path = full_path[2:]
                    manifest[item_id] = full_path

            for itemref in root.findall(".//{*}spine/{*}itemref"):
                idref = itemref.attrib.get("idref")
                jalur = manifest.get(idref)
                if jalur and jalur in semua_nama and jalur not in urutan_spine:
                    if jalur.lower().endswith((".xhtml", ".html", ".htm", ".xml")):
                        urutan_spine.append(jalur)
        except Exception:
            pass

    for info in daftar_info:
        fn = info.filename
        if fn.lower().endswith((".xhtml", ".html", ".htm")) and fn not in urutan_spine:
            base = os.path.basename(fn).lower()
            if base not in ("nav.xhtml", "nav.html", "toc.ncx"):
                urutan_spine.append(fn)

    return urutan_spine


def deteksi_bidang_dari_teks(teks_gabung):
    s = teks_gabung.lower()
    skor = {nama: sum(s.count(k) for k in cfg["sinyal"]) for nama, cfg in KAMUS_BIDANG_ILMU.items()}
    terbaik = max(skor.items(), key=lambda kv: kv[1])
    if terbaik[1] >= 4:
        return terbaik[0], KAMUS_BIDANG_ILMU[terbaik[0]]["panduan"]
    return "Akademik Umum", "Gunakan padanan istilah ilmiah baku KBBI yang konsisten di seluruh bab."


def proses_epub_ke_pdf(file_input, file_pdf_out, cache, file_cache, bab_awal=None, bab_akhir=None):
    if not BS4_TERSEDIA:
        return False

    file_epub_temp = f"{file_pdf_out}.tmp.epub"
    try:
        with zipfile.ZipFile(file_input, "r") as zin:
            daftar_info = zin.infolist()
            file_xhtml = urutkan_xhtml_dari_opf(zin, daftar_info)

            # Tahap 1: Deteksi bidang ilmu EPUB dari sampel bab awal
            sampel_txt = []
            for fn in file_xhtml[:6]:
                sampel_txt.append(re.sub(r"<[^>]+>", " ", zin.read(fn).decode("utf-8", errors="replace"))[:4000])
            bidang, panduan = deteksi_bidang_dari_teks(" ".join(sampel_txt))
            config.KONTEKS_BIDANG_AKTIF["bidang"] = bidang
            config.KONTEKS_BIDANG_AKTIF["panduan_istilah"] = panduan
            print(f"[*] DNA Buku EPUB : Bidang terdeteksi -> {bidang}")

            total_bab = len(file_xhtml)
            mulai = (bab_awal - 1) if bab_awal else 0
            selesai = min(bab_akhir, total_bab) if bab_akhir else total_bab

            print(f"[*] Mode EPUB -> PDF: Ditemukan {total_bab} bab XHTML (memproses bab {mulai + 1} s/d {selesai})\n")

            isi_baru_map = {}
            for idx_bab, nama_file in enumerate(file_xhtml[mulai:selesai], start=mulai + 1):
                raw_bytes = zin.read(nama_file)
                teks_xml = raw_bytes.decode("utf-8", errors="replace")

                soup = BeautifulSoup(teks_xml, "xml")
                if not soup.find("body"):
                    soup = BeautifulSoup(teks_xml, "html.parser")

                tugas_elemen = []
                daftar_item_terjemah = []

                for el in soup.find_all(TAG_BLOK_EPUB):
                    if elemen_berkelas_kode(el):
                        continue

                    punya_sub_blok = any(
                        isinstance(ank, Tag) and (ank.name in TAG_BLOK_EPUB or ank.name in ("pre", "table", "ul", "ol", "dl"))
                        for ank in el.descendants if ank is not el
                    )

                    if punya_sub_blok:
                        for ank in list(el.children):
                            if isinstance(ank, NavigableString):
                                teks_str = bersihkan_simbol(re.sub(r"\s+", " ", str(ank)).strip())
                                if len(teks_str) >= 3 and perlu_diterjemahkan(teks_str) and not apakah_blok_kode([teks_str]) and not apakah_blok_rumus_sains([teks_str]):
                                    tugas_elemen.append(("string_langsung", ank, [], None))
                                    daftar_item_terjemah.append({
                                        "kunci": teks_str,
                                        "teks_input": teks_str,
                                        "tokens": [],
                                        "indeks_mono": None,
                                    })
                        continue

                    baris_el = [b.strip() for b in el.get_text("\n").splitlines() if b.strip()]
                    if apakah_blok_kode(baris_el) or apakah_blok_rumus_sains(baris_el):
                        continue

                    inline_kode_tags = []
                    potongan_teks = []

                    def kumpulkan_teks(node):
                        for child in node.children:
                            if isinstance(child, NavigableString):
                                potongan_teks.append(str(child))
                            elif isinstance(child, Tag):
                                if child.name == "br":
                                    potongan_teks.append(" ")
                                elif child.name in TAG_KODE_EPUB or elemen_berkelas_kode(child):
                                    idx_t = len(inline_kode_tags)
                                    inline_kode_tags.append(child.__copy__())
                                    potongan_teks.append(f" [[KODE_{idx_t}]] ")
                                elif child.name in ("em", "i"):
                                    potongan_teks.append("<i>")
                                    kumpulkan_teks(child)
                                    potongan_teks.append("</i>")
                                elif child.name in ("strong", "b"):
                                    potongan_teks.append("<b>")
                                    kumpulkan_teks(child)
                                    potongan_teks.append("</b>")
                                elif child.name in ("sup", "sub"):
                                    potongan_teks.append(f"<{child.name}>")
                                    kumpulkan_teks(child)
                                    potongan_teks.append(f"</{child.name}>")
                                else:
                                    kumpulkan_teks(child)

                    kumpulkan_teks(el)
                    teks_input = bersihkan_simbol(re.sub(r"\s+", " ", "".join(potongan_teks)).strip())
                    tokens_tag = [f"[[TAGKODE_{i}]]" for i in range(len(inline_kode_tags))]
                    teks_kunci_epub = pulihkan_kode_inline(teks_input, tokens_tag) if inline_kode_tags else teks_input

                    if not teks_kunci_epub or len(teks_kunci_epub) < 2 or not perlu_diterjemahkan(teks_input):
                        continue

                    tugas_elemen.append(("blok_daun", el, inline_kode_tags, soup))
                    daftar_item_terjemah.append({
                        "kunci": teks_kunci_epub,
                        "teks_input": teks_input,
                        "tokens": tokens_tag,
                        "indeks_mono": None,
                    })

                perlu_api = any(it["kunci"] not in cache for it in daftar_item_terjemah)
                status_bab = "" if perlu_api else " [dari cache]"
                print(f" -> Memproses Bab {idx_bab}/{selesai}: {os.path.basename(nama_file)} ({len(daftar_item_terjemah)} paragraf){status_bab}...", flush=True)

                if daftar_item_terjemah:
                    hasil_terjemahan = terjemahkan_daftar_item(daftar_item_terjemah, cache)
                    if perlu_api:
                        simpan_cache(file_cache, cache)

                    for tugas, hasil_id in zip(tugas_elemen, hasil_terjemahan):
                        jenis, target, inline_tags, soup_ref = tugas
                        hasil_bersih = re.sub(r"</?(?:i|b|sup|sub)>", "", hasil_id) if jenis == "string_langsung" else hasil_id
                        if jenis == "string_langsung":
                            target.replace_with(NavigableString(f" {hasil_bersih} "))
                        else:
                            anak_tag = [c for c in target.children if isinstance(c, Tag)]
                            anak_teks = [c for c in target.children if isinstance(c, NavigableString) and c.strip()]
                            wadah = target
                            if not inline_tags and len(anak_tag) == 1 and not anak_teks and anak_tag[0].name in ("em", "i", "strong", "b", "span", "a"):
                                wadah = anak_tag[0]
                                hasil_bersih = re.sub(r"</?(?:i|b)>", "", hasil_bersih)

                            wadah.clear()
                            fragmen_html = siapkan_html_aman(hasil_bersih)
                            bagian = re.split(r"\[\[TAGKODE_(\d+)\]\]", fragmen_html)
                            for idx_b, seg in enumerate(bagian):
                                if idx_b % 2 == 0:
                                    if seg:
                                        mini = BeautifulSoup(f"<span>{seg}</span>", "html.parser").span
                                        for node_isi in list(mini.contents):
                                            if isinstance(node_isi, NavigableString):
                                                wadah.append(NavigableString(str(node_isi)))
                                            elif isinstance(node_isi, Tag):
                                                tag_baru = soup_ref.new_tag(node_isi.name)
                                                tag_baru.string = node_isi.get_text()
                                                wadah.append(tag_baru)
                                else:
                                    nomor_tag = int(seg)
                                    if 0 <= nomor_tag < len(inline_tags):
                                        wadah.append(inline_tags[nomor_tag])

                isi_baru_map[nama_file] = str(soup).encode("utf-8")

            # Perbaiki CSS EPUB agar MuPDF tidak mendorong blok kode/aside menumpuk ke puncak halaman (akibat float/absolute)
            # dan tidak melipat tabel/kode sempit secara vertikal 1 huruf per baris!
            css_stabil_mupdf = (
                "\n/* MuPDF Layout Stabilizer */\n"
                "aside, .aside, pre, .codehilite, .highlight, figure, blockquote { float: none !important; position: static !important; width: auto !important; max-width: 100% !important; }\n"
                "aside, .aside { display: block !important; border-left: 2pt solid #888 !important; padding: 4pt 8pt !important; margin: 6pt 0 !important; font-size: 0.92em !important; }\n"
                "table { float: none !important; width: 100% !important; table-layout: auto !important; border-collapse: collapse !important; }\n"
                "th, td { word-break: normal !important; overflow-wrap: normal !important; padding: 3pt 5pt !important; }\n"
                "pre, code { white-space: pre-wrap !important; word-break: normal !important; }\n"
            )
            for info in daftar_info:
                if info.filename.lower().endswith(".css"):
                    css_teks = zin.read(info.filename).decode("utf-8", errors="replace")
                    css_teks = re.sub(r"calc\([^)]*\)", "100%", css_teks)
                    css_teks += css_stabil_mupdf
                    isi_baru_map[info.filename] = css_teks.encode("utf-8")

            with zipfile.ZipFile(file_epub_temp, "w", zipfile.ZIP_DEFLATED) as zout:
                for info in daftar_info:
                    data_file = isi_baru_map.get(info.filename, zin.read(info.filename))
                    if info.filename == "mimetype":
                        zout.writestr(info, data_file, compress_type=zipfile.ZIP_STORED)
                    else:
                        zout.writestr(info, data_file, compress_type=zipfile.ZIP_DEFLATED)

        print("[*] Merender bab-bab yang sudah diterjemahkan menjadi file PDF...", flush=True)
        doc_epub_id = fitz.open(file_epub_temp)
        pdf_bytes_id = doc_epub_id.convert_to_pdf()
        doc_epub_id.close()

        doc_pdf_final = fitz.open("pdf", pdf_bytes_id)
        terjemahkan_daftar_isi_pdf(doc_pdf_final, cache, file_cache)
        doc_pdf_final.save(file_pdf_out, garbage=4, deflate=True)
        doc_pdf_final.close()
    finally:
        if os.path.exists(file_epub_temp):
            try:
                os.remove(file_epub_temp)
            except OSError:
                pass

    return True



def konversi_via_libreoffice(file_input):
    """Konversi dokumen (DOCX/ODT/RTF/dll.) ke bytes PDF menggunakan LibreOffice headless."""
    if not shutil.which("libreoffice"):
        sys.exit(
            "[!] Binary 'libreoffice' tidak ditemukan di PATH. "
            "Pasang LibreOffice untuk mengonversi format selain PDF/EPUB."
        )
    with tempfile.TemporaryDirectory(prefix="terjemah_lo_") as tmp_dir:
        cmd = ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", tmp_dir, file_input]
        r = subprocess.run(cmd, capture_output=True, text=True)
        nama_pdf = os.path.splitext(os.path.basename(file_input))[0] + ".pdf"
        jalur_pdf = os.path.join(tmp_dir, nama_pdf)
        if r.returncode == 0 and os.path.exists(jalur_pdf):
            with open(jalur_pdf, "rb") as f:
                return f.read()
        sys.exit(f"[!] Gagal membuka/mengonversi format {os.path.splitext(file_input)[1]}: {r.stderr.strip()}")
