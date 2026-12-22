#!/usr/bin/env python3
"""
Terjemahkan E-Book Universal (PDF, EPUB, DOCX, FB2, XPS, CBZ) — Lintas Disiplin Ilmu (EN -> ID)
dengan Arsitektur 2-Pass Adaptive DNA Profiling + AI Visual Layout (DocLayout-YOLO ONNX) +
Pencocokan Font Penerbit + Perlindungan Rumus Matematika/Fisika/Kimia & Kode Pemrograman.
"""

import argparse
import os
import sys

from terjemah_pdf_pkg import __version__, config
from terjemah_pdf_pkg.pipeline import proses_dokumen


def buat_parser():
    parser = argparse.ArgumentParser(
        prog="terjemah_pdf.py",
        description=(
            "Penerjemah E-Book Universal (PDF, EPUB, DOCX, FB2, XPS, CBZ) EN -> ID "
            "dengan perlindungan rumus, kode, dan tata letak."
        ),
    )
    parser.add_argument(
        "file_input",
        help="Jalur file input (.pdf, .epub, .docx, .odt, .rtf, .fb2, .mobi, .xps, .cbz, .txt)",
    )
    parser.add_argument(
        "hal_awal",
        nargs="?",
        type=int,
        default=None,
        help="Halaman/bab awal (opsional, 1-indexed)",
    )
    parser.add_argument(
        "hal_akhir",
        nargs="?",
        type=int,
        default=None,
        help="Halaman/bab akhir (opsional, 1-indexed)",
    )
    grup_visual = parser.add_mutually_exclusive_group()
    grup_visual.add_argument(
        "--visual",
        action="store_true",
        help="Paksa aktifkan AI Visual Layout Detector (DocLayout-YOLO ONNX) di semua halaman",
    )
    grup_visual.add_argument(
        "--cepat",
        action="store_true",
        help="Nonaktifkan AI Visual Layout Detector agar proses lebih cepat untuk buku teks polos",
    )
    parser.add_argument(
        "--deepl",
        action="store_true",
        help="Prioritaskan DeepL API sebagai mesin penerjemah utama",
    )
    parser.add_argument(
        "--gemini-only",
        action="store_true",
        help="Gunakan hanya Gemini AI tanpa fallback ke DeepL/Google/Lingva",
    )
    parser.add_argument(
        "--reset-cache",
        action="store_true",
        help="Pindahkan cache lama dan mulai terjemahan dari awal",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Jalur custom ke model DocLayout-YOLO ONNX",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Tampilkan informasi debug tambahan jika terjadi error pada komponen opsional",
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv=None):
    parser = buat_parser()
    args = parser.parse_args(argv)

    if args.hal_awal is not None and args.hal_awal < 1:
        parser.error("hal_awal harus >= 1")
    if args.hal_akhir is not None and args.hal_akhir < 1:
        parser.error("hal_akhir harus >= 1")
    if args.hal_awal is not None and args.hal_akhir is not None and args.hal_akhir < args.hal_awal:
        parser.error("hal_akhir harus >= hal_awal")

    config.PRIORITAS_DEEPL = args.deepl
    config.GEMINI_ONLY = args.gemini_only
    config.VERBOSE = args.verbose

    if args.model_path:
        expanded = os.path.expanduser(args.model_path)
        if expanded not in config.DOCLAYOUT_ONNX_CANDIDATES:
            config.DOCLAYOUT_ONNX_CANDIDATES.insert(0, expanded)

    paksa_vis = True if args.visual else (False if args.cepat else None)
    proses_dokumen(
        args.file_input,
        hal_awal=args.hal_awal,
        hal_akhir=args.hal_akhir,
        paksa_visual=paksa_vis,
        reset_cache=args.reset_cache,
    )


if __name__ == "__main__":
    main()
