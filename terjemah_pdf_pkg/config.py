"""Konfigurasi aplikasi, pembacaan environment/.env aman, dan state runtime."""

import os


def muat_dotenv(jalur=".env"):
    """Muat file .env secara aman tanpa menimpa environment variable yang sudah ada."""
    kandidat = [
        jalur,
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"),
    ]
    for path in kandidat:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                for baris in f:
                    s = baris.strip()
                    if not s or s.startswith("#") or "=" not in s:
                        continue
                    kunci, nilai = s.split("=", 1)
                    kunci = kunci.strip()
                    nilai = nilai.strip().strip('"').strip("'")
                    if kunci and kunci not in os.environ:
                        os.environ[kunci] = nilai
        except OSError:
            pass
        break


muat_dotenv()


class TerjemahGagal(Exception):
    """Dilempar ketika seluruh mesin penerjemah gagal menerjemahkan teks."""


GEMINI_API_KEYS = [
    k.strip() for k in os.environ.get("GEMINI_API_KEY", "").split(",") if k.strip()
]
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""

GEMINI_MODELS = [
    "gemini-flash-latest",
    "gemini-3-flash-preview",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-flash-lite-latest",
]

DEEPL_API_KEY = os.environ.get("DEEPL_API_KEY", "").strip()
DEEPL_HABIS = False
PRIORITAS_DEEPL = False
GEMINI_ONLY = False
VERBOSE = False

EMAIL_MYMEMORY = os.environ.get("MYMEMORY_EMAIL", "").strip()

_env_model_path = os.environ.get("DOCLAYOUT_MODEL_PATH", "").strip()
DOCLAYOUT_ONNX_CANDIDATES = (
    [_env_model_path] if _env_model_path else []
) + [
    os.path.expanduser("~/.cache/babeldoc/models/doclayout_yolo_docstructbench_imgsz1024.onnx"),
]

_env_font_dirs = [
    d.strip() for d in os.environ.get("TERJEMAH_FONT_DIRS", "").split(os.pathsep) if d.strip()
]
FONT_DIRS = _env_font_dirs + [
    "/usr/share/fonts/opentype/urw-base35",
    "/usr/share/fonts/truetype/liberation",
    "/usr/share/fonts/truetype/dejavu",
]

UA = "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"

GOOGLE_ENDPOINTS = [
    ("gtx", "https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=id&dt=t"),
    ("chrome-ex", "https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl=en&tl=id"),
    ("webapp", "https://translate.google.com/translate_a/single?client=webapp&sl=en&tl=id&dt=t"),
    ("at", "https://translate.googleapis.com/translate_a/t?client=at&sl=en&tl=id"),
]

LINGVA_HOSTS = [
    "https://lingva.ml",
    "https://translate.plausibility.cloud",
    "https://lingva.lunar.icu",
]

URL_MYMEMORY = "https://api.mymemory.translated.net/get"

JEDA_MIN, JEDA_MAX = 1.8, 3.4
BATAS_GOOGLE = 3400
BATAS_LINGVA = 1600
BATAS_MYMEMORY = 450

IP_CACHE = {}
GEMINI_KEY_ENDPOINTS = {}
GEMINI_COOLDOWN_SAMPAI = {}
ENDPOINT_COOLDOWN_SAMPAI = {}
LINGVA_MATI = set()
MYMEMORY_HABIS = False

PAKAI_HTMLBOX = True

KONTEKS_BIDANG_AKTIF = {
    "bidang": "Akademik Umum",
    "panduan_istilah": "",
    "entitas_otomatis": [],
    "adalah_novel": False,
}
