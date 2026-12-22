"""Mesin penerjemah multi-jalur (Gemini AI, DeepL API, Google Translate, Lingva, MyMemory) dengan HTTP aman."""

import html as html_lib
import http.client
import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request

from terjemah_pdf_pkg import config
from terjemah_pdf_pkg.patterns import KAMUS_SEL_TABEL_CS
from terjemah_pdf_pkg.text_utils import (
    bersihkan_markup_llm,
    bersihkan_simbol,
    buat_instruksi_sistem,
    haluskan_sapaan,
    jeda,
    lindungi_kode_inline,
    masih_bahasa_inggris,
    pecah,
    perlu_diterjemahkan,
    pulihkan_kode_inline,
    terjemahan_cacat_llm,
)


class _SNIHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection ke IP hasil DoH sambil mempertahankan SNI hostname asli."""

    def __init__(self, ip, sni_host, timeout=40, context=None):
        super().__init__(ip, port=443, timeout=timeout, context=context)
        self._sni_host = sni_host

    def connect(self):
        sock = socket.create_connection((self.host, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self._sni_host)


def resolve_doh(host):
    """Resolve hostname via Cloudflare DNS-over-HTTPS (1.1.1.1) sebagai fallback jika DNS lokal gagal."""
    if host in config.IP_CACHE:
        return config.IP_CACHE[host]
    try:
        req = urllib.request.Request(
            f"https://1.1.1.1/dns-query?name={urllib.parse.quote(host)}&type=A",
            headers={"Accept": "application/dns-json", "User-Agent": config.UA},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                for ans in data.get("Answer", []):
                    if ans.get("type") == 1:
                        config.IP_CACHE[host] = ans["data"]
                        return ans["data"]
    except Exception as e:
        if config.VERBOSE:
            print(f"   [debug] DoH gagal untuk {host}: {e}")
    return None


def http_request(url, method="GET", headers=None, data=None, timeout=40):
    """
    Kirim permintaan HTTP(S) secara aman menggunakan urllib/http.client (tanpa subprocess curl,
    sehingga header autentikasi/API key tidak pernah terekspos di argumen proses sistem).
    """
    hdrs = {"User-Agent": config.UA}
    if headers:
        hdrs.update(headers)

    body_bytes = data.encode("utf-8") if isinstance(data, str) else data
    if body_bytes is not None and method == "GET":
        method = "POST"

    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""

    if host in config.IP_CACHE:
        return _http_via_ip(parsed, config.IP_CACHE[host], method, hdrs, body_bytes, timeout)

    req = urllib.request.Request(url, data=body_bytes, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), 0
    except urllib.error.HTTPError as e:
        isi = ""
        try:
            isi = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        return e.code, isi, 0
    except urllib.error.URLError as e:
        if isinstance(e.reason, socket.gaierror) and host:
            ip = resolve_doh(host)
            if ip:
                return _http_via_ip(parsed, ip, method, hdrs, body_bytes, timeout)
        return 0, str(e.reason), 1
    except Exception as e:
        return 0, str(e), 1


def _http_via_ip(parsed, ip, method, hdrs, body_bytes, timeout):
    host = parsed.hostname or ""
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    req_hdrs = dict(hdrs)
    req_hdrs.setdefault("Host", host)
    conn = None
    try:
        ctx = ssl.create_default_context()
        conn = _SNIHTTPSConnection(ip, host, timeout=timeout, context=ctx)
        conn.request(method, path, body=body_bytes, headers=req_hdrs)
        resp = conn.getresponse()
        isi = resp.read().decode("utf-8", errors="replace")
        return resp.status, isi, 0
    except Exception as e:
        return 0, str(e), 1
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


# ==============================================================================
# Mesin 1: Gemini AI (Adaptif Bidang Ilmu)
# ==============================================================================

def urai_json_array_gemini(teks_jawaban):
    teks_bersih = teks_jawaban.strip()
    if teks_bersih.startswith("```"):
        teks_bersih = re.sub(r"^```(?:json)?\s*", "", teks_bersih)
        teks_bersih = re.sub(r"\s*```$", "", teks_bersih)
    awal = teks_bersih.find("[")
    akhir = teks_bersih.rfind("]")
    if awal != -1 and akhir != -1 and akhir > awal:
        data = json.loads(teks_bersih[awal : akhir + 1])
        if isinstance(data, list) and all(isinstance(x, str) for x in data):
            return data
    return None


def kandidat_endpoint_gemini(api_key, model):
    """
    Hasilkan daftar kandidat (host, url, headers_dict) untuk sebuah API/Auth Key Gemini.
    Key selalu dikirim melalui header `x-goog-api-key` (tidak pernah di URL query string).
    """
    hdr = {"x-goog-api-key": api_key}
    jalur_genlang = [
        (
            "generativelanguage.googleapis.com",
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            dict(hdr),
        ),
    ]
    jalur_vertex = [
        (
            "aiplatform.googleapis.com",
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
            dict(hdr),
        ),
    ]
    if api_key in config.GEMINI_KEY_ENDPOINTS:
        host_ok, tpl_ok, hdr_ok = config.GEMINI_KEY_ENDPOINTS[api_key]
        utama = [(host_ok, tpl_ok.format(model=model), dict(hdr_ok))]
        sisanya = [x for x in (jalur_genlang + jalur_vertex) if x[1] != utama[0][1]]
        return utama + sisanya
    return jalur_genlang + jalur_vertex


def gemini_terjemahkan_batch(daftar_paragraf):
    if not config.GEMINI_API_KEYS:
        return None

    payload = {
        "systemInstruction": {
            "role": "system",
            "parts": [{"text": buat_instruksi_sistem()}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": json.dumps(daftar_paragraf, ensure_ascii=False)}],
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    body_json = json.dumps(payload, ensure_ascii=False)

    sekarang = time.time()
    pasangan_aktif, pasangan_cooldown = [], []
    for k_idx, api_k in enumerate(config.GEMINI_API_KEYS):
        for model in config.GEMINI_MODELS:
            id_slot = f"key{k_idx + 1}:{model}"
            if config.GEMINI_COOLDOWN_SAMPAI.get(id_slot, 0) <= sekarang:
                pasangan_aktif.append((k_idx, api_k, model, id_slot))
            else:
                pasangan_cooldown.append((k_idx, api_k, model, id_slot))

    for k_idx, api_k, model, id_slot in (pasangan_aktif + pasangan_cooldown):
        daftar_ep = kandidat_endpoint_gemini(api_k, model)
        batas_coba = 1 if api_k in config.GEMINI_KEY_ENDPOINTS else len(daftar_ep)
        status_terakhir, isi_terakhir = 0, ""

        for _host, url, auth_hdr in daftar_ep[:batas_coba]:
            headers = dict(auth_hdr)
            headers["Content-Type"] = "application/json"
            status, isi, _ = http_request(url, method="POST", headers=headers, data=body_json, timeout=65)
            status_terakhir, isi_terakhir = status, isi

            if status == 200:
                try:
                    resp = json.loads(isi)
                    teks_out = resp["candidates"][0]["content"]["parts"][0]["text"]
                    hasil_list = urai_json_array_gemini(teks_out)
                    if hasil_list and len(hasil_list) == len(daftar_paragraf):
                        config.GEMINI_COOLDOWN_SAMPAI.pop(id_slot, None)
                        return [haluskan_sapaan(bersihkan_simbol(h.strip())) for h in hasil_list]
                except Exception as e:
                    print(f"   [!] Respons Gemini ({id_slot}) tidak sesuai format: {e}")
                    break

            if status == 503:
                print(
                    f"   [i] Gemini '{id_slot}' sibuk sesaat (HTTP 503), rotasi & cooldown singkat 12 detik...",
                    flush=True,
                )
                config.GEMINI_COOLDOWN_SAMPAI[id_slot] = time.time() + 12.0
                time.sleep(1.0)
                break

            if status == 429:
                print(
                    f"   [i] Gemini '{id_slot}' mencapai batas RPM/kuota (HTTP 429), rotasi ke Key/Model berikutnya...",
                    flush=True,
                )
                config.GEMINI_COOLDOWN_SAMPAI[id_slot] = time.time() + 65.0
                time.sleep(1.0)
                break

            if status == 404:
                config.GEMINI_COOLDOWN_SAMPAI[id_slot] = time.time() + 86400.0
                break

            continue

        if status_terakhir in (400, 401, 403):
            print(
                f"   [!] Gemini Key #{k_idx + 1} ditolak pada '{model}' (HTTP {status_terakhir}): {isi_terakhir[:140]}"
            )
            config.GEMINI_COOLDOWN_SAMPAI[id_slot] = time.time() + 600.0

    return None


def verifikasi_gemini_api_key():
    """
    Verifikasi daftar GEMINI_API_KEYS dengan tes POST `:generateContent` langsung
    + Auto-Discovery model aktif dari `GET /v1beta/models`.
    """
    if not config.GEMINI_API_KEYS:
        config.GEMINI_API_KEY = ""
        return False

    ping_body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": "ok"}]}],
        "generationConfig": {"maxOutputTokens": 4},
    })

    key_valid = []
    model_aktif_ditemukan = []

    for idx, k in enumerate(config.GEMINI_API_KEYS, start=1):
        hdr = {"x-goog-api-key": k}
        kandidat_uji = [
            (
                "generativelanguage.googleapis.com",
                "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                dict(hdr),
            ),
            (
                "aiplatform.googleapis.com",
                "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
                dict(hdr),
            ),
        ]

        daftar_model_uji = list(model_aktif_ditemukan) + [
            m for m in config.GEMINI_MODELS if m not in model_aktif_ditemukan
        ]
        st_list, isi_list, _ = http_request(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers=hdr,
            timeout=12,
        )
        if st_list == 200:
            try:
                models_json = json.loads(isi_list).get("models", [])
                flash_live = []
                for m_obj in models_json:
                    m_name = (m_obj.get("name") or "").replace("models/", "")
                    methods = m_obj.get("supportedGenerationMethods") or []
                    if (
                        "generateContent" in methods
                        and "flash" in m_name.lower()
                        and not any(x in m_name.lower() for x in ("tts", "image", "audio", "exp-03", "1.5", "2.0"))
                    ):
                        flash_live.append(m_name)
                flash_live.sort(reverse=True)
                for m_baru in flash_live:
                    if m_baru not in daftar_model_uji:
                        daftar_model_uji.append(m_baru)
            except Exception as e:
                if config.VERBOSE:
                    print(f"   [debug] Gagal mengurai daftar model Gemini: {e}")

        berhasil_key = False
        status_utama, isi_utama = 0, ""
        sudah_uji = set()
        antrean_model = list(daftar_model_uji)

        while antrean_model and not berhasil_key:
            model_uji = antrean_model.pop(0)
            if model_uji in sudah_uji:
                continue
            sudah_uji.add(model_uji)

            for idx_ep, (host, tpl, ep_hdr) in enumerate(kandidat_uji):
                url_tes = tpl.format(model=model_uji)
                req_hdr = dict(ep_hdr)
                req_hdr["Content-Type"] = "application/json"
                st, isi, _ = http_request(url_tes, method="POST", headers=req_hdr, data=ping_body, timeout=15)
                if idx_ep == 0 and status_utama == 0:
                    status_utama, isi_utama = st, isi

                if st == 404 and "use models/" in isi:
                    m_rek = re.search(r"use\s+models/([a-zA-Z0-9._-]+)", isi)
                    if m_rek:
                        model_rek = m_rek.group(1).rstrip(".,;:")
                        if model_rek not in sudah_uji:
                            antrean_model.insert(0, model_rek)
                    break

                if st in (200, 429, 503):
                    config.GEMINI_KEY_ENDPOINTS[k] = (host, tpl, ep_hdr)
                    key_valid.append(k)
                    if model_uji not in model_aktif_ditemukan:
                        model_aktif_ditemukan.append(model_uji)
                    berhasil_key = True
                    label_ep = "Gemini API (x-goog-api-key)" if "generativelanguage" in host else "Vertex Express"
                    ket_st = f"aktif ({model_uji})" if st == 200 else f"terverifikasi ({model_uji}, cooldown HTTP {st})"
                    print(f"[*] Gemini Key #{idx} ('...{k[-5:]}') -> {label_ep} [{ket_st}]")
                    break
                if st == 0:
                    key_valid.append(k)
                    berhasil_key = True
                    break

        if not berhasil_key:
            print(f"[!] Info: Gemini API Key #{idx} ('...{k[-5:]}') ditolak (HTTP {status_utama}): {isi_utama[:180]}")

    if model_aktif_ditemukan:
        config.GEMINI_MODELS = model_aktif_ditemukan + [
            m for m in config.GEMINI_MODELS if m not in model_aktif_ditemukan
        ]
    config.GEMINI_API_KEYS = key_valid
    config.GEMINI_API_KEY = config.GEMINI_API_KEYS[0] if config.GEMINI_API_KEYS else ""
    if config.GEMINI_API_KEYS:
        print(
            f"[*] Gemini Auth   : {len(config.GEMINI_API_KEYS)} API Key siap digunakan "
            f"(model: {config.GEMINI_MODELS[0]}, auto-rotasi aktif!)"
        )
        return True
    print("[!] Semua Gemini API Key gagal diverifikasi -> beralih ke jalur cadangan Google/Lingva.")
    return False


# ==============================================================================
# Mesin 1B: DeepL API (Free `:fx` / Pro)
# ==============================================================================

def siapkan_xml_deepl(teks):
    """Bungkus placeholder [[KODE_i]] dengan `<x>...</x>` & jaga tag `<i>/<b>/<sup>/<sub>` valid XML untuk DeepL."""
    s = teks
    peta_tag = [
        (r"<\s*i\s*>", "\x02IO\x03"), (r"<\s*/\s*i\s*>", "\x02IC\x03"),
        (r"<\s*b\s*>", "\x02BO\x03"), (r"<\s*/\s*b\s*>", "\x02BC\x03"),
        (r"<\s*sup\s*>", "\x02SUPO\x03"), (r"<\s*/\s*sup\s*>", "\x02SUPC\x03"),
        (r"<\s*sub\s*>", "\x02SUBO\x03"), (r"<\s*/\s*sub\s*>", "\x02SUBC\x03"),
    ]
    for pola, mk in peta_tag:
        s = re.sub(pola, mk, s, flags=re.IGNORECASE)
    s = html_lib.escape(s, quote=False)
    for mk, tag in [
        ("\x02IO\x03", "<i>"), ("\x02IC\x03", "</i>"),
        ("\x02BO\x03", "<b>"), ("\x02BC\x03", "</b>"),
        ("\x02SUPO\x03", "<sup>"), ("\x02SUPC\x03", "</sup>"),
        ("\x02SUBO\x03", "<sub>"), ("\x02SUBC\x03", "</sub>"),
    ]:
        s = s.replace(mk, tag)
    s = re.sub(r"(\[\[(?:KODE|TAGKODE)_\d+\]\])", r"<x>\1</x>", s)
    return s


def bersihkan_xml_deepl(teks):
    s = re.sub(r"</?x>", "", teks)
    return (
        s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )


def deepl_terjemahkan_batch(daftar_paragraf):
    """Kirim batch paragraf ke DeepL API Free/Pro dengan perlindungan penuh placeholder & tag gaya."""
    if not config.DEEPL_API_KEY or config.DEEPL_HABIS or not daftar_paragraf:
        return None

    host = "api-free.deepl.com" if config.DEEPL_API_KEY.endswith(":fx") else "api.deepl.com"
    url = f"https://{host}/v2/translate"

    teks_xml = [siapkan_xml_deepl(p) for p in daftar_paragraf]
    payload = {
        "text": teks_xml,
        "source_lang": "EN",
        "target_lang": "ID",
        "tag_handling": "xml",
        "ignore_tags": ["x"],
        "preserve_formatting": True,
    }
    body_json = json.dumps(payload, ensure_ascii=False)
    headers = {
        "Authorization": f"DeepL-Auth-Key {config.DEEPL_API_KEY}",
        "Content-Type": "application/json",
    }

    for percobaan in range(2):
        status, isi, _ = http_request(url, method="POST", headers=headers, data=body_json, timeout=45)

        if status == 200:
            try:
                data = json.loads(isi)
                tr_list = data.get("translations", [])
                if len(tr_list) == len(daftar_paragraf):
                    return [
                        haluskan_sapaan(bersihkan_simbol(bersihkan_xml_deepl(item["text"]).strip()))
                        for item in tr_list
                    ]
            except Exception as e:
                print(f"   [!] Respons DeepL tidak sesuai format: {e}")
                return None

        if status == 456:
            config.DEEPL_HABIS = True
            print("   [!] Kuota karakter DeepL API Anda sudah habis (HTTP 456) -> beralih ke mesin lain.", flush=True)
            return None
        if status == 403:
            config.DEEPL_HABIS = True
            print("   [!] DeepL API Key ditolak (HTTP 403) -> periksa kembali API Key DeepL Anda.", flush=True)
            return None
        if status in (429, 503, 529) and percobaan == 0:
            time.sleep(3.0)
            continue
        return None
    return None


def verifikasi_deepl_api_key():
    """Cek status & sisa kuota karakter DeepL API Free/Pro melalui endpoint `/v2/usage`."""
    if not config.DEEPL_API_KEY:
        return False
    host = "api-free.deepl.com" if config.DEEPL_API_KEY.endswith(":fx") else "api.deepl.com"
    url = f"https://{host}/v2/usage"
    st, isi, _ = http_request(
        url,
        headers={"Authorization": f"DeepL-Auth-Key {config.DEEPL_API_KEY}"},
        timeout=12,
    )
    if st == 200:
        try:
            u = json.loads(isi)
            terpakai = int(u.get("character_count", 0))
            batas = int(u.get("character_limit", 0))
            sisa = max(0, batas - terpakai)
            if batas > 0 and sisa <= 0:
                config.DEEPL_HABIS = True
                print(f"[!] DeepL Auth    : kuota habis ({terpakai:,} / {batas:,} karakter).")
                return False
            print(f"[*] DeepL Auth    : aktif (sisa {sisa:,} / {batas:,} karakter)")
            return True
        except Exception:
            print("[*] DeepL Auth    : aktif")
            return True
    if st == 0:
        return True
    print(f"[!] Info: DeepL API Key gagal diverifikasi (HTTP {st}): {isi[:120]}")
    config.DEEPL_API_KEY = ""
    return False


# ==============================================================================
# Mesin 2: Google / Lingva / MyMemory
# ==============================================================================

def urai_jawaban_google(isi):
    isi_bersih = isi.lstrip()
    if not (isi_bersih.startswith("[") or isi_bersih.startswith("{")):
        return None
    data = json.loads(isi_bersih)

    if isinstance(data, dict) and "sentences" in data:
        return "".join(s.get("trans", "") for s in data["sentences"] if isinstance(s, dict))

    if isinstance(data, list) and data:
        if isinstance(data[0], str):
            return "".join(x for x in data if isinstance(x, str))
        if isinstance(data[0], list):
            if data[0] and isinstance(data[0][0], list):
                return "".join(x[0] for x in data[0] if isinstance(x, list) and x and isinstance(x[0], str))
            if data[0] and isinstance(data[0][0], str):
                return "".join(x[0] for x in data if isinstance(x, list) and x and isinstance(x[0], str))
    return None


def google_panggil_endpoint(_nama, url, teks):
    body = urllib.parse.urlencode({"q": teks})
    status, isi, _ = http_request(
        url,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded; charset=utf-8"},
        data=body,
        timeout=40,
    )
    return status, isi


def google(teks):
    sekarang = time.time()
    urutan = [
        ep for ep in config.GOOGLE_ENDPOINTS if config.ENDPOINT_COOLDOWN_SAMPAI.get(ep[0], 0) <= sekarang
    ]
    for nama, url in urutan:
        status, isi = google_panggil_endpoint(nama, url, teks)
        if status == 200:
            try:
                hasil = urai_jawaban_google(isi)
                if hasil and hasil.strip():
                    config.ENDPOINT_COOLDOWN_SAMPAI.pop(nama, None)
                    return hasil
            except Exception as e:
                if config.VERBOSE:
                    print(f"   [debug] Gagal mengurai respons Google ({nama}): {e}")

        dibatasi = status in (302, 429, 503) or "unusual traffic" in isi.lower() or "/sorry/" in isi
        if dibatasi:
            print(
                f"   [i] Jalur Google '{nama}' terkena limit (HTTP {status}), cooldown 3 menit & pindah jalur...",
                flush=True,
            )
            config.ENDPOINT_COOLDOWN_SAMPAI[nama] = time.time() + 180.0
            continue

    return None


def lingva_sekali(potong):
    q = urllib.parse.quote(potong, safe="")
    for host in config.LINGVA_HOSTS:
        if host in config.LINGVA_MATI:
            continue
        url = f"{host}/api/v1/en/id/{q}"
        status, isi, _ = http_request(url, timeout=30)
        if status == 200 and isi.lstrip().startswith("{"):
            try:
                terj = json.loads(isi).get("translation", "")
                if terj and terj.strip():
                    return terj.strip()
            except Exception:
                pass
        config.LINGVA_MATI.add(host)
    return None


def lingva(teks):
    if len(config.LINGVA_MATI) == len(config.LINGVA_HOSTS):
        return None
    hasil = []
    for potong in pecah(teks, config.BATAS_LINGVA):
        t = lingva_sekali(potong)
        if t is None:
            return None
        hasil.append(t)
        time.sleep(0.8)
    return " ".join(hasil)


def mymemory(teks):
    if config.MYMEMORY_HABIS:
        return None
    hasil = []
    for potong in pecah(teks, config.BATAS_MYMEMORY, pakai_byte=True):
        params = {"q": potong, "langpair": "en|id"}
        if config.EMAIL_MYMEMORY:
            params["de"] = config.EMAIL_MYMEMORY
        url = f"{config.URL_MYMEMORY}?{urllib.parse.urlencode(params)}"
        status, isi, _ = http_request(url, timeout=30)
        try:
            data = json.loads(isi)
        except Exception:
            return None
        terjemah = (data.get("responseData") or {}).get("translatedText", "") or ""
        if str(data.get("responseStatus")) != "200" or "MYMEMORY WARNING" in terjemah:
            pesan = data.get("responseDetails") or terjemah
            if "FREE TRANSLATIONS" in str(pesan).upper() or "QUOTA" in str(pesan).upper():
                config.MYMEMORY_HABIS = True
            return None
        hasil.append(terjemah.strip())
        time.sleep(1)
    return " ".join(hasil)


def terjemahkan_satu_terlindungi(teks_asli, token_eksternal=None, indeks_mono=None):
    if not perlu_diterjemahkan(teks_asli):
        return pulihkan_kode_inline(teks_asli, token_eksternal, indeks_mono)

    teks_aman, mapping = lindungi_kode_inline(teks_asli, token_eksternal)
    if not perlu_diterjemahkan(teks_aman):
        return pulihkan_kode_inline(teks_asli, token_eksternal, indeks_mono)

    if len(teks_aman) <= 45 and teks_aman in KAMUS_SEL_TABEL_CS:
        return pulihkan_kode_inline(KAMUS_SEL_TABEL_CS[teks_aman], mapping, indeks_mono)

    if config.GEMINI_API_KEY:
        for ulang in range(2):
            hasil_list = gemini_terjemahkan_batch([teks_aman])
            if hasil_list:
                kandidat = bersihkan_markup_llm(hasil_list[0])
                if not terjemahan_cacat_llm(teks_aman, kandidat):
                    return pulihkan_kode_inline(kandidat, mapping, indeks_mono)
                if ulang == 0:
                    print("   [i] Mendeteksi cacat LLM pada hasil tunggal, mencoba ulang via Gemini...", flush=True)

    if config.DEEPL_API_KEY and not config.DEEPL_HABIS and not config.GEMINI_ONLY:
        hasil_dl = deepl_terjemahkan_batch([teks_aman])
        if hasil_dl:
            kandidat_dl = bersihkan_markup_llm(hasil_dl[0])
            if not terjemahan_cacat_llm(teks_aman, kandidat_dl):
                return pulihkan_kode_inline(kandidat_dl, mapping, indeks_mono)

    if config.GEMINI_ONLY:
        raise config.TerjemahGagal(teks_asli[:60])

    for batas_g in (config.BATAS_GOOGLE, 1500):
        bagian = []
        ok = True
        for potong in pecah(teks_aman, batas_g):
            terj = google(potong)
            if terj is None:
                ok = False
                break
            bagian.append(haluskan_sapaan(bersihkan_simbol(terj.strip())))
            jeda()
        if ok and bagian:
            hasil = " ".join(bagian)
            if masih_bahasa_inggris(teks_aman, hasil):
                print("   [i] Google membalas teks Inggris (terkena limit senyap), pindah mesin cadangan...", flush=True)
                continue
            return pulihkan_kode_inline(hasil, mapping, indeks_mono)

    for nama_mesin, fungsi_mesin in [("Lingva", lingva), ("MyMemory", mymemory)]:
        print(f"   [i] Beralih ke {nama_mesin}...", flush=True)
        terj = fungsi_mesin(teks_aman)
        if terj:
            jeda()
            return pulihkan_kode_inline(haluskan_sapaan(bersihkan_simbol(terj)), mapping, indeks_mono)

    if config.GEMINI_API_KEY:
        print("   [i] Semua jalur cadangan buntu, memaksa ulang lewat Gemini setelah jeda 15 detik...", flush=True)
        time.sleep(15)
        hasil_list = gemini_terjemahkan_batch([teks_aman])
        if hasil_list:
            kandidat = bersihkan_markup_llm(hasil_list[0])
            if not terjemahan_cacat_llm(teks_aman, kandidat):
                return pulihkan_kode_inline(kandidat, mapping, indeks_mono)

    raise config.TerjemahGagal(teks_asli[:60])


def terjemahkan_daftar_item(daftar_item, cache):
    """Terjemahkan daftar item `{'kunci', 'teks_input', 'tokens'}` menggunakan Gemini Batch / DeepL / Fallback + Cache."""
    hasil = [None] * len(daftar_item)
    perlu_indeks = []
    for idx, it in enumerate(daftar_item):
        k = it["kunci"]
        if k in cache:
            hasil[idx] = cache[k]
        elif not perlu_diterjemahkan(it["teks_input"]):
            hasil[idx] = cache.get(k, pulihkan_kode_inline(it["teks_input"], it["tokens"], it.get("indeks_mono")))
        else:
            perlu_indeks.append(idx)

    antrean = []
    for idx in perlu_indeks:
        it = daftar_item[idx]
        teks_aman, mapping = lindungi_kode_inline(it["teks_input"], it["tokens"])
        if len(teks_aman) <= 45 and teks_aman in KAMUS_SEL_TABEL_CS:
            val_kamus = pulihkan_kode_inline(KAMUS_SEL_TABEL_CS[teks_aman], mapping, it.get("indeks_mono"))
            cache[it["kunci"]] = val_kamus
            hasil[idx] = val_kamus
        else:
            antrean.append((idx, it, teks_aman, mapping))

    def _kirim_batch_gemini(daftar_k):
        if not config.GEMINI_API_KEY or not daftar_k:
            return
        daftar_k_copy = list(daftar_k)
        pos = 0
        while pos < len(daftar_k_copy):
            batch = []
            total_kar = 0
            while pos < len(daftar_k_copy) and len(batch) < 12:
                calon = daftar_k_copy[pos]
                if batch and total_kar + len(calon[2]) > 5500:
                    break
                batch.append(calon)
                total_kar += len(calon[2])
                pos += 1

            teks_batch = [b[2] for b in batch]
            terj_batch = gemini_terjemahkan_batch(teks_batch)
            if terj_batch and len(terj_batch) == len(batch):
                cacat_indices = []
                for idx_b, (orig_idx, it, teks_aman, mapping) in enumerate(batch):
                    kandidat = bersihkan_markup_llm(terj_batch[idx_b])
                    if terjemahan_cacat_llm(teks_aman, kandidat):
                        cacat_indices.append((orig_idx, it, teks_aman, mapping))
                    else:
                        val = pulihkan_kode_inline(kandidat, mapping, it.get("indeks_mono"))
                        cache[it["kunci"]] = val
                        hasil[orig_idx] = val
                if cacat_indices:
                    print(
                        f"   [i] {len(cacat_indices)} paragraf terdeteksi cacat/bocor dari Gemini, "
                        "menerjemahkan ulang secara terpisah...",
                        flush=True,
                    )
                    ulang_batch = gemini_terjemahkan_batch([c[2] for c in cacat_indices])
                    if ulang_batch and len(ulang_batch) == len(cacat_indices):
                        for idx_u, (orig_idx, it, teks_aman, mapping) in enumerate(cacat_indices):
                            kandidat_u = bersihkan_markup_llm(ulang_batch[idx_u])
                            if not terjemahan_cacat_llm(teks_aman, kandidat_u):
                                val = pulihkan_kode_inline(kandidat_u, mapping, it.get("indeks_mono"))
                                cache[it["kunci"]] = val
                                hasil[orig_idx] = val
                time.sleep(0.6)

    def _kirim_batch_deepl(daftar_k):
        if not config.DEEPL_API_KEY or config.DEEPL_HABIS or not daftar_k:
            return
        pos = 0
        while pos < len(daftar_k) and not config.DEEPL_HABIS:
            batch = []
            total_kar = 0
            while pos < len(daftar_k) and len(batch) < 25:
                calon = daftar_k[pos]
                if batch and total_kar + len(calon[2]) > 14000:
                    break
                batch.append(calon)
                total_kar += len(calon[2])
                pos += 1
            terj_batch = deepl_terjemahkan_batch([b[2] for b in batch])
            if terj_batch and len(terj_batch) == len(batch):
                for idx_b, (orig_idx, it, teks_aman, mapping) in enumerate(batch):
                    kandidat = bersihkan_markup_llm(terj_batch[idx_b])
                    if not terjemahan_cacat_llm(teks_aman, kandidat):
                        val = pulihkan_kode_inline(kandidat, mapping, it.get("indeks_mono"))
                        cache[it["kunci"]] = val
                        hasil[orig_idx] = val
                time.sleep(0.4)

    if config.PRIORITAS_DEEPL:
        _kirim_batch_deepl(antrean)
        sisa_1 = [x for x in antrean if hasil[x[0]] is None]
        _kirim_batch_gemini(sisa_1)
    else:
        _kirim_batch_gemini(antrean)
        if not config.GEMINI_ONLY:
            sisa_1 = [x for x in antrean if hasil[x[0]] is None]
            if sisa_1 and config.DEEPL_API_KEY and not config.DEEPL_HABIS:
                print(
                    f"   [i] Gemini tidak mengembalikan {len(sisa_1)} paragraf, beralih estafet ke DeepL API...",
                    flush=True,
                )
                _kirim_batch_deepl(sisa_1)

    for orig_idx, it, _, _ in antrean:
        if hasil[orig_idx] is None:
            k = it["kunci"]
            if k in cache:
                hasil[orig_idx] = cache[k]
            else:
                val = terjemahkan_satu_terlindungi(it["teks_input"], it["tokens"], it.get("indeks_mono"))
                cache[k] = val
                hasil[orig_idx] = val

    for idx, it in enumerate(daftar_item):
        if hasil[idx] is None:
            hasil[idx] = cache.get(it["kunci"], pulihkan_kode_inline(it["teks_input"], it["tokens"], it.get("indeks_mono")))
    return hasil
