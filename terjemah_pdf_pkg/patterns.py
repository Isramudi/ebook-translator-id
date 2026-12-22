"""Pola regex, kamus disiplin ilmu, frasa terkunci, koreksi post-edit, dan detektor kode/rumus."""

import re
from terjemah_pdf_pkg import config

FONT_MONO_KEYWORDS = (
    "mono", "cour", "consol", "menlo", "monaco", "fira", "jetbrains",
    "inconsolata", "sourcecode", "ubuntumono", "dejavusansmono",
    "lucidaconsole", "hack", "iosevka", "cascadia", "pragmata",
    "droidsansmono", "liberationmono", "nimbusmono", "typewriter", "fixed", "cmtt",
)

FONT_MATH_KEYWORDS = (
    "cmmi", "cmsy", "cmex", "msam", "msbm", "eufrak", "eufm", "eurs", "wasy",
    "math", "symbol", "stix", "cambriamath", "asana", "mtpro", "txsy", "pxsy",
    "txmi", "pxmi", "lmm", "lmsy", "lmex", "marvosym", "bbold", "dsrom",
)

FONT_SANS_KEYWORDS = (
    "sans", "helv", "arial", "calibri", "verdana", "tahoma", "trebuchet",
    "futura", "gill", "myriad", "univers", "frutiger", "roboto", "lato",
    "opensans", "inter", "ubuntu", "dejavusans", "liberationsans", "nimbus",
)

SIMBOL_MATEMATIKA_KIMIA = set("∫∬∭∮∑∏√∛∂∇∞≈≠≤≥±∓×÷⋅·∝∈∉⊂⊃⊆⊇∪∩∀∃⇒⇔→←↔⇌°∠⊥∥∆ΩαβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ")

RE_BARIS_KODE = re.compile(
    r"^\s*("
    r"(def|class|function|fn|func|sub|proc|module|namespace|package|import|from|#include|#define|#ifdef|#endif|using|require|export)\b\s+\S+|"
    r"(if|elif|elsif|else|unless|while|for|foreach|switch|case|when|match|try|catch|except|finally|rescue)\b\s*[\(:]?\s*\S*|"
    r"(end|begin|do|\}|\{|\};|\)\s*\{)\s*$|"
    r"(return|yield|raise|throw|break|continue|const|let|var|val|mut|pub|public|private|protected|static|async|await|void|int|float|double|char|bool|unsigned|signed|long|short|size_t|uint\d+_t|int\d+_t|struct|enum|interface|typedef)\b\s+\S+|"
    r"(printf|sprintf|fprintf|println|console\.log|System\.out|fmt\.Print|puts|echo)\b\s*[\(\"']|"
    r"(SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|CREATE\s+TABLE|ALTER\s+TABLE|WHERE|GROUP\s+BY|ORDER\s+BY)\b|"
    r"(//|/\*|\*/|<!--|-->|--\s|#!\s*/)|"
    r"[$#]\s+[a-zA-Z0-9_./-]+|>>>\s+[a-zA-Z_]\w*\s*[=(\[]|"
    r"[A-Z][a-zA-Z0-9_<>.\[\]*&]*\s+[a-zA-Z_][\w.\[\]]*\s*=\s*[^=]|"
    r"[a-zA-Z_][\w.\[\]]*\s*(=|\+=|-=|\*=|/=|:=|==|!=|<=|>=|=>|->)\s*[^=]|"
    r"[a-zA-Z_][\w.:]*\([^)]*\)\s*[;{]?\s*$"
    r")"
)

RE_TOKEN_KODE = re.compile(
    r"([a-zA-Z_]\w*\.[a-zA-Z_]\w+"
    r"|[a-zA-Z_]\w*\([^)\n]{0,45}\)"
    r"|[a-zA-Z]+_[a-zA-Z0-9_]+"
    r"|[a-z]+[A-Z][a-zA-Z0-9]+"
    r"|%[0-9.\-+]*[sdfxob]\b"
    r"|\\[ntr0\"'\\]"
    r"|==|!=|<=|>=|=>|->|::|\+=|-=|\|\||&&)"
)

# Rumus kimia & notasi ilmiah inline (mis. H2O, H2SO4, CO2, CH3COOH, NaCl, pH, pKa, m/s^2, kJ/mol)
RE_RUMUS_KIMIA_INLINE = re.compile(
    r"\b(?:[A-Z][a-z]?(?:\d+|<sub>\d+</sub>)){2,}(?:<sup>[0-9+\-−]+</sup>)?\b"
    r"|\b(?:H|O|N|C|S|P|Cl|Br|Na|Ca|Fe|Cu|Zn|Mg|Ag|Au)(?:<sub>\d+</sub>|\d+)(?:[A-Z][a-z]?(?:<sub>\d+</sub>|\d*))*(?:<sup>[0-9+\-−]+</sup>)?\b"
    r"|\b(?:pH|pKa|pKb|kJ/mol|kcal/mol|mol/L|m/s(?:<sup>2</sup>|\^2)?|kg/m(?:<sup>3</sup>|\^3)?|MeV|GeV|GHz|MHz|kHz)\b"
)

RE_INLINE_KODE = re.compile(
    r"(\[\[(?:KODE|TAGKODE)_\d+\]\]"
    r"|`[^`\n]+`"
    r"|\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+\([^)\n]{0,45}\)"
    r"|\b[a-zA-Z_]\w*\([^)\n]{0,35}\)"
    r"|\b[a-zA-Z_]\w*\.[a-zA-Z_]\w+(?:\.[a-zA-Z_]\w+)*"
    r"|\b[a-zA-Z]+_[a-zA-Z0-9_]+\b"
    r"|\b[a-z]+[A-Z][a-zA-Z0-9]+\b"
    r"|%[0-9.\-+]*[sdfxob]\b"
    r")"
)

KATA_UMUM_INGGRIS = {
    "the", "and", "that", "this", "with", "from", "have", "has", "had", "what", "when", "where",
    "which", "there", "their", "about", "would", "could", "should", "these", "those",
    "into", "more", "than", "some", "other", "only", "also", "first", "many", "most",
    "because", "however", "between", "through", "another", "before", "after", "while",
    "instead", "here", "make", "made", "find", "found", "same", "different", "example",
    "is", "are", "was", "were", "be", "been", "being", "of", "in", "to", "for", "on", "as", "by", "at", "or",
    "an", "it", "its", "we", "you", "your", "they", "them", "our", "can", "will", "not", "all", "one", "two",
    "each", "using", "used", "always", "inside", "likely", "today", "wrong", "previous", "left", "right",
}

SINGKATAN_TITIK = {
    "e.g.", "i.e.", "etc.", "vs.", "cf.", "fig.", "figs.", "eq.", "eqs.",
    "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "jr.", "sr.", "no.", "nos.",
    "vol.", "vols.", "ch.", "chap.", "sec.", "pp.", "al.", "inc.", "ltd.", "co.",
    "ed.", "eds.", "trans.", "rev.", "approx.", "dept.", "est.", "min.", "max.",
}

# Kamus sinyal deteksi bidang buku otomatis + panduan terminologi baku KBBI/akademik
KAMUS_BIDANG_ILMU = {
    "Fisika & Teknik": {
        "sinyal": ("quantum", "electromagnetic", "velocity", "acceleration", "momentum", "thermodynamics", "entropy", "relativity", "photon", "electron", "wavelength", "magnetic field", "newton", "maxwell", "hamiltonian", "lagrangian", "voltage", "circuit", "torque", "mechanics"),
        "panduan": "Istilah baku Fisika/Teknik Indonesia: field=medan, work=usaha, power=daya, force=gaya, momentum=momentum, strain=regangan, stress=tegangan, wave=gelombang, particle=partikel, charge=muatan, current=arus, resistance=hambatan, potential=potensial. Pertahankan semua variabel fisika (F, m, a, v, t, E, c) dan satuan SI tetap asli.",
    },
    "Matematika & Statistika": {
        "sinyal": ("theorem", "lemma", "corollary", "proof", "integral", "derivative", "matrix", "eigenvalue", "vector space", "topology", "polynomial", "differential equation", "probability", "variance", "regression", "convergence", "manifold", "homomorphism", "isomorphism"),
        "panduan": "Istilah baku Matematika Indonesia: theorem=teorema, lemma=lema, corollary=akibat, proof=bukti, field=lapangan/medan, ring=gelanggang, group=grup, space=ruang, solution=penyelesaian/solusi, power=pangkat, root=akar, derivative=turunan, integral=integral, mapping=pemetaan, set=himpunan. Pertahankan seluruh simbol & variabel matematika tetap asli.",
    },
    "Kimia": {
        "sinyal": ("molecule", "enthalpy", "stoichiometry", "catalyst", "oxidation", "reduction", "equilibrium", "molarity", "valence", "covalent", "ionic", "polymer", "acid", "alkali", "isomer", "spectroscopy", "titration", "reagent", "aqueous solution", "orbital"),
        "panduan": "Istilah baku Kimia Indonesia: solution=larutan, compound=senyawa, element=unsur, bond=ikatan, reaction=reaksi, equilibrium=kesetimbangan, catalyst=katalis, enthalpy=entalpi, yield=rendemen, concentration=konsentrasi, precipitate=endapan. JANGAN PERNAH mengubah rumus kimia (H2O, H2SO4, CO2, NaCl, CH3COOH, pH, pKa).",
    },
    "Biologi & Kedokteran": {
        "sinyal": ("cell", "genome", "protein", "enzyme", "metabolism", "mitochondria", "neuron", "synapse", "pathology", "clinical", "diagnosis", "immune", "antibody", "species", "evolution", "chromosome", "mutation", "tissue", "bacteria", "virus"),
        "panduan": "Istilah baku Biologi/Kedokteran Indonesia: strain=galur, cell=sel, tissue=jaringan, pathway=jalur, expression=ekspresi, membrane=membran, receptor=reseptor. JANGAN menerjemahkan nama ilmiah Latin spesies (mis. Homo sapiens, Escherichia coli) maupun singkatan biomolekul (DNA, RNA, ATP, mRNA).",
    },
    "Pemrograman & Ilmu Komputer": {
        "sinyal": ("algorithm", "compiler", "function", "variable", "refactoring", "database", "api", "framework", "runtime", "thread", "concurrency", "debugging", "object-oriented", "repository", "git", "python", "javascript", "neural network", "machine learning", "pytorch", "distributed", "replication", "partitioning", "throughput", "caching", "storage engine"),
        "panduan": "Istilah baku Pemrograman & Sistem Terdistribusi Indonesia: Pertahankan keyword bahasa pemrograman, nama fungsi, variabel, perintah CLI, dan akronim (DRY, API, JSON, HTTP, SQL, REST, GPU, ACID, OLTP, OLAP) tetap asli. Wajib konsisten: cache/caching tetap 'cache'/'caching' (BUKAN singgahan/tembolok/penelusuran), disk tetap 'disk' (BUKAN diska/diskan/disik), throughput tetap 'throughput' (BUKAN melalui-put/kapasitas salur), web server='server web' (BUKAN pelonjak web/peladen), bug/bugs='bug' (BUKAN serangga), graph='graf' (BUKAN grafik), evolvability='kemudahan evolusi', fault='kesalahan (fault)' vs failure='kegagalan (failure)' (JANGAN tukar!), order (urutan)='urutan' (BUKAN pesanan, mis. Total Order Broadcast='Siaran Urutan Total'), layer by layer='lapisan demi lapisan' (BUKAN sel demi sel), foundation='fondasi/landasan' (BUKAN yayasan), school (aliran pemikiran)='aliran/mazhab' (BUKAN sekolah), field='bidang/kolom/field', thread='utas/thread', pointer tetap 'pointer'.",
    },
    "Manajemen TI & DevOps": {
        "sinyal": ("outage", "devops", "itil", "deployment", "change board", "change card", "midrange", "payroll", "sysadmin", "datacenter", "data center", "incident", "audit", "compliance", "backlog", "bottleneck", "constraint", "firewall", "tickets", "escalation", "sev 1"),
        "panduan": "Istilah baku Manajemen TI & DevOps Indonesia: outage=gangguan layanan/sistem tumbang (BUKAN pemadaman listrik), change card=kartu perubahan (BUKAN kartu uang kembalian), change board=papan perubahan, Sev 1=insiden Sev 1 (BUKAN 1 September), IT=TI/IT (BUKAN INI/ITU), Board=Dewan Direksi, plant=pabrik. Pertahankan nama tokoh, perusahaan, kota, dan alamat email tetap asli.",
    },
    "Ekonomi & Keuangan": {
        "sinyal": ("capital", "inflation", "monetary", "fiscal", "gdp", "equilibrium", "market", "elasticity", "tariff", "subsidy", "investment", "liquidity", "equity", "dividend", "macroeconomics", "microeconomics", "central bank", "asset", "liability"),
        "panduan": "Istilah baku Ekonomi/Keuangan Indonesia: capital=modal, equity=ekuitas, liability=liabilitas/kewajiban, fiscal=fiskal, monetary=moneter, demand=permintaan, supply=penawaran, return=imbal hasil, leverage=daya ungkit/leverage, bond=obligasi.",
    },
    "Filsafat, Hukum, & Sejarah": {
        "sinyal": ("sovereign", "sovereignty", "commonwealth", "natural law", "morality", "ethics", "epistemology", "metaphysics", "jurisprudence", "constitution", "treaty", "empire", "century", "revolution", "ideology", "civil war", "parliament", "liberty"),
        "panduan": "Istilah baku Filsafat/Hukum/Sejarah Indonesia: state of nature=keadaan alamiah [state of nature], sovereign=penguasa berdaulat, commonwealth=persemakmuran, natural law=hukum kodrat/alam, liberty=kebebasan, jurisprudence=yurisprudensi. Pertahankan nama tokoh, tempat sejarah, dan judul karya klasik asli.",
    },
}


def is_span_monospace(sp):
    flags = sp.get("flags", 0)
    nama_font_bersih = (sp.get("font") or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    if any(k in nama_font_bersih for k in FONT_MONO_KEYWORDS):
        return True
    if (flags & 8) and not any(s in nama_font_bersih for s in ("times", "georgia", "garamond", "palatino", "charis", "minion", "cambria")):
        return True
    return False


def is_span_math_font(sp):
    nama_font_bersih = (sp.get("font") or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    return any(k in nama_font_bersih for k in FONT_MATH_KEYWORDS)


def is_span_sans(sp):
    nama_font_bersih = (sp.get("font") or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    return any(k in nama_font_bersih for k in FONT_SANS_KEYWORDS)


def is_span_bold(sp):
    flags = sp.get("flags", 0)
    nama_font = (sp.get("font") or "").lower()
    return bool(flags & 16) or any(w in nama_font for w in ("bold", "medi", "black", "heavy", "demi"))


def is_span_italic(sp):
    flags = sp.get("flags", 0)
    nama_font = (sp.get("font") or "").lower()
    return bool(flags & 2) or any(w in nama_font for w in ("ital", "obli"))


def apakah_blok_rumus_sains(baris_teks, rasio_math_font=0.0):
    """Deteksi apakah sebuah blok adalah persamaan Matematika, Fisika, atau Reaksi Kimia berdiri sendiri."""
    if not baris_teks:
        return False
    if rasio_math_font >= 0.40:
        return True

    teks = " ".join(b.strip() for b in baris_teks).strip()
    if not teks:
        return False

    # Hitung simbol matematika/kimia, operator, angka, vs kata bahasa Inggris biasa
    # Abaikan penanda dekoratif/kutipan email berulang seperti `>>>`, `---`, `===`, `***`
    teks_op = re.sub(r"(?:>{2,}|<{2,}|-{2,}|={2,}|\*{2,})", " ", teks)
    jml_simbol_math = sum(1 for c in teks if c in SIMBOL_MATEMATIKA_KIMIA)
    jml_operator = sum(teks_op.count(c) for c in "=+-*/^<>")
    kata_panjang = re.findall(r"\b[a-zA-Z]{4,}\b", teks)
    kata_prose = sum(1 for w in kata_panjang if w.lower() in KATA_UMUM_INGGRIS)

    # Nomor persamaan di tepi kanan, mis. `(1.4)` atau `(2.14a)`
    ada_no_persamaan = bool(re.search(r"\(\s*\d+(?:\.\d+)*[a-z]?\s*\)\s*$", teks))
    if ada_no_persamaan and (jml_operator >= 1 or jml_simbol_math >= 1) and kata_prose <= 2:
        return True

    # Persamaan reaksi kimia berdiri sendiri, mis. `2H2 + O2 -> 2H2O`
    if ("->" in teks or "→" in teks or "⇌" in teks or "<=>" in teks) and len(RE_RUMUS_KIMIA_INLINE.findall(teks)) >= 2 and kata_prose <= 1:
        return True

    # Ekspresi matematika padat simbol/operator dengan sedikit sekali kata biasa
    if (jml_simbol_math >= 2 or (jml_simbol_math >= 1 and jml_operator >= 2)) and kata_prose <= 1 and len(kata_panjang) <= 4:
        return True
    if jml_operator >= 3 and kata_prose == 0 and len(kata_panjang) <= 3 and len(teks) < 180:
        return True

    return False


def apakah_blok_kode(baris_teks, rasio_mono=0.0, indent_bervariasi=False):
    if not baris_teks:
        return False

    teks_gabung = "\n".join(baris_teks).strip()
    if not teks_gabung:
        return False

    # Hitung rasio baris yang berstruktur sintaks kode (abaikan komentar `// ...` di ujung baris kode!)
    skor_baris = 0
    baris_non_kosong = [b for b in baris_teks if b.strip()]
    baris_tanpa_komentar = []
    for b in baris_non_kosong:
        s = b.strip()
        s_inti = re.sub(r"//.*$", "", s).strip()
        baris_tanpa_komentar.append(s_inti if s_inti else s)
        target_cek = s_inti if s_inti else s
        if RE_BARIS_KODE.search(s) or RE_BARIS_KODE.search(target_cek):
            skor_baris += 1
        elif len(RE_TOKEN_KODE.findall(target_cek)) >= 2:
            skor_baris += 1
        elif target_cek.endswith((";", "{", "}", "):", "=>", "->")) or target_cek in ("end", "else", "begin", "try", "do", "}", "};"):
            skor_baris += 1

    jml_baris = len(baris_non_kosong)
    rasio_baris_kode = skor_baris / max(1, jml_baris)
    teks_tanpa_komentar = "\n".join(baris_tanpa_komentar).strip()

    # === PELINDUNG ANTI-FALSE-POSITIVE PROSA (HARUS DICEK SEBELUM `rasio_baris_kode` UNTUK FONT PROSA!) ===
    # Mencegah paragraf penjelasan yang memuat SQL/kode inline (mis. "Example 2-4 shows...",
    # "WHERE product_sk IN...", "name(namerica...") salah dianggap blok kode dan dibiarkan berbahasa Inggris!
    kata_alpha = re.findall(r"\b[a-zA-Z]{2,}\b", teks_tanpa_komentar.lower())
    kata_prose = sum(1 for k in kata_alpha if k in KATA_UMUM_INGGRIS)
    kalimat_prosa_jelas = (
        rasio_mono < 0.72
        and (
            (kata_prose >= 4 and re.search(r"[.!?][\"')\]]*\s*$", teks_tanpa_komentar))
            or (kata_prose >= 7)
            or (rasio_mono < 0.45 and len(kata_alpha) >= 8 and (kata_prose / max(1, len(kata_alpha))) >= 0.18)
        )
    )
    # Jika font dominan bukan monospace (< 0.50) dan jelas merupakan kalimat prosa Inggris, JANGAN pernah skip sebagai kode!
    if rasio_mono < 0.50 and kalimat_prosa_jelas:
        return False

    # Jika mayoritas baris jelas sintaks kode C/Java/Python/JS (mis. diakhiri `;` / `{` / deklarasi tipe),
    # LANGSUNG lindungi 100% walaupun di dalam string/komentarnya ada kata bahasa Inggris!
    if jml_baris >= 2 and rasio_baris_kode >= 0.48:
        # Pastikan bukan kalimat prosa biasa yang kebetulan diawali kata `for`/`if`/`while`
        jml_akhir_kode = sum(1 for x in baris_tanpa_komentar if x.endswith((";", "{", "}", ")", "]")) or "=" in x)
        if rasio_mono >= 0.45 or (jml_akhir_kode >= 1 and kata_prose <= 3):
            return True
    if jml_baris == 1:
        s0 = baris_tanpa_komentar[0]
        if s0 in ("end", "else", "begin", "do", "{", "}", "};", "break", "continue"):
            return True
        if s0.endswith(";") and not re.search(r"&#?\w+;", s0) and any(op in s0 for op in ("=", "(", "[", "{", "++", "--")) and kata_prose <= 2:
            return True

    if kalimat_prosa_jelas:
        return False

    if rasio_mono >= 0.55:
        return True

    if jml_baris == 1:
        s0 = baris_tanpa_komentar[0]
        if rasio_baris_kode >= 1.0 and not s0.endswith(".") and kata_prose <= 1:
            return True
    if rasio_mono >= 0.30 and (rasio_baris_kode >= 0.30 or indent_bervariasi) and kata_prose <= 2:
        return True

    simbol_kode = sum(teks_tanpa_komentar.count(c) for c in "{}[];=<>%\\")
    if simbol_kode >= 4 and kata_prose == 0 and len(teks_tanpa_komentar) < 400:
        return True

    return False


def apakah_teks_kode_murni(teks):
    s = re.sub(r"</?(?:i|b|sup|sub)>", "", teks).strip()
    if not s:
        return False
    if RE_BARIS_KODE.search(s) and len(RE_TOKEN_KODE.findall(s)) >= 2:
        return True
    kata_kunci_kode = len(re.findall(r"\b(def|printf|sprintf|elsif|endif|end|return|if|else|while|for|class|function|const|let|var)\b", s))
    token_kode = len(RE_TOKEN_KODE.findall(s))
    if kata_kunci_kode >= 3 and token_kode >= 2:
        return True
    return False

AKRONIM_TEKNIS = {
    "DRY", "SOLID", "KISS", "YAGNI", "API", "REST", "SOAP", "HTTP", "HTTPS", "TCP", "UDP", "DNS", "SSH", "TLS", "SSL",
    "SQL", "NOSQL", "JSON", "XML", "YAML", "HTML", "CSS", "DOM", "SVG", "PDF", "EPUB", "UTF", "ASCII",
    "CPU", "GPU", "TPU", "RAM", "ROM", "SSD", "HDD", "OS", "CLI", "GUI", "IDE", "SDK", "JVM", "LLVM", "GCC", "AST", "JIT", "GC",
    "AI", "ML", "DL", "LLM", "NLP", "CNN", "RNN", "GAN", "GPU", "CUDA", "ONNX", "OOP", "MVC", "CRUD", "CI", "CD",
    "DNA", "RNA", "MRNA", "ATP", "ADP", "PH", "PKA", "SI", "AC", "DC", "LED", "RF", "EM", "QED", "GDP", "GNP", "ROI", "IPO",
}


def ubah_kapital_ke_title_aman(teks):
    """Ubah kalimat ALL-CAPS ke Title Case TANPA merusak akronim teknis (DRY, API, SQL, DNA) & tag/placeholder!"""
    def olah_kata(m):
        w = m.group(0)
        if w.startswith("[[") or w.startswith("<"):
            return w
        if w in AKRONIM_TEKNIS:
            return w
        return w.capitalize()

    return re.sub(r"\[\[(?:KODE|TAGKODE)_\d+\]\]|</?[a-zA-Z]+>|[A-Z]{2,}", olah_kata, teks)


# Istilah & nama teknis yang WAJIB dikunci sebagai placeholder netral [[KODE_i]] SEBELUM dikirim ke mesin translate
# sehingga TIDAK MUNGKIN diterjemahkan jadi "coba", "akhirnya", "downdown", "Ganda", "tali", atau "Jawa"!
RE_NAMA_DAN_ISTILAH_KUNCI = re.compile(
    r"(?:"
    r'"[+\-*/=<>!&|?:;.,^~%]+"'                                 # operator di dalam tanda kutip: "-", "+", "*", "=="
    r"|'[+\-*/=<>!&|?:;.,^~%]+'"
    r'|"(?:for|fun|this|else|then|if|while|try|finally|null|nil|true|false|truthy|falsey|[a-zA-Z]-machines?)"'
    r"|(?<!\w)-[0-9]+(?:\.[0-9]+)?\b"                           # angka negatif seperti -123, -19 agar tanda minus tidak hilang
    r"|\b[a-zA-Z_]\w*\s+-\s+[a-zA-Z_]\w*\b"                     # operasi pengurangan variabel seperti `first - second`
    r"|\b(?:Alonzo\s+Church|Bugs\s+Bunny|Backus-Naur|Gang\s+of\s+Four)\b"
    r"|\b(?:Java(?!'s)|JavaScript|TypeScript|CoffeeScript|Python|Ruby|Rust|Haskell|Scheme|Lisp|Clojure|Erlang|Smalltalk|Pascal|Fortran|Cobol|Prolog|Lua|Lox|jlox|clox|BASIC)\b"
    r"|\b(?:TokenType|AstPrinter|Environment|Breakfast|Double|Boolean|Integer|ArrayStoreException)\b"
    r"|\bString(?!\s+Encoding)\b"
    r"|\bObject(?!-[oO]rient)\b"
    r"|\b(?:downcasts|downcast|upcasts|upcast|null|nil|nullptr|NaN|printf|sprintf|grep|malloc|realloc)\b"
    r"|\b(?:free|clock|equals|whenFalse|consume|advance|match|check|isEven)\(\)"
    r"|&&|\|\|"
    r")"
)

# Keyword di dalam backtick (mis. `try`, `finally`, `for`, `this`, `else`, `then`, `switch`, `fun`, `return`)
# Dikunci isi katanya ke [[KODE_i]] TANPA menyisakan karakter backtick mentah!
RE_BACKTICK_KODE = re.compile(r"`([^`\n]{1,40})`")

# Frasa teknis yang dikunci ke placeholder [[KODE_i]] berisi terjemahan baku (TIDAK dikirim mentah ke Google Translate,
# sehingga Google TIDAK BISA mengubah "statis" -> "statistik", membalik urutan kata, atau menerjemahkan ulang isi kurung!)
FRASA_TERKUNCI_CS = [
    (r"\bStatic\s+and\s+Dynamic\s+Typing\b", "Penipean Statis dan Dinamis"),
    (r"\bConsidering\s+Goto\s+Harmful\b", "Menganggap Goto Berbahaya"),
    (r"\bNovelty\s+Budget\b", "Anggaran Kebaruan"),
    (r"\bWiring\s+up\s+the\s+Parser\b", "Menghubungkan Parser"),
    (r"\b1\.2\.3\s+Asides\b", "1.2.3 Catatan Samping (Asides)"),
    (r"\bA\s+Tree-Walk\s+Interpreter\b", "Interpreter Tree-Walk"),
    (r"\btree-walk\s+interpreter\b", "interpreter tree-walk"),
    (r"\bdynamic\s+typing,\s*lexical\s+scope\b", "penipean dinamis, cakupan leksikal"),
    (r"\bstatically\s+typed\s+languages\b", "bahasa bertipe statis"),
    (r"\bstatically\s+typed\s+language\b", "bahasa bertipe statis"),
    (r"\bdynamically\s+typed\s+languages\b", "bahasa bertipe dinamis"),
    (r"\bdynamically\s+typed\s+language\b", "bahasa bertipe dinamis"),
    (r"\bdynamically\s+typed,\s*garbage-collected\s+language\b", "bahasa bertipe dinamis dengan garbage collection"),
    (r"\bstatically\s+typed\b", "bertipe statis"),
    (r"\bdynamically\s+typed\b", "bertipe dinamis"),
    (r"\btyped\s+languages\b", "bahasa bertipe"),
    (r"\btyped\s+language\b", "bahasa bertipe"),
    (r"\btyped\s+fields\b", "field bertipe"),
    (r"\bstatic\s+typing\b", "penipean statis"),
    (r"\bdynamic\s+typing\b", "penipean dinamis"),
    (r"\bheap-allocated\s+strings\b", "string yang dialokasikan di heap"),
    (r"\bheap-allocated\s+data\b", "data yang dialokasikan di heap"),
    (r"\bheap-allocated\s+objects\b", "objek yang dialokasikan di heap"),
    (r"\bheap-allocated\b", "dialokasikan di heap"),
    (r"\benclosing\s+functions\b", "fungsi yang melingkupi"),
    (r"\benclosing\s+function\b", "fungsi yang melingkupi"),
    (r"\benclosing\s+environments\b", "lingkungan yang melingkupi"),
    (r"\benclosing\s+environment\b", "lingkungan yang melingkupi"),
    (r"\benclosing\s+scopes\b", "cakupan yang melingkupi"),
    (r"\benclosing\s+scope\b", "cakupan yang melingkupi"),
    (r"\btype\s+errors\b", "kesalahan tipe"),
    (r"\btype\s+error\b", "kesalahan tipe"),
    (r"\btype\s+checking\s+pass\b", "tahap pemeriksaan tipe"),
    (r"\btype\s+checking\b", "pemeriksaan tipe"),
    (r"\btype\s+check\b", "memeriksa tipe"),
    (r"\bfield\s+assignments\b", "penugasan field"),
    (r"\bfield\s+assignment\b", "penugasan field"),
    (r"\bassignments\b", "assignment"),
    (r"\bassignment\b", "penugasan"),
    (r"\brecursive\s+descent\b", "recursive descent"),
    (r"\bgarbage-collected\b", "ber-garbage-collector"),
    (r"\bgarbage\s+collector\b", "garbage collector"),
    (r"\bgarbage\s+collection\b", "garbage collection"),
    (r"\bref\s+counting\b", "reference counting"),
    (r"\bretain\s+calls\b", "pemanggilan retain"),
    (r"\bwrite\s+barriers\b", "write barrier"),
    (r"\bare\s+not\s+regular\b", "bukan bahasa reguler"),
    (r"\bregular\s+languages\b", "bahasa reguler"),
    (r"\bregular\s+language\b", "bahasa reguler"),
    (r"\bregular\s+grammar\b", "tata bahasa reguler"),
    (r"\bcover\s+grammar\b", "cover grammar"),
    (r"\bdangling\s+`?\belse\b`?\s+problem\b", "masalah dangling else"),
    (r"\bdangling\s+`?\belse\b`?", "dangling else"),
    (r"\blogical\s+not\b", "operator logika NOT"),
    (r"\bfactory\s+function\s+for\s+instances\b", "fungsi factory untuk instance"),
    (r"\binstance\s+methods\b", "metode instance"),
    (r"\binstance\s+method\b", "metode instance"),
    (r"`?\btry\b`?\s+block\b", "blok try"),
    (r"`?\bfinally\b`?\s+clause\b", "klausa finally"),
    (r"`?\belse\b`?\s+clause\b", "klausa else"),
    (r"`?\bif\b`?\s+statement\b", "pernyataan if"),
    (r"`?\bfor\b`?\s+loop\b", "perulangan for"),
    (r"`?\bdefault\b`?\s+case\b", "cabang default"),
    (r"\bfallthrough\s+case\b", "cabang fallthrough"),
    (r"\badd\s+cases\s+for\b", "menambahkan cabang case untuk"),
    (r"\bswitch\s+cases\b", "cabang switch"),
    (r"\bswitch\s+case\b", "cabang switch"),
    (r"\bswitch\s+on\s+the\b", "melakukan switch pada"),
    (r"\bbare\s+strings\b", "string polos"),
    (r"\bbare\s+text\b", "teks mentah"),
    (r"\bpull\s+requests\b", "pull request"),
    (r"\bpull\s+request\b", "pull request"),
    (r"\bmaximal\s+munch\b", "maximal munch"),
    (r"\blittle\s+languages\b", "bahasa-bahasa kecil"),
    (r"\bjargon\s+economy\b", "ekonomi jargon"),
    (r"\bpointers\b", "pointer"),
    (r"\bpointer\b", "pointer"),
    (r"\bthe\s+cast\b", "operasi cast tersebut"),
    (r"\ba\s+cast\b", "operasi cast"),
    (r"\bmutable\s+state\b", "state yang mutable"),
    (r"\bglobal\s+state\b", "state global"),
    (r"\bimperatively\b", "secara imperatif"),
    (r"\bimperative\s+languages?\b", "bahasa imperatif"),
    (r"\bsquirrel\s+it\s+away\b", "menyimpannya"),
    (r"\bevery\s+drop\s+of\s+performance\b", "setiap tetes performa"),
    (r"\bstrike\s+out\s+on\s+your\s+own\b", "berangkat menjelajah sendiri"),
    (r"\bhang\s+methods\s+off\s+of\s+those\b", "melekatkan metode pada objek tersebut"),
    (r"\bsupport\s+for\s+nesting\b", "dukungan untuk komentar bersarang (nesting)"),
    (r"\bfresh\s+out\s+of\s+the\s+fryer\b", "baru diangkat dari penggorengan"),
    (r"\bbut\s+not\s+the\s+same\s+syntax\s+trees\b", "tetapi bukan pohon sintaksis yang sama"),
    (r"\bunwind\s+all\s+the\s+way\b", "membongkar call stack (unwind) hingga"),
    (r"\bWe\s+could\s+simply\s+not\s+detect\b", "Kita bisa saja memilih untuk tidak mendeteksi"),
    (r"\bThere\s+are\s+few\s+modern\b", "Sangat sedikit bahasa modern"),
    (r"\bthat's\s+on\s+me\b", "itu tanggung jawab saya"),
    (r"\bChurch's\s+is\b", "Karya Church adalah"),
    (r"\bLox\s+type\b", "Tipe Lox"),
    (r"\bJava\s+representation\b", "Representasi Java"),
    (r"^Division:$", "Pembagian:"),
    # Istilah Manajemen TI, DevOps, & Idiom Bisnis/Novel TI:
    (r"\bSev\s*1\s+outage\b", "gangguan layanan Sev 1"),
    (r"\bSev\s*1\s+incident\b", "insiden Sev 1"),
    (r"\bnetwork\s+outage\b", "gangguan jaringan"),
    (r"\bworking\s+a\s+network\s+outage\b", "menangani gangguan jaringan"),
    (r"\boutages\b", "gangguan layanan"),
    (r"\boutage\b", "gangguan layanan"),
    (r"\bchange\s+cards\b", "kartu perubahan"),
    (r"\bchange\s+card\b", "kartu perubahan"),
    (r"\bchange\s+boards\b", "papan perubahan"),
    (r"\bchange\s+board\b", "papan perubahan"),
    (r"\bchange\s+requesters\b", "pemohon perubahan"),
    (r"\bchange\s+requester\b", "pemohon perubahan"),
    (r"\bplant\s+floor\b", "lantai pabrik"),
    (r"\btechnology\s+leads\b", "pimpinan teknis"),
    (r"\bfriendly-fire\s+incidents\b", "insiden kesalahan internal"),
    (r"\btook\s+down\s+payroll\b", "menumbangkan sistem penggajian"),
    (r"\bemergency\s+pages\b", "panggilan darurat (pager)"),
    (r"\bnetworking\s+people\b", "tim jaringan"),
    (r"\bFOR\s+IMMEDIATE\s+RELEASE\b", "UNTUK SEGERA DISIARKAN"),
    (r">>>\s*Begin\s+forwarded\s+message:", ">>> Awal pesan yang diteruskan:"),
    (r"\bgo\s+live\b", "meluncur ke produksi"),
    (r"\bFor\s+crying\s+out\s+loud\b", "Ya ampun"),
    (r"\btokens?\s+are\s+not\s+regular\b", "token bukan bahasa reguler"),
    (r"\btwiddling\s+our\s+thumbs\b", "berpangku tangan"),
    (r"\bsaved\s+our\s+bacon\b", "menyelamatkan kita"),
    (r"\bflip\s+your\s+lid\b", "meledak marah"),
    (r"\bhave\s+kittens\b", "panik berat"),
    (r"\bgo\s+pound\s+sand\b", "pergi jauh-jauh"),
    (r"\buntil\s+the\s+cows\s+come\s+home\b", "sampai kapan pun"),
    (r"\bCatch\s+you\s+around\b", "Sampai jumpa lagi"),
    (r"\bflying\s+this\s+blind\b", "bekerja membuta tanpa informasi seperti ini"),
    (r"\bSteve\s+Masters\b", "Steve Masters"),
    (r"\bThe\s+Three\s+Ways\b", "Tiga Prinsip (The Three Ways)"),
    (r"\bFirst\s+Way\b", "Prinsip Pertama"),
    (r"\bSecond\s+Way\b", "Prinsip Kedua"),
    (r"\bThird\s+Way\b", "Prinsip Ketiga"),
    (r"\bMarines\b", "Marinir"),
    (r"\bbottlenecks\b", "bottleneck"),
    (r"\bbottleneck\b", "bottleneck"),
    (r"\bfirewalls\b", "firewall"),
    (r"\bfirewall\b", "firewall"),
    (r"\bintra-system\b", "intra-sistem"),
    (r"\binter-system\b", "antar-sistem"),
    (r"\btest\s+doubles\b", "test double"),
    (r"\btest\s+double\b", "test double"),
    (r"\bType\s+I\b", "Tipe I"),
    (r"\bType\s+II\b", "Tipe II"),
    (r"\bHere\s+goes\s+nothing\b", "Baiklah, kita coba saja"),
    (r"\bWE\s+MUST\s+GO!", "KITA HARUS LUNCURKAN!"),
    # Istilah Sistem Terdistribusi, Basis Data, & CS Umum (mencegah kesalahan literal & inkonsistensi):
    (r"\bTotal\s+Order\s+Broadcast\b", "Siaran Urutan Total"),
    (r"\blayer\s+by\s+layer\b", "lapisan demi lapisan"),
    (r"\bweb\s+servers\b", "server web"),
    (r"\bweb\s+server\b", "server web"),
    (r"\bdata\s+throughput\b", "throughput data"),
    (r"\bfor\s+caching\s+use\s+only\b", "hanya untuk penggunaan caching"),
    (r"\bThe\s+log-structured\s+school\b", "Aliran berstruktur log"),
    (r"\blog-structured\s+school\b", "aliran berstruktur log"),
    (r"\bThe\s+Foundation:\s*Datalog\b", "Fondasi: Datalog"),
]

RE_EMAIL_URL_HEADER = re.compile(
    r"(?:"
    r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b"
    r"|https?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+"
    r"|^(?:From|To|Cc|Bcc|Date|Sent|Subject):"
    r")"
)

# Akronim TI/DevOps case-sensitive yang WAJIB dikunci agar 'IT' tidak jadi 'INI/ITU' dan 'Sev 1' tidak jadi '1 September'!
RE_AKRONIM_TI_CASE = re.compile(
    r"\b(?:IT|Sev\s*[1-5]|CAB|NOC|SAN|POS|SOX-404|SOX|PCI|WIP|ITIL|MRP-\d+|PUCCAR|ERP|CRM|SLA|MTTR|DevOps)\b"
)


def sub_preserve_case(pola, pengganti, teks):
    """Ganti regex dengan tetap menjaga huruf kapital di awal kata/kalimat (mencegah '26. pengumpulan sampah')!"""
    def _ganti(m):
        cocok = m.group(0)
        # Jika pengganti memang diawali nama khusus huruf besar (mis. 'Interpreter', 'Di Java', 'III.'), pakai apa adanya
        if pengganti and pengganti[0].isupper():
            return pengganti
        # Jika teks yang cocok diawali huruf kapital (awal kalimat / setelah nomor bab), kapitalkan huruf pertama pengganti!
        if cocok and cocok[0].isupper() and pengganti:
            return pengganti[0].upper() + pengganti[1:]
        return pengganti

    return re.sub(pola, _ganti, teks, flags=re.IGNORECASE)


# Kamus Post-Editing AMAN dengan Word-Boundary ketat & Preserve-Case (termasuk pembersih regresi cache V3/V4!)
KOREKSI_POST_EDIT_CS = [
    # Pembersih regresi V4 (jika masih tersisa di cache lama):
    (r"\bbertipe\s+statistik\b", "bertipe statis"),
    (r"\bpenipean\s+statistik\b", "penipean statis"),
    (r"\bdowndown\b", "downcast"),
    (r"\bteks\s+mentah\s*\(teks\s+kosong\)", "teks mentah"),
    (r"\bkesalahan\s+tipe\s*\(kesalahan\s+(?:tipe|ketik)\)", "kesalahan tipe"),
    (r"\bstring\s+polos\s*\(string\s+telanjang\)", "string polos"),
    (r"\bblok\s+`?\bcoba\b`?", "blok try"),
    (r"\bklausa\s+`?\bakhirnya\b`?", "klausa finally"),
    (r"\bbidang\s+pen[gg]*ugasan\b", "penugasan field"),
    (r"\bsaklar-saklar\s+cabangnya\b", "cabang switch-nya"),
    (r"\b(?:seorang\s+)?penerjemah\s+(?:ber)?jalan(?:-jalan)?\s+di\s+pohon\b", "Interpreter Tree-Walk"),
    (r"\bCatatan\s+Desain:\s*Statis\s+dan\s+[Dd]inamis\b", "Catatan Desain: Penipean Statis dan Dinamis"),
    (r"\byang\s+dialokasikan\s+di\s+heap\s+string\b", "string yang dialokasikan di heap"),
    (r"\bdialokasikan\s+di\s+heap\s+data\b", "data yang dialokasikan di heap"),
    (r"\bRekanan\s+Kiri\s+Kiri\s+Kiri\s+Kiri\s+Benar\b", "Asosiativitas Kiri Kiri Kiri Kiri Kanan"),
    # Perbaikan istilah CS standar:
    (r"\bpengetikan\s+statis\b", "penipean statis"),
    (r"\bpengetikan\s+dinamis\b", "penipean dinamis"),
    (r"\bdiketik\s+secara\s+statis\b", "bertipe statis"),
    (r"\bdiketik\s+secara\s+dinamis\b", "bertipe dinamis"),
    (r"\bdiketik\s+dengan\s+baik\b", "bertipe dengan rapi"),
    (r"\bmengetik\s+centang\b", "memeriksa tipe"),
    (r"\bobat\s+generik\b", "generics"),
    (r"\bpenghitungan\s+wasit\b", "reference counting"),
    (r"\bpenelusuran\s+wasit\b", "penelusuran referensi"),
    (r"\bberisi\s+sampah\b", "memiliki garbage collection"),
    (r"\bmenulis\s+pemulung\b", "menulis garbage collector"),
    (r"\bpenerjemah\s+bangunan\b", "membangun interpreter"),
    (r"\bPernyataan\s+dan\s+Negara\b", "Pernyataan dan State"),
    (r"\bPernyataan\s+dan\s+Pernyataan\b", "Pernyataan dan State"),
    (r"\bNegara\s+dan\s+pernyataan\b", "State dan pernyataan"),
    (r"\bnegara\s+yang\s+mutable\b", "state yang mutable"),
    (r"\bnegara\s+global\b", "state global"),
    (r"\bketurunan\s+rekursif\b", "recursive descent"),
    (r"\bpenurunan\s+rekursif\b", "recursive descent"),
    (r"\btugas\s+lapangan\b", "penugasan field"),
    (r"\bkotak\s+saklar(?:nya)?\b", "cabang switch"),
    (r"\betiket\s+cangkang\b", "etika shell"),
    (r"\bcakupan\s+terlampir(?:nya)?\b", "cakupan yang melingkupi"),
    (r"\blingkungan\s+terlampir(?:nya)?\b", "lingkungan yang melingkupi"),
    (r"\bvariabel\s+terlampir(?:nya)?\b", "variabel yang melingkupi"),
    (r"\bDi\s+Jawa\b", "Di Java"),
    (r"\bke\s+Jawa\b", "ke Java"),
    (r"\bGereja\s+Alonzo\b", "Alonzo Church"),
    (r"\b(?:Gereja|Church's)\s+adalah\s+kalkulus\s+lambda\b", "Milik Church adalah kalkulus lambda"),
    (r"\bGeng\s+Empat\b", "Gang of Four"),
    (r"\bformulir\s+Backus-Naur\b", "bentuk Backus-Naur"),
    (r"\bBackus-Naur\s+formulir\b", "bentuk Backus-Naur"),
    (r"\bString\s+Pengkodean\b", "Pengkodean String"),
    (r"\bLox\s+Tata\s+Bahasa\b", "Tata Bahasa Lox"),
    (r"\bberorientasi\s+Object-?\b", "berorientasi objek"),
    (r"\bObject-orientasi\b", "orientasi objek"),
    (r"\bkata-kata\s+yang\s+dilindungi\s+undang-undang\b", "kata cadangan (reserved words)"),
    (r"\bperbaikan\s+akhir\?", "operator postfix `?`"),
    (r"\bpengunjung\s+untuk\s+berekspresi\b", "Visitor untuk ekspresi"),
    (r"\bjaminan\s+kesehatan\s+bahasa\b", "jaminan soundness bahasa"),
    (r"\bterdengar\s+statis\b", "sound secara statis"),
    (r"\bAKU\s+AKU\s+AKU\.", "III."),
    (r"\b19\.\s*Senar\b", "19. String"),
    (r"\b25\.\s*Penutupan\b", "25. Closure"),
    (r"\b17\.\s*Menyusun\s+Ekspresi\b", "17. Mengompilasi Ekspresi"),
    (r"\bprogram\s+kerja\b", "program yang berjalan"),
    (r"\bmemasukkan\s+asumsi\s+keras\b", "menanamkan asumsi secara hardcode"),
    (r"\bdeklarasi\s+penerusan\b", "forward declaration"),
    (r"\bbaris\s+yang\s+menyinggung\b", "baris yang bermasalah"),
    (r"\bkoma\s+desimal\s*\(\.\)", "titik desimal (.)"),
    (r"\bversi\s+kotak\b", "versi boxed"),
    (r"\bkelas\s+primitif\s+dalam\s+kotak\b", "kelas primitif boxed"),
    (r"\btata\s+bahasa\s+sampul\b", "cover grammar"),
    (r"\bperangkat\s+basah\b", "otak manusia (wetware)"),
    (r"\bhubungan\s+pendek\b", "short-circuit"),
    (r"\bmemanggil\s+konsumsi\(\)", "memanggil consume()"),
    (r"\bSaat\s+Anda\s+memukul\s+an\s*=", "Saat Anda menemui token ="),
    (r"\bMengingat\s+Goto\s+Berbahaya\b", "Menganggap Goto Berbahaya"),
    (r"\bAnggaran\s+Baru\b", "Anggaran Kebaruan"),
    (r"\bMenyambungkan\s+Pengkabelan\s+Parser\b", "Menghubungkan Parser"),
    (r"\bcakupan\s+penipean\s+dinamis,\s*leksikal\b", "penipean dinamis, cakupan leksikal"),
    (r"\bkegagalan\s+bisa\s+(?:saja\s+)?gagal\b", "downcast bisa gagal"),
    (r"\bLox\s+ketik\s+Java\s+representasi\b", "Tipe Lox | Representasi Java"),
    (r"\btetapi\s+pohon\s+sintaksis\s+yang\s+sama:", "tetapi bukan pohon sintaksis yang sama:"),
    (r"\bitu\s+terserah\s+saya\b", "itu tanggung jawab saya"),
    (r"\bmengajukan\s+masalah\s+dan\s+menarik\s+permintaan\b", "melaporkan issue dan mengajukan pull request"),
    (r"\bmenarik\s+permintaan\b", "mengajukan pull request"),
    (r"\b1\.1\.1\s+Sedikit\s+bahasa\b", "1.1.1 Bahasa-bahasa kecil"),
    (r"\binflasi\s+dalam\s+jargon\s+ekonomi\b", "inflasi dalam ekonomi jargon"),
    (r"\b1\.2\.3\s+Selain\s+itu\b", "1.2.3 Catatan Samping (Asides)"),
    (r"\bIronisnya,\s+bug\s+menggunakannya\b", "Bugs Bunny menggunakannya secara ironis"),
    (r"\bmenghentikan\s+metode\s+tersebut\b", "melekatkan metode pada objek tersebut"),
    (r"\bfungsi\s+pabrik\s+misalnya\b", "fungsi factory untuk instance"),
    (r"\bmelepas\s+lelah\s+hingga\s+ke\s+atas\b", "membongkar call stack (unwind) hingga ke atas"),
    (r"^Divisi:$", "Pembagian:"),
    # Pembersih kesalahan audit 3 buku (Phoenix Project, Unit Testing, Crafting Interpreters):
    (r"\bBismillah[.,\s]*semoga\s+berhasil\b", "Baiklah, semoga berhasil"),
    (r"\bCinta\s+Anda\b", "Aku mencintaimu"),
    (r"\bsusut\s+botol\b", "bottleneck"),
    (r"\btembok\s+api\b", "firewall"),
    (r"\bpeladen\b", "server"),
    (r"\bpelantar\b", "server"),
    (r"\bSteve,\s*Pimpinan\b", "Steve Masters"),
    (r"\bmeningkat\s+menjadi\s+Brent\b", "dieskalasikan ke Brent"),
    (r"\bmenunda\s+Phoenix\s+maju\b", "menunda peluncuran Phoenix"),
    (r"\bKITA\s+HARUS\s+PERGI!", "KITA HARUS LUNCURKAN!"),
    (r"\bpapan\s+permainan\b", "papan perubahan"),
    (r"\btingkat\s+tipuan\b", "tingkat indireksi"),
    (r"\blapisan\s+tipuan\b", "lapisan indireksi"),
    (r"\bpemeran\s+Java\b", "cast Java"),
    (r"\bPemeran\s+itu\s+bisa\s+gagal\b", "Cast tersebut bisa gagal"),
    (r"\bkelebihan\s+beban\b", "overloading"),
    (r"\bpenggandaan\s+primitif\b", "tipe double primitif"),
    (r"\bJava\s+ganda\b", "tipe double Java"),
    (r"\bdicentang\s+saat\s+runtime\b", "diperiksa saat runtime"),
    (r"\bsedikit\s+tanda\s+centang\b", "sedikit pengecekan"),
    # Pembersih kesalahan audit DDIA & buku Sistem Terdistribusi / CS:
    (r"\bSiaran\s+Pesanan\s+Total\b", "Siaran Urutan Total"),
    (r"\bpelonjak\s+web\b", "server web"),
    (r"\bmelalui[\-\u2010\u2011]put\b", "throughput"),
    (r"\bkapasitas\s+salur\b", "throughput"),
    (r"\bYayasan:\s*Datalog\b", "Fondasi: Datalog"),
    (r"\bSekolah\s+berstruktur\s+log\b", "Aliran berstruktur log"),
    (r"\bpenggunaan\s+penelusuran\s*\(\s*caching\s*\)", "penggunaan caching"),
    (r"\bSerangga\s+Apa\s+Saja\s+yang\s+Hidup\s+di\s+Cloud\b", "Bug Apa Saja yang Hidup di Cloud"),
    (r"\b(?:diska|diskan|disik)\b", "disk"),
    (r"\b(?:evolubilitas|evolusibilitas)\b", "kemudahan evolusi"),
    (r"\b(?:singgahan|tembolok)\b", "cache"),
]

RE_HALUSINASI_RALAT = re.compile(
    r"(?:[—–\-]{1,2}\s*ralat\b|\(\s*ralat\s*:|\bmaaf,\s*maksud\s+saya\b|\bcatatan\s+penerjemah\s*:)",
    re.IGNORECASE,
)

# Detektor kebocoran aksara non-Latin (Sirilik, Arab, Devanagari, Thailand, Hangul, Jepang, CJK, Ibrani, Turki İ, replacement char)
RE_AKSARA_NON_LATIN = re.compile(
    r"[\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F"
    r"\u1100-\u11FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0130\uFFFD]"
)

# Detektor kata korup / gibberish acak berkapital campur-aduk (mis. "menciptakArAAT", "LAyeYanga")
RE_GIBBERISH_KAPITAL = re.compile(
    r"\b(?:[a-z]{3,}[A-Z]{2,}[a-zA-Z]*|[A-Z]{2,}[a-z]{2,}[A-Z]{2,}[a-zA-Z]*)\b"
)


RE_CACHE_REGRESI_BUSUK = re.compile(
    r"(?:"
    r"\bbertipe\s+statistik\b"
    r"|\bpenipean\s+statistik\b"
    r"|\bdowndown\b"
    r"|\bblok\s+`coba`"
    r"|\bklausa\s+`akhirnya`"
    r"|\(teks\s+kosong\)"
    r"|\(kesalahan\s+(?:ketik|tipe)\)"
    r"|\(string\s+telanjang\)"
    r"|\byang\s+dialokasikan\s+di\s+heap\s+string\b"
    r"|\bdialokasikan\s+di\s+heap\s+data\b"
    r"|\bcakupan\s+penipean\s+dinamis\b"
    r"|\bLox\s+ketik\b"
    r"|\btali\s+Tali\b"
    r"|\bRekanan\s+Kiri\b"
    r"|\bpenerjemah\s+(?:ber)?jalan(?:-jalan)?\s+di\s+pohon\b"
    r"|`(?:coba|akhirnya|untuk|ini|menyenangkan)`"
    # Regresi audit DDIA (duplikasi bilingual, istilah fatal, aksara bocor):
    r"|\bPemrosesan\s+\w+\s+Processing\b"
    r"|\bBasis\s+Data\s+Databases\b"
    r"|\bSistem\s+Operasi\s+Systems\b"
    r"|\bPenyimpanan\s+[\w\s-]{2,35}\s+Storage\b"
    r"|\bData\s+(?:Gudang|Warehouse)\s+Data\b"
    r"|\bAliran\s+Data\s+Dataflow\b"
    r"|\bSiaran\s+Pesanan\s+Total\b"
    r"|\bpelonjak\s+web\b"
    r"|\bmelalui[\-\u2010\u2011]put\b"
    r"|\bSerangga\s+Apa\s+Saja\s+yang\s+Hidup\s+di\s+Cloud\b"
    r"|\bYayasan:\s*Datalog\b"
    r"|\bSekolah\s+berstruktur\s+log\b"
    r"|\bpenggunaan\s+penelusuran\s*\(\s*caching\s*\)"
    r")",
    re.IGNORECASE,
)


KAMUS_SEL_TABEL_CS = {
    "right": "Kanan",
    "left": "Kiri",
    "associates": "Asosiativitas",
    "operators": "Operator",
    "operator": "Operator",
    "precedence": "Presedensi",
    "name": "Nama",
    "lox type": "Tipe Lox",
    "java representation": "Representasi Java",
    "any lox value": "Nilai Lox apa pun",
    "grammar notation": "Notasi tata bahasa",
    "code representation": "Representasi kode",
    "terminal": "Terminal",
    "nonterminal": "Nonterminal",
    "number": "number",
    "string": "string",
}


RE_PENANDA_POIN_SAJA = re.compile(
    r"^(?:[•·▪▸▹►●○◦■□◆◇★☆–—\-*]|\d{1,3}[\.\)]|[a-zA-Z][\.\)]|\[\d{1,3}\])$"
)
RE_AWAL_POIN = re.compile(
    r"^(?:[•·▪▸▹►●○◦■□◆◇–—\-]\s+|\d{1,3}[\.\)]\s+|[a-zA-Z]\)\s+|\[\d{1,3}\]\s+)"
)


TAG_KODE_EPUB = {"script", "style", "code", "pre", "kbd", "samp", "var", "tt", "svg", "math"}
TAG_BLOK_EPUB = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "figcaption", "dt", "dd", "th", "td", "caption", "div"}
KATA_CLASS_KODE = (
    "code", "highlight", "listing", "source", "programlisting", "literal",
    "mono", "pre", "console", "terminal", "shell", "syntax", "pygments", "hljs", "prism",
    "equation", "formula", "math",
)


FORMAT_LIBREOFFICE = {".docx", ".doc", ".odt", ".rtf", ".pptx", ".odp", ".html", ".htm"}


