import re, unicodedata

BIRLER = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
AYLAR = ["", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
KISALTMA = {"Dr.": "Doktor", "Prof.": "Profesör", "Doç.": "Doçent", "Av.": "Avukat", "vb.": "ve benzeri",
            "vs.": "vesaire", "Sn.": "Sayın", "Cad.": "Caddesi", "Sok.": "Sokağı", "Mah.": "Mahallesi"}
YABANCI = {"WhatsApp": "Vatsap", "YouTube": "Yutub", "Google": "Gugıl", "Facebook": "Feysbuk", "iPhone": "Ayfon"}
HARF = dict(zip("ABCÇDEFGHIİJKLMNOÖPRSŞTUÜVYZ",
    "a be ce çe de e fe ge he ı i je ke le me ne o ö pe re se şe te u ü ve ye ze".split()))
HARFLI = set("ABD AB BAE AKP AVM ATM AKM AŞ AYM AİHM AA DHA İBB İETT İDO EKG EEG DNA RNA HIV USB IMF ÖTV ÖSYM ÖSS AYT OECD GSYİH UTC GSMH EPDK".split())   # ünlü içerdiği hâlde harf harf okunanlar (NATO, UNESCO gibileri sözcük olarak okunur)

def kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()

def sayi(n):
    n = int(n)
    if n == 0: return "sıfır"
    parca = []
    for deger, ad in ((10**9, "milyar"), (10**6, "milyon"), (1000, "bin")):
        k, n = divmod(n, deger)
        if k: parca.append(ad if (k == 1 and ad == "bin") else f"{sayi(k)} {ad}")
    y, n = divmod(n, 100)
    if y: parca.append("yüz" if y == 1 else f"{BIRLER[y]} yüz")
    parca += [ONLAR[n // 10], BIRLER[n % 10]]
    return " ".join(p for p in parca if p)

def unlu(s):
    return ([h for h in kucuk(s) if h in "aıoueiöü"] or ["e"])[-1]

def sira(n):
    s = sayi(n)
    if s.endswith("dört"): return s[:-1] + "düncü"
    u = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[unlu(s)]
    return s + (f"nc{u}" if s[-1] in "aıoueiöü" else f"{u}nc{u}")

def ekle(okunus, ek):
    # "15.00'de" -> "on beşte": -de/-den eki, yazılışa değil okunuşa uyar
    if not ek: return okunus
    m = re.fullmatch(r"[dt][ea](n?)(ki)?", ek)
    if m:
        ek = ("t" if okunus[-1] in "fstkçşhp" else "d") + ("a" if unlu(okunus) in "aıou" else "e") + m[1] + (m[2] or "")
    u = unlu(okunus)
    if u and not m:      # 5 TL'ye -> beş liraya, 3,50 TL'nin -> üç lira elli kuruşun
        son = okunus[-1] in "aıoueiöü"; g = "a" if u in "aıou" else "e"; d = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[u]
        if re.fullmatch("y?[ae]", ek): ek = ("y" if son else "") + g
        elif re.fullmatch("y?[ıiuü]", ek): ek = ("y" if son else "") + d
        elif re.fullmatch("n?[ıiuü]n", ek): ek = ("n" if son else "") + d + "n"
        elif re.fullmatch("y?l[ae]", ek): ek = ("y" if son else "") + "l" + g
        elif re.fullmatch("l[ıiuü]k?", ek): ek = "l" + d + ek[2:]
    if okunus.endswith("dört") and ek[0] in "aıoueiöü": okunus = okunus[:-1] + "d"
    return okunus + ek

EK = r"(?:['’]([a-zçğıöşü]+))?"
TAM = r"(\d{1,3}(?:\.\d{3})+|\d+)"
def duz(s): return s.replace(".", "")

def ondalik(tam, kesir):
    if kesir == "5": return "yarım" if int(tam) == 0 else sayi(tam) + " buçuk"
    sifir = "sıfır " * (len(kesir) - len(kesir.lstrip("0")))
    return f"{sayi(tam)} virgül {sifir}" + (sayi(kesir) if int(kesir) else "").strip()

def saat(m):
    s, d = int(m[1]), int(m[2])
    if s > 24 or d > 59: return m[0]
    return ekle(sayi(s) + (f" {'sıfır ' if d < 10 else ''}{sayi(d)}" if d else ""), m[3])

def tarih(m):
    g, a, y = int(m[1]), int(m[2]), m[3]
    return ekle(f"{sayi(g)} {AYLAR[a]} {sayi(y)}", m[4]) if 1 <= g <= 31 and 1 <= a <= 12 else m[0]

PARA = {"TL": "lira", "₺": "lira", "$": "dolar", "€": "avro"}

def para(m):
    birim = PARA[m[3]]
    alt = {"lira": "kuruş", "dolar": "sent", "avro": "sent"}[birim]
    s = f"{sayi(duz(m[1]))} {birim}"
    if m[2] and int(m[2]): s += f" {sayi(m[2].ljust(2, '0'))} {alt}"
    return ekle(s, m[4])

AGDA = {"gmail": "cimeyl", "hotmail": "hotmeyl", "outlook": "autluk", "yahoo": "yahu", "google": "gugıl", "youtube": "yutub", "facebook": "feysbuk", "whatsapp": "vatsap", "github": "githab", "twitter": "tivitır", "linkedin": "linkdin", "icloud": "ayklaud", "wikipedia": "vikipedi",
         "www": "ve ve ve", "com": "kom", "co": "ko", "tr": "te re", "io": "i o", "ai": "a i", "tv": "te ve", "uk": "u ke", "q": "kü", "w": "ve", "x": "iks"}
ISARET = {".": "nokta", "@": "et", "-": "tire", "_": "alt tire", "/": "bölü", "?": "soru işareti", "=": "eşittir", "&": "ve", "#": "diyez", "+": "artı"}
SONLUK = "com|net|org|edu|gov|info|biz|io|ai|co|app|dev|tv|tr"
SIRA_ARD = "Soka[kğ]|Cadde|Lig|Ordu|Kolordu|Filo|Sınıf|Kat|Etap|Tur|Gün|Hafta|Dönem|Madde|Meşrutiyet|Köprü|Uluslararası|Ulusal|Geleneksel|Olağan|Abdülhamid|Bayezid|Beyazıt|Ramses|Elizabeth|Wilhelm|Nikolay|Katerina|Louis|Henry|Alparslan|Kılıç|Murat|Mehmet|Mustafa|Ahmet|Selim|Osman|Karl|Charles|Bölüm|Cilt|Kısım|Yüzyıl"
ROMA_ARD = "Dünya|Murat|Mehmet|Mustafa|Ahmet|Selim|Osman|Karl|Charles|Bölüm|Cilt|Kısım|Yüzyıl"   # V. ve X. bir adın baş harfi de olabilir (V. Hugo): yalnızca bunların önünde sayıdır

def adres(m):
    """İnternet ve e-posta adresi: site.com.tr -> site nokta kom nokta te re"""
    s = m[1]; k = re.search(r"[./?!,;:…]*$", s); art = k[0].lstrip("/"); s = s[:k.start()].replace("İ", "i").lower(); o = []
    for p in re.findall(r"[a-zçğıöşü]+|[0-9]+|[.@\-_/?=&#+]", re.sub(r"^https?://", "", s)):
        if p in ISARET: o.append(ISARET[p])
        elif p in AGDA: o.append(AGDA[p])
        elif p.isdigit(): o.append(sifirli(p) if len(p) <= 4 else " ".join(sayi(h) for h in p))
        elif not re.search("[aeıioöuü]", p): o.append(" ".join(AGDA.get(h) or HARF[h.upper()] for h in p))
        else: o.append(p)
    return ekle(" ".join(o), m[2]) + art

def adresler(t):
    y = r"(?:/[^\s'’\"”)]*)?"
    t = re.sub(rf"(?<![\w@])([\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+){EK}", adres, t)
    t = re.sub(rf"(?<![\w@])((?:https?://|www\.)[\w\-]+(?:\.[\w\-]+)*{y}){EK}", adres, t, flags=re.I)
    return re.sub(rf"(?<![\w@./\-])([\w\-]+(?:\.[\w\-]+)*\.(?:{SONLUK})(?![\w\-]|\.\w){y}){EK}", adres, t)

def roma(s):
    """39'a kadar (I, V, X); kurala uymayan yazılışta None"""
    if not re.fullmatch(r"X{0,3}(?:IX|IV|V?I{0,3})", s): return None
    d = [{"I": 1, "V": 5, "X": 10}[h] for h in s]; return sum(-a if a < b else a for a, b in zip(d, d[1:] + [0]))

def romalar(t):
    t = re.sub(rf"(?<!\w)((?:[Bb]ölüm|[Cc]ilt|[Kk]ısım|[Mm]adde|[Ee]k)\s)([IVX]+)(?!\w)", lambda m: m[1] + sayi(roma(m[2])) if roma(m[2]) else m[0], t)   # Bölüm IV.
    t = re.sub(rf"(?<!\w)([IVX]{{2,}}|I|[VX](?=\.\s(?:[a-zçğıöşü]|{ROMA_ARD})))\.(?=\s[a-zçğıöşüA-ZÇĞİÖŞÜ])", lambda m: sira(roma(m[1])) if roma(m[1]) else m[0], t)
    t = re.sub(r"(?<!\w)([IVX]{2,})(?=\s[Yy]üzyıl)", lambda m: sira(roma(m[1])) if roma(m[1]) else m[0], t)
    return re.sub(rf"(?<!\w)([IVX]{{2,}})(?!\w){EK}", lambda m: ekle(sayi(roma(m[1])), m[2]) if roma(m[1]) else m[0], t)

BIRIM = {"km²": "kilometrekare", "km2": "kilometrekare", "cm²": "santimetrekare", "cm2": "santimetrekare", "m²": "metrekare", "m2": "metrekare", "cm³": "santimetreküp", "m³": "metreküp", "m3": "metreküp",
         "km": "kilometre", "cm": "santimetre", "mm": "milimetre", "m": "metre", "kg": "kilogram", "mg": "miligram", "gr": "gram", "g": "gram", "ml": "mililitre", "lt": "litre", "l": "litre", "L": "litre",
         "dk": "dakika", "sn": "saniye", "kWh": "kilovat saat", "kW": "kilovat", "W": "vat", "V": "volt", "kHz": "kilohertz", "MHz": "megahertz", "GHz": "gigahertz", "Hz": "hertz",
         "KB": "kilobayt", "MB": "megabayt", "GB": "gigabayt", "TB": "terabayt"}
BIRIM_AD = "|".join(sorted(BIRIM, key=lambda b: (-len(b), b)))

def sifirli(s):
    """007 -> sıfır sıfır yedi: baştaki sıfırlar da söylenir"""
    k = s.lstrip("0"); return " ".join(["sıfır"] * (len(s) - len(k)) + ([sayi(k)] if k else []))

def telefon(m):
    return ("artı doksan " if m[1] else "sıfır ") + ", ".join(sifirli(g) for g in m.groups()[1:])

def kesir(m):
    a, b = int(m[2]), int(m[3])
    if (a, b) == (7, 24): o = "yedi yirmi dört"
    elif m[1] or a >= b or b > 10: o = f"{sayi(a)} bölü {sayi(b)}"      # kapı numarası (No: 3/5) ve büyük paydalar
    elif (a, b) == (1, 2): o = "yarım"
    elif (a, b) == (1, 4): o = "çeyrek"
    else: o = ekle(sayi(b), "de") + " " + sayi(a)
    return (m[1] or "") + ekle(o, m[4])

ZAMAN = {"sn": "saniye", "s": "saniye", "saniye": "saniye", "dk": "dakika", "dakika": "dakika", "sa": "saat", "saat": "saat", "h": "saat", "gün": "gün", "hafta": "hafta", "ay": "ay", "yıl": "yıl"}
SAYILAN = {"dev": "devir", "kcal": "kilokalori", "Mbit": "megabit", "Gbit": "gigabit", "kişi": "kişi", "adet": "adet", "kelime": "kelime", "atım": "atım", "araç": "araç", "ton": "ton"}
TANE = "kişi|adet|tane|paket|kutu|porsiyon|öğrenci|hane|ton|sayfa"
SAYI = r"[-−]?\d+(?:[.,]\d+)*(?:\s?[-–]\s?\d+(?:[.,]\d+)*)?(?:\s(?:bin|milyon|milyar))?"
AD = lambda D: "|".join(sorted(D, key=lambda b: (-len(b), b)))

def payda(b, pay=""):
    """Bölü işaretinin sağı: zaman ve derişim -de alır, ötekiler 'başına'"""
    if b in ZAMAN: return ekle(ZAMAN[b], "de")
    o = "desilitre" if b == "dL" else BIRIM.get(b, b)
    return ekle(o, "de") if pay in ("mg", "g", "gr", "kg") and re.search("litre|küp", o) else o + " başına"

def oranlar(t):
    """3,30 TL/kWh -> kilovat saat başına 3,30 TL; 6,5 L/100 km -> 100 kilometrede 6,5 L"""
    t = re.sub(rf"(?<!\w)([₺$€])\s?(\d+(?:[.,]\d+)*(?:\s(?:bin|milyon|milyar)(?!\w))?)", r"\2 \1", t)         # ₺250 -> 250 ₺
    t = re.sub(r"(?<=\d)\s?([MG])bps(?!\w)", r" \1bit/sn", t)
    e = lambda s: "'" + s if s else ""
    t = re.sub(rf"(?<![\w.,/])({SAYI})\s?(L|lt|litre|kWh)/100\s?km(?!\w){EK}", lambda m: f"100 kilometrede {m[1]} {m[2]}{e(m[3])}", t)
    t = re.sub(rf"(?<![\w.,/])({SAYI})\s?(TL|[₺$€])\s?/\s?([a-zçğıöşüA-Z]+[²³23]?)(?![\w/]){EK}", lambda m: f"{payda(m[3])} {m[1]} {m[2]}{e(m[4])}", t)
    t = re.sub(rf"(?<![\w.,/])({SAYI})\s?({AD({**BIRIM, **SAYILAN})})/({AD(ZAMAN)}|{BIRIM_AD}|dL|{TANE})(?![\w/]){EK}",
               lambda m: m[0] if m[2] == "km" and m[3] in ("s", "sa", "h") else f"{payda(m[3], m[2])} {m[1]} " + (SAYILAN.get(m[2]) or m[2]) + e(m[4]), t)
    t = re.sub(rf"(?<![\w/])(TL|[₺$€])/({AD(ZAMAN)}|{BIRIM_AD}|{TANE})(?![\w/])", lambda m: payda(m[2]) + " " + PARA[m[1]], t)
    return re.sub(rf"(?<=\d)(\s(?:bin|milyon|milyar|trilyon))\s?(TL(?!\w)|[₺$€]){EK}", lambda m: m[1] + " " + ekle(PARA[m[2]], m[3]), t)

def olculer(t):
    """Telefon, eksi/artı, derece, birim, kesir ve noktayla yazılan saat; ötekilerden önce çalışır."""
    t = oranlar(t)
    t = re.sub(r"(?<![\w+])(?:(\+90)\s?|0\s?)\(?(\d{3})\)?[\s-]?(\d{3})[\s-]?(\d{2})[\s-]?(\d{2})(?!\w)", telefon, t)
    t = re.sub(rf"(?<![\w.,])(\d+)\.(\d{{1,2}})(?=\s?(?:(?:TL|{BIRIM_AD})(?!\w)|[₺$€°]))", r"\1,\2", t)      # 12.50 TL -> 12,50 TL
    t = re.sub(r"(%\s?\d+)\.(\d{1,2})(?!\w|\.\d)", r"\1,\2", t)
    t = re.sub(r"(?<![^\s(])[-−](?=\d)", "eksi ", t); t = re.sub(r"(?<![^\s(])\+(?=\d)", "artı ", t)
    t = re.sub(rf"(?<=\d)\s?°(?:\s?([CF])(?!\w))?{EK}", lambda m: " " + ekle("derece" + (" fahrenhayt" if m[1] == "F" else ""), m[2]), t)
    t = re.sub(rf"(?<![\w.,]){TAM}(,\d+)?\s?km/(?:sa|s|h)(?!\w){EK}", lambda m: f"saatte {m[1]}{m[2] or ''} " + ekle("kilometre", m[3]), t)
    t = re.sub(rf"(?<=\d)\s?({BIRIM_AD})(?!\w|/){EK}", lambda m: " " + ekle(BIRIM[m[1]], m[2]), t)
    t = re.sub(r"(?<=\d)\s?[x×]\s?(?=\d)", " çarpı ", t)
    t = re.sub(r"(?<![\w.,/])(\d+)\s1/2(?![\w/])", lambda m: sayi(m[1]) + " buçuk", t)
    t = re.sub(rf"(?<![\w.,/])([Nn]o[.:]?\s?)?(\d{{1,3}})/(\d{{1,3}})(?![\w/]){EK}", kesir, t)
    return t

def normalize(t):
    t = romalar(adresler(unicodedata.normalize("NFC", t)))
    for k, v in KISALTMA.items(): t = re.sub(rf"(?<!\w){re.escape(k)}", v, t)
    for k, v in YABANCI.items(): t = re.sub(rf"\b{k}{EK}", lambda m: ekle(v, m[1]), t, flags=re.I)
    t = re.sub(rf"\b(\d{{1,2}})[./](\d{{1,2}})[./](\d{{4}})\b{EK}", tarih, t); t = olculer(t)
    t = re.sub(rf"\b(\d{{1,2}}):(\d{{2}})\b{EK}", saat, t)
    t = re.sub(r"\b(\d{1,2})\.(\d{2})['’]([dt][ea]n?)\b", saat, t)
    t = re.sub(rf"(?<![\w.,])((?<=[Ss]aat )\d|[01]\d|2[0-4])\.([0-5]\d)(?!\w|[.,]\d){EK}", saat, t)       # 14.30 toplantısı
    t = re.sub(rf"(?<![\w.,])(\d+)\.(\d{{1,2}})(?!\w|[.,]\d){EK}", lambda m: ekle(ondalik(m[1], m[2]), m[3]), t)   # 12.5
    t = re.sub(rf"\b{TAM}(?:,(\d{{1,2}}))?\s?(TL\b|[₺$€]){EK}", para, t)
    t = re.sub(rf"%\s?{TAM}(?:,(\d+))?{EK}",
               lambda m: ekle("yüzde " + (ondalik(duz(m[1]), m[2]) if m[2] else sayi(duz(m[1]))), m[3]), t)
    t = re.sub(rf"(?<![\w.,])(\d{{1,3}})\.(?=\s(?:Dünya Savaş|(?:{SIRA_ARD})(?:[dt][ea]n?|s?[ıiuü](?:n?[dt][ea]n?|n[ıiuü]n?|n[ae])?)?(?!\w)))", lambda m: sira(m[1]), t)       # 2. Dünya Savaşı
    t = re.sub(r"(?<![\w.,])(\d{1,3})\.['’](?=l[iıuü]k)", lambda m: sira(m[1]), t)                          # 1.'lik
    t = re.sub(r"\b(\d+)\.(?=\s[a-zçğıöşü])", lambda m: sira(m[1]), t)
    t = re.sub(rf"\b{TAM},(\d+){EK}", lambda m: ekle(ondalik(duz(m[1]), m[2]), m[3]), t)
    t = re.sub(rf"\b{TAM}(?!\d){EK}", lambda m: ekle(sifirli(m[1]) if m[1][0] == "0" and len(m[1]) > 1 and "." not in m[1] else sayi(duz(m[1])), m[2]), t)
    # Sesli harf içermeyen ya da sık geçen büyük harfli kısaltmalar harf harf okunur
    t = re.sub(rf"\b([A-ZÇĞİÖŞÜ]{{2,6}})\b{EK}", lambda m: ekle(" ".join(HARF[h] for h in m[1]), m[2])
               if all(h in HARF for h in m[1]) and (m[1] in HARFLI or not re.search("[AEIİOÖUÜ]", m[1])) else m[0], t)
    return re.sub(r"\s+", " ", t).strip()

def karsilastir(t):
    """Whisper çıktısı ile asıl metni aynı biçime getirir."""
    t = kucuk(normalize(t)).translate(str.maketrans("âîû", "aiu"))
    return " ".join(re.sub(r"[^\w\s]", " ", re.sub(r"['’]", "", t)).split())
