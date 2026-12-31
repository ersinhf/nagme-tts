"""Türkçe yazı -> ses birimleri (harf temelli, kendi kurallarımız).

Türkçede yazı okunuşa çok yakın olduğu için birimler harflerle neredeyse aynı. Tek özel kural 'ğ':
önceki ünlüyü uzatır (dağ -> d a:), ardından aynı ünlü gelirse ikisi tek uzun ünlü olur (ağaç -> a: ç).
"""
import re
from metin import normalize, kucuk
UNLU = "aeıioöuü"; HARF = "abcçdefgğhıijklmnoöprsştuüvyz"
SEMBOL = [h for h in HARF if h != "ğ"] + [u + ":" for u in UNLU] + ["â", "û"]  # â, û: önündeki k/g/l ince okunur
DUZELT = {"q": "k", "w": "v", "x": "ks", "î": "i", "é": "e", "ñ": "n", "ä": "a"}

def sozcukler(okunus):
    """[(sözcük, ardındaki noktalama)]"""
    s = "".join(DUZELT.get(h, h) for h in kucuk(okunus)); s = re.sub(r"(?<=\w)['’](?=\w)", "", s)
    return [(m[1], m[2]) for m in re.finditer(r"([a-zçğıöşüâû]+)([^a-zçğıöşüâû]*)", s)]

def birimler(sozcuk):
    c = []; i = 0
    while i < len(sozcuk):
        h = sozcuk[i]
        if h == "ğ":
            if c and c[-1] in UNLU:
                u = c[-1]; c[-1] = u + ":"
                if i + 1 < len(sozcuk) and sozcuk[i + 1] == u: i += 1
        else: c.append(h)
        i += 1
    return c

def cevir(okunus):
    """[(birim, sözcük no)], [(sözcük, noktalama)]"""
    S = sozcukler(okunus); return [(b, k) for k, (s, _) in enumerate(S) for b in birimler(s)], S

if __name__ == "__main__":
    for t in ["ağaç dağ değil öğretmen kâğıt soğuk düğün eğer sığır yağmur", "Ankara'da 15.00'te x"]:
        print([" ".join(birimler(s)) for s, _ in sozcukler(normalize(t))])
