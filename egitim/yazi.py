"""Metin -> modelin okuduğu simgeler. Eğitimde de seslendirmede de aynı kod çalışır.

Dizi: <bas> birimler, sözcük aralarında ' ' ya da ',', en sonda '.', '?' veya '!' ve <son>.
Sözcük arası, noktalama, <bas> ve <son> 'durak' simgeleridir: hiç sürmeyebilir de (0 kare), sessizlik de tutabilirler.
"""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hizalama"))
from metin import normalize
from sesler import SEMBOL, UNLU, cevir, sozcukler
SIMGE = ["<dolgu>", "<bas>", "<son>", " ", ",", ".", "?", "!"] + SEMBOL
NO = {s: i for i, s in enumerate(SIMGE)}; ILK_BIRIM = 8
UNLU_NO = [NO[s] for s in SEMBOL if s[0] in UNLU + "âû"]

def durak(p, son=False):
    """Bir sözcüğün ardındaki yazıdan tek bir durak simgesi çıkarır."""
    for i in "?!": 
        if i in p: return i
    if son or "." in p or "…" in p: return "."
    return "," if re.search(r"[,;:()\[\]«»“”\"]|\s[-–—]|[–—]", p) else " "

def kodla(okunus):
    """(simge numaraları, birim i'nin dizideki yeri, k. sözcüğün ardındaki durağın yeri)"""
    B, S = cevir(okunus); D = [NO["<bas>"]]; yer = []; ara = {}
    for i, (b, k) in enumerate(B):
        if i and k != B[i - 1][1]: ara[B[i - 1][1]] = len(D); D.append(NO[durak(S[B[i - 1][1]][1])])
        yer.append(len(D)); D.append(NO[b])
    if B: D.append(NO[durak(S[B[-1][1]][1], True)])
    return D + [NO["<son>"]], yer, ara

def cumleler(metin, en_cok=220):
    """Uzun metni, modelin eğitimde gördüğü uzunlukta okunabilir cümlelere böler (her biri okunuş olarak)."""
    cikti = []
    for satir in re.split(r"\n+", metin):
        t = normalize(satir)
        for c in re.split(r"(?<=[.!?…])[\"”’')]*\s+", t):
            while len(c) > en_cok:                       # çok uzunsa önce virgülden, olmazsa boşluktan böl
                k = max(c.rfind(", ", 60, en_cok), c.rfind("; ", 60, en_cok)); k = k + 1 if k > 0 else max(c.rfind(" ", 0, en_cok), 0) or en_cok
                cikti.append(c[:k].rstrip(",; ") + ","); c = c[k:].strip()
            cikti.append(c)
    return [c for c in cikti if sozcukler(c)]
