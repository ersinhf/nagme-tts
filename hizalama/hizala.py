"""Yazıyı sese harf harf oturtur ve her harfin gerçekten söylenip söylenmediğini puanlar.

'Kulak', CTC ile eğitilmiş bir wav2vec2 modelidir: her 20 ms için hangi harfi duyduğunu söyler. Whisper'dan farkı,
cümleyi anlamlı hale getirmeye çalışmamasıdır. İki tür kulak desteklenir: Türkçe harf çıkaran ve IPA ses çıkaran.
"""
import numpy as np
from sesler import cevir, UNLU, HARF
KARE = 0.02  # modelin bir karesi (sn)

# IPA çıkaran modelde Türkçe harfe karşılık kabul edilen sesler
IPA = {
 "a": "a ɑ ɐ ʌ aː ɑː ä", "e": "e ɛ eː ɛː æ e̞ eɪ æː", "ı": "ɯ ɨ ə ɪ ʉ ɵ ᵻ ɯᵝ ɨː", "i": "i iː ɪ ᵻ i.", "o": "o ɔ oː ɔː oʊ o̞ əʊ", "ö": "ø œ øː œː ɵ ɜː ɔø œ̃ oe",
 "u": "u uː ʊ ʉ", "ü": "y yː ʉ", "b": "b bː bʲ", "c": "dʒ dʒː dʑ dʒʲ dZ dʑʲ", "ç": "tʃ tʃː tɕ tʃʲ tʃʰ tɕh tS", "d": "d dː dʲ d^ ɖ d[", "f": "f fʲ pf",
 "g": "ɡ ɡː ɟ ɡʲ ɣ ɟː ɟʰ", "h": "h ħ ç x χ xʲ", "j": "ʒ ʑ ʐ ʒʲ", "k": "k kː c kʲ cː kʰ cʰ kh q", "l": "l lː ɫ ɭ ʎ ɭʲ l̩ əl", "m": "m mʲ", "n": "n ŋ nʲ ɲ n̩ ɳ ɴ N",
 "p": "p pː pʲ ph pʰ", "r": "ɾ r ɹ ʁ ɻ ɽ rʲ r̝ r̝̊ ɚ", "s": "s sː sʲ s̪ s^ s̪ː", "ş": "ʃ ɕ ʂ ʃʲ ɕʲ S", "t": "t tː t̪ tʲ tʰ th t^ t̪ː ʈ t[", "v": "v w ʋ β vʲ", "y": "j ʝ", "z": "z zː",
 "ğ": "j ɣ w ʔ",
}
HARFLER = [h for h in HARF]

class Kulak:
    """Model çıktısını harf olasılıklarına indirger: sütunlar HARFLER, son sütun 'ses yok' (boş)."""
    def __init__(s, vocab):
        s.vocab = vocab; s.ipa = "ʃ" in vocab; n = len(vocab); s.M = np.zeros((len(HARFLER) + 1, n)); s.no = {h: i for i, h in enumerate(HARFLER)}
        esk = dict(zip("âîûëw", "aiuev"))
        for t, i in vocab.items():
            if t in ("|", "'", "-") or t.startswith(("[", "<")): s.M[-1, i] = 1
            elif not s.ipa and esk.get(t, t) in s.no: s.M[s.no[esk.get(t, t)], i] = 1
        if s.ipa:
            for h, l in IPA.items():
                for t in l.split():
                    if t in vocab: s.M[s.no[h], vocab[t]] = 1
    def __call__(s, logp):
        P = np.exp(logp.astype("float64")) @ s.M.T
        return np.log(P + 1e-7)

def dizi(B):
    """[(harf, sözcük, seçimlik mi, birim no)]. Uzun ünlüde ğ ile ikinci ünlü, ikiz seslerde ikinci ses seçimliktir."""
    D = []
    for i, (b, k) in enumerate(B):
        h = {"â": "a", "û": "u"}.get(b[0], b[0]); D.append((h, k, bool(D) and D[-1][0] == h, i))
        if len(b) > 1: D += [("ğ", k, True, i), (h, k, True, i)]
    return D

def viterbi(E, h, sec):
    """E: kare x (harf+boş). h: harf numaraları, sec: seçimlik mi. Harf başına (ilk, son kare) ya da None, yol, puan."""
    F = len(E); N = len(h); J = 2 * N + 1; EKSI = -1e9
    e = np.empty((F, J)); e[:, 0::2] = E[:, -1:]; e[:, 1::2] = E[:, h]
    gec = np.full((7, J), EKSI); gec[0] = 0; gec[1, 1:] = 0
    for i in range(N):
        j = 2 * i + 1                                      # i. harfin durumu; j-1 öncesindeki, j+1 ardındaki boşluk
        if sec[i]: gec[2, j + 1] = 0                       # harfi atla: boşluktan boşluğa
        k = i - 1
        while k >= 0:                                      # önceki harften (gerekirse seçimlikleri atlayarak) doğrudan geçiş
            if h[k] != h[i] and j - 2 * k - 1 < 7: gec[j - 2 * k - 1, j] = 0
            if not sec[k]: break
            k -= 1
    v = np.full(J, EKSI); v[:2] = e[0, :2]; iz = np.zeros((F, J), np.int64); a = np.full((7, J), EKSI); ix = np.arange(J)
    for f in range(1, F):
        for s in range(7): a[s, s:] = v[:J - s] + gec[s, s:]
        iz[f] = a.argmax(0); v = a[iz[f], ix] + e[f]
    son = [J - 1]; i = N - 1
    while i >= 0:
        son.append(2 * i + 1)
        if not sec[i]: break
        i -= 1
    j = max(son, key=lambda q: v[q]); puan = v[j]; yol = np.empty(F, int)
    for f in range(F - 1, -1, -1): yol[f] = j; j -= iz[f, j]
    ar = []
    for i in range(N):
        w = np.flatnonzero(yol == 2 * i + 1); ar.append((int(w[0]), int(w[-1])) if len(w) else None)
    return ar, yol, float(puan)

def hizala(E, okunus, kulak):
    """E: harf log-olasılıkları (Kulak çıktısı). Harf başına aralık + puan. puan > 0: beklenen harf en güçlü yabancıdan baskın."""
    B, S = cevir(okunus); D = dizi(B); h = [kulak.no[d[0]] for d in D]; sec = [d[2] for d in D]
    if not D or len(E) < 2 * len(D): return None
    ar, yol, top = viterbi(E, h, sec); var = [i for i, a in enumerate(ar) if a]; C = []; Z = len(E)
    for n, i in enumerate(var):
        a, b = ar[i]; L = ar[var[n - 1]][1] + 1 if n else 0; R = ar[var[n + 1]][0] - 1 if n + 1 < len(var) else Z - 1
        W = E[max(L, a - 4):min(R, b + 4) + 1, :-1].copy(); W[:, h[i]] = -99; bek = float(E[a:b + 1, h[i]].max()); q = np.unravel_index(W.argmax(), W.shape)
        C.append({"h": D[i][0], "k": D[i][1], "birim": D[i][3], "sec": sec[i], "a": a, "s": b, "bek": bek, "yab": float(W[q]), "duyulan": HARFLER[int(q[1])]})
    # metinde olmayan sesler: 'boş' sayılan karelerde duyulan harfler (komşu harfin kuyruğu değilse)
    faz = 0.0; dy = ""
    for f in np.flatnonzero(yol % 2 == 0):
        j = yol[f]; kom = {h[i] for i in (j // 2 - 2, j // 2 - 1, j // 2, j // 2 + 1) if 0 <= i < len(h)} | {kulak.no["ğ"]}
        r = E[f, :-1].copy(); r[list(kom)] = -99; m = float(np.exp(r.max()))
        if m > faz: faz, dy = m, HARFLER[int(r.argmax())]
    return {"C": C, "B": B, "S": S, "puan": (top - float(E.max(1).sum())) / len(D), "fazla": faz, "fazla_harf": dy}
