"""Modeli ölçer: sınama cümlelerini ve verideki hiçbir cümleye benzemeyen yeni cümleleri okutur, Whisper'la geri yazıya döker.

python degerlendir.py --model model.pt --veri /content/oz [--adet 100]      CER: harf hata oranı, düşük olan iyi (ses başına en çok %100: Whisper takılıp aynı sözcüğü yinelerse ortalama bozulmasın)
"""
import argparse, collections, json, sys, time
import numpy as np, torch
from scipy.signal import resample_poly
from egit import TEST, Veri
from model import yukle
from seslendir import oku
from metin import karsilastir
YENI = TEST + ["Kargonuz yarın saat 9 ile 12 arasında teslim edilecek.", "Çocuklar bahçede top oynarken yağmur başladı.", "Bu kitabı daha önce okumuş muydun?", "Pijamalı hasta yağız şoföre çabucak güvendi.", "Öğretmenimiz, ödevleri cuma gününe kadar bitirmemizi istedi.",
   "Eyvah, anahtarı içeride unuttum!", "Üç yüz elli gram peynir, iki ekmek ve bir düzine yumurta alır mısın?", "Doğduğu köyden ayrılalı kırk yıl olmuştu, ama ağabeyini hiç unutmamıştı."]

def uzaklik(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        o, d[0] = d[0], i
        for j, y in enumerate(b, 1): o, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, o + (x != y))
    return d[-1]

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--veri", required=True); p.add_argument("--adet", type=int, default=100); p.add_argument("--whisper", default="openai/whisper-large-v3-turbo"); A = p.parse_args()
    from transformers import pipeline
    c = "cuda" if torch.cuda.is_available() else "cpu"; m = yukle(A.model, c); V = Veri(A.veri); W = pipeline("automatic-speech-recognition", A.whisper, device=c, dtype=torch.float16 if c == "cuda" else torch.float32); R = V.bolum("sinama")[:A.adet]
    I = [("yeni", t, oku(m, t)) for t in YENI] + [("sınama", r["okunus"], oku(m, r["okunus"])) for r in R] + [("kayıt (öğretmen)", r["okunus"], V.ses[r["bas"] * 256:(r["bas"] + r["kare"]) * 256].astype("float32") / 32767) for r in R]
    Y = W([{"raw": np.pad(resample_poly(y, 2, 3).astype("float32"), 8000), "sampling_rate": 16000} for _, _, y in I], batch_size=16, generate_kwargs={"language": "turkish", "task": "transcribe", "max_new_tokens": 160}); T = collections.defaultdict(list)
    for (ad, t, y), w in zip(I, Y):
        a, b = karsilastir(t).replace(" ", ""), karsilastir(w["text"]).replace(" ", ""); h = min(1, uzaklik(a, b) / max(len(a), 1)); T[ad].append(h)
        if ad == "yeni" or h > .1: print(f"  {ad} {h:.2f} | {t} | {w['text'].strip()}")
    for ad, h in T.items(): print(f"SONUC {ad}: {len(h)} ses, ortalama CER %{100 * np.mean(h):.1f}, kusursuz %{100 * np.mean(np.array(h) == 0):.0f}")
