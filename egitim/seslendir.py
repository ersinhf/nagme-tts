"""Eğitilmiş modelle metin okutur:  python seslendir.py --metin "Merhaba!" --cikti merhaba.wav
--model verilmezse model ilk çalıştırmada Hugging Face'ten indirilir, sonra bilgisayardaki kopya kullanılır."""
import argparse, json
import numpy as np, soundfile as sf, torch
from model import yukle
from yazi import cumleler, kodla

DEPO = "ersinhf/nagme-turkish-tts"

def indir(depo=DEPO):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try: ad = json.load(open(hf_hub_download(depo, "config.json"), encoding="utf-8"))["model_file"]
    except EntryNotFoundError: ad = "nagme-v1.0.pt"
    return hf_hub_download(depo, ad)

def oku(m, metin, hiz=1.0, perde=0.0, ezgi=1.0, ara=0.12):
    P = []
    for i, c in enumerate(cumleler(metin)): P += ([np.zeros(int(ara * m.a.sr), "float32")] if i else []) + [m.seslendir(kodla(c)[0], hiz, perde, ezgi, i).float().cpu().numpy()]
    if not P: raise ValueError("okunacak bir şey yok")
    y = np.concatenate(P); return y * min(1, .99 / max(np.abs(y).max(), 1e-6))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", help="model dosyası; verilmezse Hugging Face'ten indirilir"); p.add_argument("--metin", required=True); p.add_argument("--cikti", default="ses.wav")
    p.add_argument("--hiz", type=float, default=1.0); p.add_argument("--perde", type=float, default=0.0, help="yarım ses"); p.add_argument("--ezgi", type=float, default=1.0, help="1'den büyük: tonlama daha hareketli"); a = p.parse_args()
    m = yukle(a.model or indir()); sf.write(a.cikti, oku(m, a.metin, a.hiz, a.perde, a.ezgi), m.a.sr); print(a.cikti)
