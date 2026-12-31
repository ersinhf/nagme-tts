"""Eğitilmiş modelle metin okutur:  python seslendir.py --model model.pt --metin "Merhaba!" --cikti merhaba.wav"""
import argparse
import numpy as np, soundfile as sf, torch
from model import yukle
from yazi import cumleler, kodla

def oku(m, metin, hiz=1.0, perde=0.0, ezgi=1.0, ara=0.12):
    P = []
    for i, c in enumerate(cumleler(metin)): P += ([np.zeros(int(ara * m.a.sr), "float32")] if i else []) + [m.seslendir(kodla(c)[0], hiz, perde, ezgi, i).float().cpu().numpy()]
    if not P: raise ValueError("okunacak bir şey yok")
    y = np.concatenate(P); return y * min(1, .99 / max(np.abs(y).max(), 1e-6))

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--metin", required=True); p.add_argument("--cikti", default="ses.wav")
    p.add_argument("--hiz", type=float, default=1.0); p.add_argument("--perde", type=float, default=0.0, help="yarım ses"); p.add_argument("--ezgi", type=float, default=1.0, help="1'den büyük: tonlama daha hareketli"); a = p.parse_args()
    m = yukle(a.model); sf.write(a.cikti, oku(m, a.metin, a.hiz, a.perde, a.ezgi), m.a.sr); print(a.cikti)
