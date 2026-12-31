"""Robotiklik ölçüleri: kayıt ile modelleri aynı cümlelerde karşılaştırır. Hedef düşük ya da yüksek değer değil, KAYIT satırına yakın olmaktır.

python dogallik.py --veri <hazirla.py çıktısı> model_a.pt model_b.pt ...
Ses ölçüleri gerçek perdeyle, modelin kendi tonlama koşuluyla alınır.
  düzen    ünlülerde ardışık dönemlerin benzerliği (dB); kayıttan yüksekse ses mekanik, düşükse gürültülü
  titreşim tiz hışırtının ses telleriyle birlikte dalgalanması (2-4, 4-8, 8-12 kHz)
  renk     kareden kareye tayf değişimi (dB; alt ve üst mel bantları)
  durak    duraklarda 2 kHz üstü enerji (dB, cümlenin gücüne göre)
"""
import argparse, numpy as np, torch
from scipy.signal import butter, hilbert, sosfiltfilt
from egit import Veri
from kayip import mel_suzgeci
from model import yukle
from yazi import ILK_BIRIM, UNLU_NO
BANT = ((2000, 4000), (4000, 8000), (8000, 11500)); SUZ = [butter(4, b, "bandpass", fs=24000, output="sos") for b in BANT]; W = np.hanning(1024); MEL = mel_suzgeci(24000, 1024, 80).numpy(); F = np.fft.rfftfreq(1024, 1 / 24000)

def olc(x, r, hz):
    T = r["kare"]; D = np.repeat(r["simge"], r["sure"]); u = np.isin(D, list(UNLU_NO)); x = x.astype("float64"); Z = [np.abs(hilbert(sosfiltfilt(q, x))) for q in SUZ]; y = np.pad(x, 1024); K = [t for t in range(5, T - 5) if u[t - 2:t + 3].all()][::3]; o = [[], [], [], []]
    for t in K:
        c = t * 256 + 1152; p = 24000 / hz[t]; a = y[c - 600:c + 600]; b = max((a * y[c - 600 + d:c + 600 + d]).sum() / np.sqrt((a * a).sum() * (y[c - 600 + d:c + 600 + d] ** 2).sum() + 1e-12) for d in range(int(p * .96), int(p * 1.04) + 2)); b = min(max(b, 1e-3), .9999)
        o[0].append(10 * np.log10(b / (1 - b))); c -= 1024; n = np.arange(1024) / 24000
        for i, z in enumerate(Z): q = z[c - 512:c + 512] * W; o[i + 1].append(max(2 * abs((q * np.exp(-2j * np.pi * hz[t] * k * n)).sum()) / (q.sum() + 1e-12) for k in (.98, 1, 1.02)))
    G = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(x, 512), 1024)[128::256][:T] * W)) ** 2; L = 10 * np.log10((np.sqrt(G) @ MEL.T) ** 2 + 1e-7); d = np.abs(np.diff(L, axis=0))[u[1:] & u[:-1]]; s = D < ILK_BIRIM; s[:3] = False
    return [*map(np.mean, o), d[:, :40].mean(), d[:, 40:].mean(), np.mean(10 * np.log10(G[s][:, F > 2000].mean(1) / (x ** 2).mean() + 1e-9)) if s.any() else np.nan]

@torch.inference_mode()
def uret(m, V, r):
    b = V.topla([r], "cpu"); g, _ = m.kodla(b["simge"]); k, km, _ = m.yay(g, b["sure"]); k, e = m.ezgi_tahmin(k, km); g = m.coz(k, m.kosul(e), km)
    return m.ses_uret(g, b["pro"][..., 0], torch.randn(1, km.shape[1] * 256, generator=torch.Generator().manual_seed(3)))[0].numpy()

def main():
    p = argparse.ArgumentParser(); p.add_argument("--veri", required=True); p.add_argument("--adet", type=int, default=24); p.add_argument("model", nargs="*"); A = p.parse_args(); V = Veri(A.veri); R = V.bolum("dogrulama")[:A.adet]
    ref = V.meta["perde_ref"]; H = [ref * np.exp(V.pro[r["bas"]:r["bas"] + r["kare"], 0]) for r in R]
    def yaz(ad, S): v = np.nanmean([olc(x, r, h) for x, r, h in zip(S, R, H)], 0); print(f"{ad[-28:]:28s} düzen {v[0]:5.1f} | titreşim {v[1]:.2f} {v[2]:.2f} {v[3]:.2f} | renk {v[4]:.2f} {v[5]:.2f} | durak {v[6]:.1f}", flush=True)
    yaz("KAYIT", [V.ses[r["bas"] * 256:(r["bas"] + r["kare"]) * 256].astype("float32") / 32767 for r in R])
    for y in A.model: m = yukle(y); yaz(y, [uret(m, V, r) for r in R])

if __name__ == "__main__": main()
