"""Makinenin eğitim hızını ve bellek kullanımını ölçer (hiçbir şey kaydetmez):  python hiz_olc.py --veri /content/oz"""
import argparse, time, torch
from egit import Egitici, Veri, siralama
p = argparse.ArgumentParser(); p.add_argument("--veri", required=True); p.add_argument("--adim", type=int, default=60); p.add_argument("--en-cok", type=int, default=32); p.add_argument("--paket", type=int, default=20); A = p.parse_args()
A.cihaz, A.tohum, A.hiz, A.isinma, A.yarilanma, A.ogretmen, A.ogretmen_in, A.parca, A.gan_oran = "cuda" if torch.cuda.is_available() else "cpu", 1, 3e-4, 1000, 1e5, 3000, 7000, 8192, .7
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = False; V = Veri(A.veri); R = V.bolum("egitim"); P = siralama(R, 1, 0, 9000, A.en_cok); B = [V.topla([R[i] for i in q], A.cihaz) for q in P[:A.paket]]; g = A.cihaz == "cuda"; bekle = torch.cuda.synchronize if g else lambda: None
print(torch.cuda.get_device_name() if g else "işlemci (yalnız deneme)", "| tur başına", len(P), "adım", flush=True); top = {}
for ad, gan in (("tayf", 10**9), ("eleştirmenli", 0)):
    A.gan = gan; e = Egitici(A, V)
    for b in B: e.adimla(b)                                       # ısınma: bütün paket boyları bir kez
    bekle(); t = time.time()
    for i in range(A.adim): e.adimla(B[i % len(B)])
    bekle(); top[ad] = A.adim / (time.time() - t); print(f"HIZ {ad}: {top[ad]:.2f} adım/sn, bellek {torch.cuda.max_memory_allocated() / 2**30 if g else 0:.1f} GB, bf16 {e.bf}", flush=True)
print(f"TAHMIN 100000 adım (8000'i eleştirmensiz): {(8000 / top['tayf'] + 92000 / top['eleştirmenli']) / 3600:.1f} saat", flush=True)
