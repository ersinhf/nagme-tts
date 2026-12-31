"""Modelin parçalarını küçük ve hızlı denemelerle sınar:  python sina.py"""
import math, torch
from model import *; from kayip import *; from yazi import kodla
torch.manual_seed(0); a = Ayar(); m = TTS(a).eval(); n = sum(p.numel() for p in m.parameters()); print(f"parametre {n:,}; eleştirmenler (yalnız eğitimde) {sum(p.numel() for p in Elestirmen().parameters()):,}"); assert 4.3e6 < n < 4.8e6
# 1) darbe dizisinin perdesi ve gücü doğru mu, bant sınırını aşıyor mu
for f in (120., 225., 410.):
    x = darbe(torch.full((1, 200), f), a.sr, a.adim, a.ust_sinir)[0]; X = torch.fft.rfft(x * torch.hann_window(len(x))).abs(); hz = torch.arange(len(X)) * a.sr / len(x); t = hz[(hz < 1.5 * f)].numel(); tepe = float(hz[X[:t].argmax()])
    assert abs(tepe - f) < 1 and abs(float(x.square().mean()) - 1) < .05 and float(X[hz > .48 * a.sr].max() / X.max()) < 1e-3, (f, tepe, x.square().mean())
# 2) düz süzgeç (kepstrum 0) kaynağı olduğu gibi geçirmeli; sabit kepstrum c0 = ln 2 iki katına çıkarmalı
s = m.suzgec; x = torch.randn(1, 40 * 256); z = torch.zeros(1, (len(x[0]) + 256) // 128 + 1, 80); y = s.suz(x, z, torch.zeros(*z.shape[:2], 16), 512, 128, s.p1); assert (y - x).abs().max() < 1e-4
z[..., 0] = math.log(2); assert (s.suz(x, z, None, 512, 128, s.p1) - 2 * x).abs().max() < 1e-3
# 3) toplu işlemdeki dolgu, bir sesin sonucunu değiştirmemeli (yuvarlama farkı perde fazında birikir, o yüzden pay geniş)
A, B = kodla("Merhaba, nasılsın?")[0], kodla("Bugün hava çok güzel, dışarı çıkalım mı acaba?")[0]; X = torch.zeros(2, len(B), dtype=torch.long); X[0, :len(A)] = torch.tensor(A); X[1] = torch.tensor(B); S = torch.where(X > 0, 5, 0)
def ileri(X, S, T):
    g, k = m.kodla(X); g, km, boy = m.yay(g, S); g, e = m.ezgi_tahmin(g, km); g = m.coz(g, m.kosul(e), km); return m.suzgec(g, m.hertz(e[..., 0]), h[:len(X), :g.shape[1] * 256])
h = torch.randn(2, len(B) * 5 * 256); 
with torch.no_grad(): y1 = ileri(X, S, 0)[0]; y2 = ileri(X[:1, :len(A)], S[:1, :len(A)], 0)[0]
k = len(y2) - 512; assert (y1[:k] - y2[:k]).abs().max() < 5e-3, (y1[:k] - y2[:k]).abs().max()
# 4) aynı sesin kendisiyle farkı sıfır, eğim her parametreye ulaşıyor
t = Tayf(a.sr); x = torch.randn(2, 25600) * .1; b = torch.tensor([25600, 12800]); assert sum(map(float, t(x, x, b))) < 1e-3
print("ses", m.seslendir(A).shape, "hepsi doğru")
