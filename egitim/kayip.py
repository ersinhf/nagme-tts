"""Üretilen sesi gerçeğiyle karşılaştıran ölçüler ve yalnız eğitimde kullanılan 'eleştirmen' ağlar."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

def ort(x, m): return (x * m).sum() / m.sum().clamp_min(1)

def genlik(x, fft, adim, pencere):
    X = torch.view_as_real(torch.stft(x.float(), fft, adim, window=pencere, center=True, pad_mode="constant", return_complex=True))
    return X.square().sum(-1).add(1e-9).sqrt()

def mel_suzgeci(sr, fft, n):
    m = lambda f: 2595 * math.log10(1 + f / 700); u = 700 * (10 ** (torch.linspace(m(20), m(sr / 2), n + 2, dtype=torch.float64) / 2595) - 1); f = torch.linspace(0, sr / 2, fft // 2 + 1, dtype=torch.float64)
    w = torch.minimum((f[None] - u[:-2, None]) / (u[1:-1] - u[:-2])[:, None], (u[2:, None] - f[None]) / (u[2:] - u[1:-1])[:, None]).clamp_min(0)
    return (w * (2 / (u[2:] - u[:-2]))[:, None]).float()

class Tayf(nn.Module):
    """Üç çözünürlükte genlik farkı + log-mel farkı. Dolgu kareleri sayılmaz."""
    COZ = ((512, 128), (1024, 256), (2048, 512))
    def __init__(s, sr, n_mel=80):
        super().__init__(); s.register_buffer("mel_s", mel_suzgeci(sr, 1024, n_mel), persistent=False)
        for fft, _ in s.COZ: s.register_buffer(f"p{fft}", torch.hann_window(fft), persistent=False)
    def mel(s, x): return torch.log((s.mel_s @ genlik(x, 1024, 256, s.p1024)).clamp_min(1e-5))
    def forward(s, y, x, boy):
        top = 0.0
        for fft, adim in s.COZ:
            w = getattr(s, f"p{fft}"); a, b = genlik(y, fft, adim, w), genlik(x, fft, adim, w); m = (torch.arange(a.shape[-1], device=a.device)[None] * adim < boy[:, None]).float()[:, None]
            log = ((a.clamp_min(1e-5).log() - b.clamp_min(1e-5).log()).abs() * m).sum() / (m.sum() * a.shape[1])
            top = top + log + ((((a - b).square() * m).sum((1, 2)) + 1e-9).sqrt() / (b.square() * m).sum((1, 2)).sqrt().clamp_min(1)).mean()
        a, b = s.mel(y), s.mel(x); m = (torch.arange(a.shape[-1], device=a.device)[None] * 256 < boy[:, None]).float()[:, None]
        return top / len(s.COZ), ((a - b).abs() * m).sum() / (m.sum() * a.shape[1])

class Zarf(nn.Module):
    """Tiz bantların gürlüğü ses telleriyle birlikte ne kadar dalgalanıyor? Öteki ölçüler ve eleştirmenler bunu görmüyor.

    Bant zarfı çok kısa pencereyle çıkarılır ve ses tellerinin açısına kilitlenir. Hışırtı rastgele olduğundan anlık değerler
    değil, sesli kısımların ortalaması karşılaştırılır. Dalgalanmanın yalnız derinliğine bakılır, çevrimin neresinde olduğuna değil."""
    def __init__(s, sr, bant=((2000, 4000), (4000, 8000), (8000, 11500)), pen=64, adim=16, n=64):
        super().__init__(); f = torch.arange(pen // 2 + 1) * sr / pen; s.pen, s.adim, s.n = pen, adim, n
        for ad, v in (("b", torch.stack([((f >= a) & (f < b)).float() for a, b in bant])), ("w1", torch.hann_window(pen)), ("w2", torch.hann_window(n)[None, None])): s.register_buffer(ad, v, persistent=False)
    def derinlik(s, x, aci):
        """[B, N] -> dalgalanma derinliği [B, bant, 2 (temel ve ikinci kat), zaman] ve bant gürlüğü [B, bant, zaman]."""
        z = (s.b @ genlik(x, s.pen, s.adim, s.w1).square()).clamp_min(1e-9).sqrt()[..., :-1]; B, K, T = z.shape; w = aci[:, ::s.adim][:, None, None] * torch.tensor([1.0, 2.0], device=x.device)[None, None, :, None]; z4 = z[:, :, None]
        top = lambda q: F.conv1d(q.reshape(-1, 1, T), s.w2, stride=s.n // 4).view(*q.shape[:-1], -1)
        a0 = top(z); return 2 * (top(z4 * w.cos()).square() + top(z4 * w.sin()).square() + 1e-12).sqrt() / (a0[:, :, None] + 1e-4 * s.n), a0
    def forward(s, y, x, aci, sesli):
        """aci: ses tellerinin açısı [B, N]; sesli: [B, N] içinde 0-1."""
        (a, _), (b, b0) = s.derinlik(y, aci), s.derinlik(x, aci); g = F.conv1d(sesli[:, None, ::s.adim], s.w2, stride=s.n // 4) / s.w2.sum(); g = (g > .95) * b0 / (b0 + .1 * b0.amax(-1, keepdim=True) + 1e-6); n = g.sum(-1, keepdim=True)
        o = lambda q: (q * g[:, :, None]).sum(-1) / n.clamp_min(1e-3); m = (n > 3).float(); return ((o(a) - o(b)).abs() * m).sum() / (2 * m.sum()).clamp_min(1)

class DonemE(nn.Module):
    """Sesi belli bir döneme göre katlayıp düzenliliğine bakar (HiFi-GAN'daki fikir)."""
    def __init__(s, p, k=(1, 32, 96, 192, 384)):
        super().__init__(); s.p = p; s.k = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(k, k[1:])); s.son = weight_norm(nn.Conv2d(k[-1], 1, (3, 1), padding=(1, 0)))
    def forward(s, x):
        x = F.pad(x, (0, -x.shape[-1] % s.p)); x = x.reshape(len(x), 1, -1, s.p); o = []
        for k in s.k: x = F.leaky_relu(k(x), .1); o.append(x)
        return s.son(x).float(), o

class TayfE(nn.Module):
    """Tayfın kendisine bakar (UnivNet'teki fikir)."""
    def __init__(s, fft, adim, c=32):
        super().__init__(); s.fft, s.adim = fft, adim; s.register_buffer("w", torch.hann_window(fft), persistent=False)
        s.k = nn.ModuleList(weight_norm(nn.Conv2d(a, c, (3, g), stride=(1, d), padding=(1, g // 2))) for a, g, d in ((1, 9, 1), (c, 9, 2), (c, 9, 2), (c, 9, 2), (c, 3, 1))); s.son = weight_norm(nn.Conv2d(c, 1, 3, padding=1))
    def forward(s, x):
        with torch.autocast(x.device.type, enabled=False): x = genlik(x, s.fft, s.adim, s.w).transpose(1, 2)[:, None]
        o = []
        for k in s.k: x = F.leaky_relu(k(x), .1); o.append(x)
        return s.son(x).float(), o

class Elestirmen(nn.Module):
    def __init__(s): super().__init__(); s.ag = nn.ModuleList([DonemE(p) for p in (2, 3, 5, 7, 11)] + [TayfE(f, a) for f, a in Tayf.COZ])
    def forward(s, x): return [a(x) for a in s.ag]

def elestirmen_kaybi(gercek, sahte): return sum((g - 1).square().mean() + s.square().mean() for (g, _), (s, _) in zip(gercek, sahte)) / len(gercek)
def uretici_kaybi(gercek, sahte, ozellik=30.0):
    kandir = sum((s - 1).square().mean() for s, _ in sahte) / len(sahte); c = [F.l1_loss(b.float(), a.detach().float()) for (_, A), (_, B) in zip(gercek, sahte) for a, b in zip(A, B)]
    return kandir + ozellik * sum(c) / len(c)
