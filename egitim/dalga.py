"""Ses üreten bölümün ikinci yarısı: kaynak-süzgeç sesini doğal sese çeviren küçük dalga ağı (~1,9 M parametre).

Kaynak-süzgeç yöntemi titreşen kısmı ve hışırtıyı ayrı ayrı üretip toplar; sonuç fazla düzenli, yani robotik duyulur.
Bu ağ iki parçayı ayrı ayrı görür, ses tellerinin o anda çevrimin neresinde olduğunu da bilir. Böylece hışırtıyı ses
telleriyle birlikte açıp kapatabilir, dönemleri birbirinden farklılaştırabilir. Son katmanı sıfırla başlar: eğitimin ilk
adımında çıktı, kaynak-süzgeç sesinin ta kendisidir.
Yapı RefineGAN ve SiFi-GAN'daki fikri izler: perdeli kaynak aşağı örneklenir, yazıdan gelen özellikler yukarı örneklenir.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.parametrize import remove_parametrizations

def ev(a, b, k, d=1, adim=1): return weight_norm(nn.Conv1d(a, b, k, adim, padding=d * (k - 1) // 2 if adim == 1 else (k - adim + 1) // 2, dilation=d))

class Yilan(nn.Module):
    """Snake: x + sin²(ax)/a. Dönemli sesleri kolay öğrenir."""
    def __init__(s, k): super().__init__(); s.a = nn.Parameter(torch.zeros(1, k, 1))
    def forward(s, x): a = s.a.exp(); return x + torch.sin(a * x).square() / a

class Artik(nn.Module):
    def __init__(s, k, c, d): super().__init__(); s.y1, s.y2 = Yilan(k), Yilan(k); s.c1, s.c2 = ev(k, k, c, d), ev(k, k, c)
    def forward(s, x): return x + s.c2(s.y2(s.c1(s.y1(x))))

class Kare(nn.Module):
    """Kare hızında çalışan geniş görüşlü blok (ConvNeXt)."""
    def __init__(s, k): super().__init__(); s.d = nn.Conv1d(k, k, 7, padding=3, groups=k); s.n = nn.LayerNorm(k); s.a, s.k = nn.Linear(k, 3 * k), nn.Linear(3 * k, k); s.g = nn.Parameter(torch.full((k,), .1))
    def forward(s, x): return x + (s.g * s.k(F.gelu(s.a(s.n(s.d(x).transpose(1, 2)))))).transpose(1, 2)

class DalgaAgi(nn.Module):
    KAT = (4, 8, 8)                                                # 24 kHz -> 6 kHz -> 750 Hz -> kare
    def __init__(s, giris, taban=32, artik=((1, 3, 9), (1, 3, 9), (1, 3, 9))):
        super().__init__(); assert math.prod(s.KAT) == 256; k = [taban, taban * 2, taban * 4]; s.kare_gir = nn.Conv1d(giris + 2, giris, 1); s.kare = nn.Sequential(*[Kare(giris) for _ in range(3)])
        s.gir = ev(6, k[0], 7); s.in1, s.in2 = ev(k[0], k[1], 2 * s.KAT[0] + 1, adim=s.KAT[0]), ev(k[1], k[2], 2 * s.KAT[1] + 1, adim=s.KAT[1]); s.yi = nn.ModuleList(Yilan(q) for q in k[:2])
        s.cik = nn.ModuleList((ev(giris, k[2], 7), ev(k[2], k[1], 7), ev(k[1], k[0], 7)))
        s.artik = nn.ModuleList(nn.Sequential(*[Artik(q, 7, d) for d in a]) for q, a in zip(k[::-1], artik)); s.ys, s.son = Yilan(k[0]), nn.Conv1d(k[0], 1, 7, padding=3)
        nn.init.zeros_(s.son.weight); nn.init.zeros_(s.son.bias)
    def forward(s, g, perde, ton, hisirti, aci):
        """g [B, T, K], perde [B, T] log ölçekte, ton / hisirti / aci [B, T * 256] -> ses [B, T * 256]."""
        p = perde[:, None].to(g.dtype); x = s.kare(s.kare_gir(torch.cat((g.transpose(1, 2), p, p.square()), 1)))
        # ağ gürlükten arındırılmış sesle çalışır, katkısı o anki gürlükle çarpılır: duraklarda kendiliğinden susar
        O = (F.avg_pool1d((ton.square() + hisirti.square())[:, None], 513, 1, 256, count_include_pad=False)[:, 0] + 1e-9).sqrt()
        c, z = aci.cos(), aci.sin(); h = hisirti / O               # hışırtının ses telleriyle açılıp kapanan hali hazır verilir: ağ çarpmayı zor öğrenir
        e0 = s.gir(torch.stack((ton / O, h, h * c, h * z, c * .5, z * .5), 1).to(g.dtype)); e1 = s.in1(s.yi[0](e0)); e2 = s.in2(s.yi[1](e1))
        for kat, y, a, e in zip(s.KAT[::-1], s.cik, s.artik, (e2, e1, e0)): x = a(y(F.interpolate(x, scale_factor=float(kat), mode="linear", align_corners=False)) + e)
        return ton + hisirti + s.son(s.ys(x))[:, 0].float() * O
    def sadelestir(s):
        """weight_norm'u kaldırır (kullanımda gereksiz)."""
        for m in s.modules():
            if hasattr(m, "parametrizations"): remove_parametrizations(m, "weight")
        return s
