"""Küçük Türkçe TTS modeli (~4,5 M parametre), sıfırdan eğitilir.

simgeler -> kodlayıcı -> her simge kaç kare sürecek -> kareler -> perde, seslilik, enerji -> süzgeç ayarları -> ses

Dalga biçimini sinir ağı çizmez. Ses telleri gibi titreşen bir darbe dizisi ile bir hışırtı üretilir; ağ yalnızca bu
ikisini her an nasıl süzeceğini söyler (kaynak-süzgeç yöntemi). Bu boyutta temiz ses elde etmenin yolu budur.
Tasarım tiny-voca'yı (Apache-2.0), o da FastSpeech 2 ve DDSP'yi izler; kod burada yeniden yazılmıştır.
Biçimler: gizli [B, T, K], kare özellikleri [B, T], ses [B, N]. i. karenin ortası i * adım örneğindedir.
"""
import math
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch.nn import functional as F
from dalga import DalgaAgi
from yazi import ILK_BIRIM, SIMGE

@dataclass
class Ayar:
    simge: int = len(SIMGE); sr: int = 24000; adim: int = 256
    kanal: int = 192; bas: int = 4; ara: int = 640; cekirdek: int = 7; tahminci: int = 128; seyreltme: float = 0.1
    kodlayici: int = 4; ezgi: int = 2; akustik: int = 5            # katman sayıları
    ton_fft: int = 512; ton_adim: int = 128; ton_nedensel: int = 80; ton_ters: int = 16   # sesli kol
    his_fft: int = 256; his_adim: int = 64; his_boy: int = 32                            # hışırtı kolu
    perde_ref: float = 225.0; perde_alt: float = 90.0; perde_ust: float = 500.0; ust_sinir: float = 0.47
    dalga: int = 0                                                 # dalga ağının taban kanal sayısı (dalga.py); 0: yok
    titreme: float = 0.0                                           # perdeye katılan doğal düzensizlik (0.01: yaklaşık %1)
    sure_carpani: float = 1.0                                      # eğitim sonunda doğrulama setinde ölçülür
    ritim: float = 1.0                                             # harf sürelerindeki farkların katı. Süre tahmini ortalamaya çekilir (yayılım %20 düşük çıkar); 1.25 kayıttaki yayılımı geri verir
    ritim_kisa: float = 1.0                                        # ortalamadan kısa harfler için ayrı kat: fazla kısalırsa yutulurlar
    sure_ort: tuple = ()                                           # her simgenin eğitim verisindeki ortalama log(1 + kare) süresi; ritim bunun çevresinde açar

def maske(boy, n): return torch.arange(n, device=boy.device)[None] < boy[:, None]

class Blok(nn.Module):
    """Dönen konumlu (RoPE) dikkat + evrişimli ileri besleme."""
    def __init__(s, a):
        super().__init__(); K = a.kanal; s.bas, s.p = a.bas, a.seyreltme
        s.n1, s.n2 = nn.LayerNorm(K), nn.LayerNorm(K); s.skd = nn.Linear(K, 3 * K); s.cik = nn.Linear(K, K)
        s.yerel = nn.Conv1d(K, K, a.cekirdek, padding=a.cekirdek // 2, groups=K); s.ac, s.kapa = nn.Linear(K, a.ara), nn.Linear(a.ara, K); s.at = nn.Dropout(a.seyreltme)
    def forward(s, x, m, don):
        B, T, K = x.shape; q, k, v = s.skd(s.n1(x)).view(B, T, 3, s.bas, K // s.bas).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(cevir(q, don), cevir(k, don), v, attn_mask=m[:, None, None], dropout_p=s.p if s.training else 0.0)
        e = m[..., None]; x = (x + s.at(s.cik(y.transpose(1, 2).reshape(B, T, K)))) * e
        y = s.yerel((s.n2(x) * e).transpose(1, 2)).transpose(1, 2)
        return (x + s.at(s.kapa(s.at(F.gelu(s.ac(y)))))) * e

def cevir(x, don):
    c, z = don[0].to(x.dtype), don[1].to(x.dtype); a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * c - b * z, a * z + b * c), -1).flatten(-2)

class Yigin(nn.Module):
    def __init__(s, a, n): super().__init__(); s.blok = nn.ModuleList(Blok(a) for _ in range(n)); s.n = nn.LayerNorm(a.kanal); s.en = a.kanal // a.bas
    def forward(s, x, m):
        w = 1e4 ** (-torch.arange(0, s.en, 2, device=x.device, dtype=torch.float32) / s.en); t = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None] * w
        for b in s.blok: x = b(x, m, (t.cos(), t.sin()))
        return s.n(x) * m[..., None]

class Tahminci(nn.Module):
    def __init__(s, a, cikis):
        super().__init__(); P = a.tahminci; s.c1, s.c2 = nn.Conv1d(a.kanal, P, 3, padding=1), nn.Conv1d(P, P, 3, padding=1)
        s.n1, s.n2, s.at, s.son = nn.LayerNorm(P), nn.LayerNorm(P), nn.Dropout(a.seyreltme), nn.Linear(P, cikis)
    def forward(s, x, m):
        e = m[..., None]
        for c, n in ((s.c1, s.n1), (s.c2, s.n2)): x = s.at(n(F.gelu(c((x * e).transpose(1, 2)).transpose(1, 2))))
        return s.son(x) * e

def aci_izi(f0, sr, adim, faz=None):
    """Ses tellerinin açısı (0..2 pi) ve anlık perde, [B, T * adim], çift duyarlıklı."""
    T = f0.shape[1]; l = torch.log(f0.double().clamp_min(1)); l = torch.cat((l, l[:, -1:]), 1)
    t = torch.arange(T * adim, device=f0.device, dtype=torch.float64) / adim; i = t.long(); w = t - i
    f = torch.exp(l[:, i] * (1 - w) + l[:, i + 1] * w); x = 2 * math.pi * torch.cumsum(f / sr, 1)
    if faz is not None: x = x + faz.double()[:, None]
    return torch.remainder(x, 2 * math.pi), f

def darbe(x, f, sr, sinir):
    """Açısı x, anlık perdesi f olan, birim güçlü ve bant sınırlı darbe dizisi [B, N].

    sinir * sr altındaki bütün harmoniklerin toplamı kapalı formülle bulunur: sin((K + 1/2)x) / (2 sin(x/2)) - 1/2.
    Perde kayarken en üst harmonik yavaşça girip çıkar, böylece ses çıtlamaz."""
    K = (sinir * sr / f).clamp_min(1); k = K.floor(); p = 2 * torch.sin(x / 2); sifir = p.abs() < 1e-7
    y = torch.where(sifir, k, torch.sin((k + 0.5) * x) / torch.where(sifir, torch.ones_like(p), p) - 0.5) + (K - k) * torch.cos((k + 1) * x)
    return (y * torch.sqrt(2 / K)).float()

class KaynakSuzgec(nn.Module):
    """Her kare için iki süzgeç: darbeye karmaşık kepstrum, hışırtıya en küçük fazlı kepstrum."""
    def __init__(s, a):
        super().__init__(); s.a = a; s.nt, s.nh = a.adim // a.ton_adim, a.adim // a.his_adim
        s.ton = nn.Linear(a.kanal, a.ton_nedensel + a.ton_ters + s.nt); s.his = nn.Linear(a.kanal, a.his_boy + s.nh)
        for d, duzey in ((s.ton, -1.5), (s.his, -2.5)): nn.init.zeros_(d.weight); nn.init.zeros_(d.bias); d.bias.data[0] = duzey   # sessiz ve düz başla
        def olcek(n, ilk): z = 1 / (1 + torch.arange(ilk, ilk + n, dtype=torch.float32) / 4); return torch.cat((torch.tensor([2.0]), z[1:])) if ilk == 0 else z
        for ad, d in (("o1", olcek(a.ton_nedensel, 0)), ("o2", olcek(a.ton_ters, 1)), ("o3", olcek(a.his_boy, 0)), ("p1", torch.hann_window(a.ton_fft)), ("p2", torch.hann_window(a.his_fft))):
            s.register_buffer(ad, d, persistent=False)
    @staticmethod
    def ara_kare(x, n, adet):
        """[B, T, C] zarfını kareler arasında doğrusal ara değerle n kat sıklaştırır; adet kadar alt kare döndürür."""
        T = x.shape[1]; j = torch.arange(adet, device=x.device); i = (j // n).clamp(max=T - 1); w = ((j % n).to(x.dtype) / n)[None, :, None]
        return x[:, i] * (1 - w) + x[:, (i + 1).clamp(max=T - 1)] * w
    @staticmethod
    def suz(kaynak, ileri, geri, fft, adim, pencere):
        """Kaynağı, kepstrumu verilen ve zamanla değişen süzgeçten geçirir (STFT alanında çarpma)."""
        N = kaynak.shape[1]; k = F.pad(ileri, (0, fft - ileri.shape[-1]))
        if geri is not None: k = k + F.pad(geri.flip(-1), (fft - geri.shape[-1], 0))
        H = torch.fft.rfft(k, dim=-1); H = torch.polar(torch.exp(H.real.clamp(-14, 6)), H.imag)
        X = torch.stft(F.pad(kaynak, (0, fft // 2)), fft, adim, window=pencere, center=True, pad_mode="constant", return_complex=True)
        return torch.istft(X * H.transpose(1, 2), fft, adim, window=pencere, center=True, length=N + fft // 2)[:, :N]
    def forward(s, g, f0, hisirti, faz=None): return sum(s.parcala(g, f0, hisirti, faz)[:2])
    def parcala(s, g, f0, hisirti, faz=None):
        """Titreşen kısım, hışırtı ve ses tellerinin açısı; üçü de [B, N]."""
        a = s.a; T = g.shape[1]; N = T * a.adim
        with torch.autocast(g.device.type, enabled=False):
            g = g.float(); t, h = s.ton(g), s.his(g); q = a.ton_nedensel
            def kol(x, kazanc, n, olc, fft, adim):
                M = (N + fft // 2) // adim + 1; y = s.ara_kare(x, n, M) * olc; k = kazanc.flatten(1)[:, torch.arange(M, device=g.device).clamp(max=T * n - 1)]
                return torch.cat((y[..., :1] + k[..., None], y[..., 1:]), -1)
            ileri = kol(t[..., :q], t[..., q + a.ton_ters:], s.nt, s.o1, a.ton_fft, a.ton_adim); geri = s.ara_kare(t[..., q:q + a.ton_ters], s.nt, ileri.shape[1]) * s.o2
            aci, f = aci_izi(f0.float(), a.sr, a.adim, faz); ses = s.suz(darbe(aci, f, a.sr, a.ust_sinir), ileri, geri, a.ton_fft, a.ton_adim, s.p1)
            return ses, s.suz(hisirti, kol(h[..., :a.his_boy], h[..., a.his_boy:], s.nh, s.o3, a.his_fft, a.his_adim), None, a.his_fft, a.his_adim, s.p2), aci.float()

class TTS(nn.Module):
    def __init__(s, a=None):
        super().__init__(); s.a = a = a or Ayar(); K = a.kanal
        s.gom = nn.Embedding(a.simge, K, padding_idx=0); s.kodlayici = Yigin(a, a.kodlayici)
        s.sure = Tahminci(a, 2)                                    # log(1 + kare) ve durak simgeleri için "durak var mı"
        s.kare_yeri = nn.Linear(3, K); s.ezgi = Yigin(a, a.ezgi); s.ezgi_cik = nn.Linear(K, 3); s.ezgi_gir = nn.Linear(3, K)   # log perde, sesli mi, enerji
        s.akustik = Yigin(a, a.akustik); s.suzgec = KaynakSuzgec(a)
        s.dalga = DalgaAgi(K, a.dalga) if a.dalga else None
    def kodla(s, simge): m = simge > 0; return s.kodlayici(s.gom(simge) * m[..., None], m), m
    def yay(s, g, sure):
        """Simgeleri sürdükleri kare kadar tekrarlar; her kareye simge içindeki yerini de ekler."""
        boy = sure.sum(1); T = int(boy.max()); u = sure.cumsum(1); k = torch.arange(T, device=g.device)[None].expand(len(g), -1).contiguous()
        i = torch.searchsorted(u, k, right=True).clamp(max=sure.shape[1] - 1); n = sure.gather(1, i).clamp_min(1); r = (k - (u.gather(1, i) - sure.gather(1, i)) + 0.5) / n
        m = maske(boy, T); y = s.kare_yeri(torch.stack((r, 1 - r, torch.log1p(n.float()) / 4), -1).to(g.dtype))
        return (g.gather(1, i[..., None].expand(-1, -1, g.shape[-1])) + y) * m[..., None], m, boy
    def ezgi_tahmin(s, kare, m): g = s.ezgi(kare, m); return g, s.ezgi_cik(g).float() * m[..., None]
    @staticmethod
    def kosul(e): return torch.stack((e[..., 0].clamp(-1.2, 1.2), (e[..., 1] > 0).to(e.dtype), e[..., 2].clamp(-4, 3)), -1)
    def coz(s, g, kosul, m): return s.akustik((g + s.ezgi_gir(kosul.to(g.dtype))) * m[..., None], m)
    def hertz(s, l): a = s.a; return (a.perde_ref * torch.exp(l.float())).clamp(a.perde_alt, a.perde_ust)
    def sure_tahmin(s, g, m, simge, hiz=1.0):
        c = s.sure(g, m).float(); n = torch.round(s.ritimle(torch.expm1(c[..., 0].clamp(0, 6)), c[..., 0], simge) * s.a.sure_carpani / hiz).long().clamp_min(1)
        return torch.where((simge >= ILK_BIRIM) | (c[..., 1] > 0), n, 0) * m
    def ritimle(s, n, c, simge):
        """Uzun harfi biraz daha uzatır, istenirse kısayı da kısaltır; cümlenin toplam süresi ve duraklar değişmez."""
        if s.a.ritim == 1 or not s.a.sure_ort: return n
        h = simge >= ILK_BIRIM; o = torch.tensor(s.a.sure_ort, device=n.device)[simge]; f = (c - o) * h; b = f.sum(1, keepdim=True) / h.sum(1, keepdim=True).clamp_min(1)
        y = torch.expm1((o + b + (f - b) * torch.where(f > b, s.a.ritim, s.a.ritim_kisa)).clamp(0, 6)); return torch.where(h, y * (n * h).sum(1, keepdim=True) / (y * h).sum(1, keepdim=True).clamp_min(1e-3), n)
    def ses_uret(s, g, l, hisirti, faz=None):
        """Akustik özellikler ve log perde -> ses [B, N]."""
        f0 = s.titret(s.hertz(l), hisirti)
        if s.dalga is None: return s.suzgec(g, f0, hisirti, faz)
        return s.dalga(g, torch.log(f0 / s.a.perde_ref), *s.suzgec.parcala(g, f0, hisirti, faz))
    def titret(s, f0, hisirti):
        """Gerçek ses telleri hiçbir dönemi öncekiyle aynı uzunlukta kapatmaz. Rastgelelik hışırtıdan alınır: aynı tohum aynı sesi verir."""
        if not s.a.titreme: return f0
        n = hisirti.view(*f0.shape, s.a.adim).mean(-1) * math.sqrt(s.a.adim); return f0 * torch.exp(s.a.titreme * n.clamp(-2.5, 2.5))
    @torch.inference_mode()
    def seslendir(s, simge, hiz=1.0, perde=0.0, ezgi=1.0, tohum=0):
        """simge: numara listesi. perde: yarım ses cinsinden kaydırma. ezgi: 1'den büyükse tonlama abartılır. Ses [N]."""
        x = torch.tensor([simge], device=s.gom.weight.device); g, m = s.kodla(x); k, km, _ = s.yay(g, s.sure_tahmin(g, m, x, hiz)); g, e = s.ezgi_tahmin(k, km); l = e[..., 0]
        v = e[..., 1] > 0; o = (l * v).sum() / v.sum().clamp_min(1); l = o + (l - o) * ezgi; g = s.coz(g, s.kosul(torch.stack((l, e[..., 1], e[..., 2]), -1)), km)
        his = torch.randn(1, km.shape[1] * s.a.adim, generator=torch.Generator().manual_seed(tohum)).to(g.device)
        return s.ses_uret(g, l + perde * math.log(2) / 12, his)[0]

def kaydet(model, yol, **ek): torch.save({"ayar": asdict(model.a), "simge": SIMGE, "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, **ek}, yol)
def yukle(yol, cihaz="cpu"):
    d = torch.load(yol, map_location="cpu", weights_only=True); assert d["simge"] == SIMGE, "model başka bir simge tablosuyla eğitilmiş"
    m = TTS(Ayar(**d["ayar"])); m.load_state_dict(d["model"]); return m.eval().to(cihaz)
