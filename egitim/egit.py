"""Eğitim döngüsü.  python egit.py --veri <hazirla.py çıktısı> --cikti <klasör> --adim 100000

Yarıda kalırsa aynı komut kaldığı yerden sürer. Çıktı klasörü:
  son_a.pt, son_b.pt   tam kayıt (sırayla üstüne yazılır; biri bozulursa öteki sağlamdır)
  model_<adım>.pt      yalnız model (~18 MB), belli aralıklarla
  ornek/<adım>/*.wav   her aralıkta aynı test cümleleri
  gunluk.jsonl         ölçüler          DUR   bu dosya oluşturulursa kaydedip durur
"""
import argparse, collections, contextlib, json, math, os, random, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf, torch
from torch import nn
from torch.nn import functional as F
from kayip import Elestirmen, Tayf, elestirmen_kaybi, ort, uretici_kaybi
from model import TTS, Ayar, kaydet
from yazi import ILK_BIRIM, cumleler, kodla
AGIRLIK = dict(sure=1.0, durak=1.0, perde=2.0, perde_yayilim=2.0, seslilik=1.0, enerji=1.0, mel_yan=2.0, tayf=2.0, mel=10.0)
TEST = ["Merhaba, ben sıfırdan eğitilmiş küçük bir Türkçe ses modeliyim.", "Cumartesi sabahı erkenden kalktım, cam kenarına oturup yağmuru izledim.", "Yarın akşam bize geliyor musun?",
        "Dağın eteğindeki ağaçların gölgesinde öğle uykusuna daldı.", "Toplantı 14.30'da başlayacak, bilet fiyatı 1.250 TL.", "Bunu nasıl yaparsın!", "Şu köşe yaz köşesi, şu köşe kış köşesi, ortada su şişesi.", "Evet."]

class Veri:
    def __init__(s, k):
        d = json.load(open(f"{k}/dizin.json", encoding="utf-8")); s.ozet, s.meta = d["ozet"], d; s.ses = np.load(f"{k}/ses.npy"); s.pro = np.load(f"{k}/pro.npy"); s.R = d["sesler"]
    def bolum(s, ad): return [r for r in s.R if r["bolum"] == ad]
    def topla(s, R, cihaz):
        """Farklı uzunluktaki sesleri tek pakette birleştirir."""
        B = len(R); n = max(len(r["simge"]) for r in R); T = max(r["kare"] for r in R)
        X = torch.zeros(B, n, dtype=torch.long); S = torch.zeros(B, n, dtype=torch.long); W = torch.zeros(B, T * 256); P = torch.zeros(B, T, 4)
        for i, r in enumerate(R):
            k, b, t = len(r["simge"]), r["bas"], r["kare"]; X[i, :k] = torch.tensor(r["simge"]); S[i, :k] = torch.tensor(r["sure"])
            W[i, :t * 256] = torch.from_numpy(s.ses[b * 256:(b + t) * 256].astype("float32") / 32767); p = torch.from_numpy(s.pro[b:b + t]); P[i, :t] = p; P[i, t:, 0] = p[-1, 0]
        q = [X, S, W, P, torch.tensor([r["kare"] for r in R])]
        if cihaz != "cpu": q = [z.pin_memory().to(cihaz, non_blocking=True) for z in q]
        return dict(zip(("simge", "sure", "ses", "pro", "boy"), q))

def siralama(R, tohum, tur, kare, en_cok):
    """Bir turun paketleri: her ses tam bir kez, benzer uzunluktakiler bir arada. Yalnız (tohum, tur)'a bağlı olduğundan kaldığı yerden sürebilir."""
    g = random.Random(tohum * 100003 + tur); I = list(range(len(R))); g.shuffle(I); P = []
    for h in range(0, len(I), 256):
        c = []
        for i in sorted(I[h:h + 256], key=lambda i: R[i]["kare"]):
            if c and (len(c) == en_cok or (len(c) + 1) * R[i]["kare"] > kare): P.append(c); c = []
            c.append(i)
        P.append(c)
    g.shuffle(P); return P

class Sistem(nn.Module):
    def __init__(s, a): super().__init__(); s.m = TTS(a); s.mel_yan = nn.Linear(a.kanal, 80); s.tayf = Tayf(a.sr)   # mel_yan yalnız eğitimde
    def forward(s, b, ogretmen, faz=True):
        """ogretmen: akustik bölüme gerçek perde/enerji verilme olasılığı; kalanına modelin kendi tahmini verilir (kullanımdaki gibi)."""
        m, x = s.m, b["simge"]; g, xm = m.kodla(x); c = m.sure(g, xm).float(); var = b["sure"] > 0; dur = xm & (x < ILK_BIRIM); K = {}
        K["sure"] = ort((c[..., 0] - torch.log1p(b["sure"].float())).square(), xm & var); K["durak"] = ort(F.binary_cross_entropy_with_logits(c[..., 1], var.float(), reduction="none"), dur)
        k, km, boy = m.yay(g, b["sure"]); g2, e = m.ezgi_tahmin(k, km); h = b["pro"]; guven = h[..., 2]; hedef = h[..., [0, 1, 3]]
        K["perde"] = ort((e[..., 0] - h[..., 0]).abs(), km * (.1 + .9 * guven)); se = km * h[..., 1] * guven; cok = (se.sum(1) >= 10).float()
        def sapma(z): n = se.sum(1).clamp_min(1); o = (z * se).sum(1) / n; return (((z - o[:, None]).square() * se).sum(1) / n + 1e-8).sqrt()
        s1, s2 = sapma(e[..., 0]), sapma(h[..., 0]); K["perde_yayilim"] = ort((s1 - s2).abs(), cok)      # yalnız hata küçültülürse tonlama düzleşir
        K["seslilik"] = ort(F.binary_cross_entropy_with_logits(e[..., 1], h[..., 1], reduction="none"), km); K["enerji"] = ort((e[..., 2] - h[..., 3]).abs(), km)
        z = torch.rand(len(x), 1, 1, device=x.device) < ogretmen; g3 = m.coz(g2, torch.where(z, hedef, m.kosul(e.detach())), km); N = boy * m.a.adim
        mel = s.tayf.mel(b["ses"])[..., :km.shape[1]].transpose(1, 2); K["mel_yan"] = ort((s.mel_yan(g3).float() * 5 - 5 - mel).abs().mean(-1) / 5, km)
        his = torch.randn_like(b["ses"]) if faz else torch.randn(b["ses"].shape, generator=torch.Generator().manual_seed(1)).to(x.device)
        y = m.suzgec(g3, m.hertz(h[..., 0]), his, 2 * math.pi * torch.rand(len(x), device=x.device) if faz else None) * (torch.arange(b["ses"].shape[1], device=x.device)[None] < N[:, None])
        with torch.no_grad():
            t = m.sure_tahmin(g, xm, x); O = dict(perde_hata=12 / math.log(2) * ort((e[..., 0] - h[..., 0]).abs(), se), perde_genislik=ort(s1 / s2.clamp_min(1e-3), cok), seslilik_dogru=ort(((e[..., 1] > 0) == (h[..., 1] > .5)).float(), km),
                 durak_dogru=ort(((c[..., 1] > 0) == var).float(), dur), sure_oran=t.sum() / boy.sum(), sure_hata=((t.sum(1) - boy).abs() / boy).mean())
        return y, N, K, O

def kirp(y, x, N, n, adet):
    """Üretilen ve gerçek sesten aynı yerlerden rastgele parçalar."""
    n = min(n, int(N.min())); i = (torch.rand(len(N), adet, device=y.device) * (N[:, None] - n + 1)).long()[..., None] + torch.arange(n, device=y.device); i = i.flatten(1)
    return y.gather(1, i).view(-1, n), x.gather(1, i).view(-1, n)

class Egitici:
    def __init__(s, A, veri):
        s.A, s.c = A, A.cihaz; a = Ayar(perde_ref=veri.meta["perde_ref"]); torch.manual_seed(A.tohum); s.S, s.E = Sistem(a).to(s.c), Elestirmen().to(s.c); s.adim = 0; s.kotu = 0
        kw = dict(lr=A.hiz, betas=(.8, .99), fused=s.c == "cuda"); s.o1 = torch.optim.AdamW(s.S.parameters(), weight_decay=.01, **kw); s.o2 = torch.optim.AdamW(s.E.parameters(), weight_decay=0, **kw)
        s.yum = {k: v.detach().clone() for k, v in s.S.m.state_dict().items()}              # ağırlıkların yumuşatılmış ortalaması: örnekler ve son model bundan
        s.bf = s.c == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    def oto(s): return torch.autocast("cuda", torch.bfloat16) if s.bf else contextlib.nullcontext()
    def durum(s, veri): return {"adim": s.adim, "veri": veri.ozet, "S": s.S.state_dict(), "E": s.E.state_dict(), "o1": s.o1.state_dict(), "o2": s.o2.state_dict(), "yum": s.yum}
    def ac(s, d): s.S.load_state_dict(d["S"]); s.E.load_state_dict(d["E"]); s.o1.load_state_dict(d["o1"]); s.o2.load_state_dict(d["o2"]); s.yum = {k: v.to(s.c) for k, v in d["yum"].items()}; s.adim = d["adim"]
    def adimla(s, b):
        A, i = s.A, s.adim; torch.manual_seed(A.tohum + i)                                  # kaldığı yerden süren eğitim aynı rastgeleliği görür
        lr = A.hiz * min(1, (i + 1) / A.isinma) * .5 ** (i / A.yarilanma)
        for o in (s.o1, s.o2):
            for g in o.param_groups: g["lr"] = lr
        ogr = 1.0 if i < A.ogretmen else max(0.0, 1 - (i - A.ogretmen) / A.ogretmen_in)
        with s.oto(): y, N, K, O = s.S(b, ogr)
        w = y.detach().requires_grad_(); K["tayf"], K["mel"] = s.S.tayf(w, b["ses"], N); eg = torch.autograd.grad(AGIRLIK["tayf"] * K["tayf"] + AGIRLIK["mel"] * K["mel"], w)[0]
        if i >= A.gan:
            f, r = kirp(w, b["ses"], N, A.parca, 2)
            with s.oto(): ke = elestirmen_kaybi(s.E(r), s.E(f.detach()))
            s.o2.zero_grad(set_to_none=True); ke.backward(); n2 = nn.utils.clip_grad_norm_(s.E.parameters(), 10)
            if torch.isfinite(n2): s.o2.step()
            s.E.requires_grad_(False)
            with s.oto():
                with torch.no_grad(): gr = s.E(r)
                kg = uretici_kaybi(gr, s.E(f))
            e2 = torch.autograd.grad(kg, w)[0]; s.E.requires_grad_(True); bak = e2 != 0
            # Eleştirmenin eğimi kendi haline bırakılırsa ötekinin yanında kaybolur: dalga üzerinde istenen orana ölçeklenir
            olc = (A.gan_oran * min(1, (i - A.gan + 1) / 3000) * eg[bak].norm() / e2.norm().clamp_min(1e-12)).clamp(max=2000); eg = eg + olc * e2; K |= {"elestirmen": ke, "uretici": kg}
        s.o1.zero_grad(set_to_none=True); yan = sum(AGIRLIK[k] * v for k, v in K.items() if k in AGIRLIK and k not in ("tayf", "mel")); torch.autograd.backward([yan, y], [None, eg.to(y.dtype)])
        n = nn.utils.clip_grad_norm_(s.S.parameters(), 10)
        if torch.isfinite(n):
            s.o1.step(); s.kotu = 0; u = min(.999, (i + 1) / (i + 10)); p = s.S.m.state_dict(); torch._foreach_lerp_(list(s.yum.values()), [p[k] for k in s.yum], 1 - u)
        else:
            s.kotu += 1; print(f"UYARI adım {i}: eğim sonsuz, adım atlandı", flush=True)
            if s.kotu > 50: raise RuntimeError("eğim art arda 50 adım sonsuz")
        s.adim += 1; return {**{k: v.detach() for k, v in {**K, **O}.items()}, "egim": n}
    @contextlib.contextmanager
    def yumusak(s):
        """Blok boyunca model, yumuşatılmış ağırlıkları kullanır."""
        m = s.S.m; ham = {k: v.clone() for k, v in m.state_dict().items()}; m.load_state_dict(s.yum); s.S.eval()
        try: yield m
        finally: m.load_state_dict(ham); s.S.train()
    @torch.no_grad()
    def dogrula(s, veri, R):
        T = collections.defaultdict(float); R = sorted(R, key=lambda r: r["kare"]); n = 0
        for i in range(0, len(R), 16):
            b = veri.topla(R[i:i + 16], s.c)
            for ad, o in (("gercek_ezgi", 1.0), ("kendi", 0.0)):
                with s.oto(): y, N, K, O = s.S(b, o, faz=False)
                t, m = s.S.tayf(y, b["ses"], N); T[f"d_mel_{ad}"] += float(m) * len(N); T[f"d_tayf_{ad}"] += float(t) * len(N)
            for k, v in {**{q: K[q] for q in ("sure", "perde")}, **O}.items(): T["d_" + k] += float(v) * len(N)
            n += len(N)
        return {k: round(v / n, 4) for k, v in T.items()}

def yaz(d, yol):
    """Önce yerele, sonra hedefe yazar. Hedefteki dosya silinmez, içi değişir: Drive'ın çöp kutusu dolmasın."""
    g = f"/tmp/kayit_{os.getpid()}.pt"; torch.save(d, g)
    with open(g, "rb") as a, open(yol, "wb") as b:
        while p := a.read(1 << 24): b.write(p)
    os.remove(g)

def main():
    p = argparse.ArgumentParser(); e = p.add_argument; e("--veri", required=True); e("--cikti", required=True); e("--adim", type=int, default=100000); e("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    e("--kare", type=int, default=9000, help="paketteki en çok kare"); e("--en-cok", type=int, default=32, help="paketteki en çok ses"); e("--hiz", type=float, default=3e-4); e("--isinma", type=int, default=1000); e("--yarilanma", type=float, default=1e5)
    e("--gan", type=int, default=8000, help="eleştirmenlerin devreye gireceği adım"); e("--gan-oran", type=float, default=.7); e("--parca", type=int, default=8192); e("--ogretmen", type=int, default=3000); e("--ogretmen-in", type=int, default=7000)
    e("--kayit-dk", type=float, default=20); e("--ornek", type=int, default=5000, help="kaç adımda bir örnek ve model kaydı"); e("--log", type=int, default=100); e("--tohum", type=int, default=2026)
    e("--yeni-veri", action="store_true", help="kayıt başka bir veriyle eğitilmiş olsa da üstüne eğit"); A = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = False; os.makedirs(f"{A.cikti}/ornek", exist_ok=True); V = Veri(A.veri); R, D = V.bolum("egitim"), V.bolum("dogrulama"); s = Egitici(A, V); kayitlar = []
    for ad in ("son_a.pt", "son_b.pt"):
        try: kayitlar.append(torch.load(f"{A.cikti}/{ad}", map_location="cpu", weights_only=True))
        except FileNotFoundError: pass
        except Exception as h: print(f"UYARI {ad} okunamadı: {h!r}", flush=True)
    if kayitlar:
        d = max(kayitlar, key=lambda d: d["adim"])
        if d["veri"] != V.ozet and not A.yeni_veri: raise SystemExit("HATA: kayıt başka bir veriyle eğitilmiş (üstüne eğitmek için --yeni-veri)")
        s.ac(d); del d
    kayitlar.clear(); a = s.S.m.a; print(f"BASLADI adım {s.adim}/{A.adim}, parametre {sum(q.numel() for q in s.S.m.parameters()):,}, eğitim {len(R)} ses, doğrulama {len(D)}, bf16 {s.bf}, cihaz {torch.cuda.get_device_name() if s.c == 'cuda' else 'cpu'}", flush=True)
    sira = s.adim // A.ornek; t0 = tl = tk = time.time(); ilk = s.adim; top = collections.defaultdict(float); say = 0; ses_sn = 0; hv = ThreadPoolExecutor(3); kac = [0]; s.S.train()
    def kayit(): kac[0] += 1; yaz(s.durum(V), f"{A.cikti}/son_{'ab'[kac[0] % 2]}.pt")
    def olc():
        """Doğrulama ölçüleri, test cümleleri ve modelin kendisi."""
        with s.yumusak() as m:
            o = s.dogrula(V, D); a.sure_carpani = round(min(max(1 / max(o["d_sure_oran"], .1), .8), 1.25), 4); k = f"{A.cikti}/ornek/{s.adim:06d}"; os.makedirs(k, exist_ok=True)
            for n, t in enumerate(TEST, 1):
                y = torch.cat([m.seslendir(kodla(c)[0]) for c in cumleler(t)]).float().cpu().numpy(); sf.write(f"{k}/{n}.wav", np.clip(y, -.99, .99), a.sr)
            kaydet(m, f"{A.cikti}/model_{s.adim:06d}.pt", adim=s.adim, olcu=o); a.sure_carpani = 1.0
        return o
    # paketler arka planda hazırlanır
    kuyruk = collections.deque(); turler = {}; konum = [s.adim]
    def ilk_tur(n):
        if n not in turler: turler[n] = siralama(R, A.tohum, n, A.kare, A.en_cok)              # sıralama pahalı: tur başına bir kez
        return turler[n]
    boylar = []
    def paket(i):
        n = 0
        while i >= len(ilk_tur(n)): i -= len(ilk_tur(n)); n += 1
        for q in [q for q in turler if q < n]: turler[q] = range(len(turler[q]))             # eski turlardan yalnız uzunluk yeter
        return [R[j] for j in ilk_tur(n)[i]]
    def doldur():
        while len(kuyruk) < 6 and konum[0] < A.adim: kuyruk.append(hv.submit(V.topla, paket(konum[0]), s.c)); konum[0] += 1
    while s.adim < A.adim:
        doldur(); b = kuyruk.popleft().result(); o = s.adimla(b); say += 1; ses_sn += float(b["pro"].shape[1] * len(b["boy"])) * 256 / a.sr
        for k, v in o.items(): top[k] = top[k] + v
        bit = s.adim == A.adim or os.path.exists(f"{A.cikti}/DUR"); orn = s.adim // A.ornek > sira or bit
        if s.adim % A.log == 0 or orn:
            z = {"adim": s.adim, **{k: round(float(v) / say, 4) for k, v in top.items()}}; dt = time.time() - tl; z |= {"adim_sn": round(say / dt, 2), "gecen_dk": round((time.time() - t0) / 60, 1)}
            if orn: z |= olc(); sira = s.adim // A.ornek
            with open(f"{A.cikti}/gunluk.jsonl", "a") as f: f.write(json.dumps(z) + "\n")
            kal = (A.adim - s.adim) / max((s.adim - ilk) / (time.time() - t0), 1e-9) / 3600
            print(f"DURUM {s.adim}/{A.adim} mel {z['mel']} perde {z['perde_hata']} {z['adim_sn']} adım/sn, kalan {kal:.1f} saat" + (f" | DOĞRULAMA mel {z['d_mel_kendi']} perde {z['d_perde_hata']} süre {z['d_sure_oran']}" if orn else ""), flush=True); top.clear(); say = 0; ses_sn = 0; tl = time.time()
        if bit or time.time() - tk > A.kayit_dk * 60: kayit(); tk = time.time(); print(f"KAYIT adım {s.adim}", flush=True)
        if bit: break
    print("EGITIM_BITTI" if s.adim >= A.adim else "DURDURULDU", flush=True); hv.shutdown(cancel_futures=True); os._exit(0)

if __name__ == "__main__": main()
