"""Eğitilmiş modelin üstüne dalga ağını (dalga.py) eğitir. Metin, süre, tonlama ve süzgeç donuk kalır.

python egit_dalga.py --temel model_100000.pt --elestirmen son_a.pt --veri <hazirla.py çıktısı> --cikti <klasör> --adim 30000
Yarıda kalırsa aynı komut kaldığı yerden sürer; çıktı klasörünün düzeni egit.py ile aynıdır.
"""
import argparse, collections, contextlib, json, math, os, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np, soundfile as sf, torch
from torch import nn
from egit import TEST, Veri, siralama, yaz
from kayip import Elestirmen, Tayf, Zarf, elestirmen_kaybi, uretici_kaybi
from model import TTS, aci_izi, kaydet, yukle
from yazi import cumleler, kodla

class Egitici:
    def __init__(s, A):
        s.A, s.c = A, A.cihaz; t = yukle(A.temel); torch.manual_seed(A.tohum); s.m = TTS(replace(t.a, dalga=A.taban, titreme=A.titreme)); e = s.m.load_state_dict(t.state_dict(), strict=False)
        assert not e.unexpected_keys and all(k.startswith("dalga.") for k in e.missing_keys), e
        s.m.to(s.c).eval().requires_grad_(False); s.d = s.m.dalga.requires_grad_(True); s.E = Elestirmen().to(s.c); s.tayf = Tayf(t.a.sr).to(s.c); s.zarf = Zarf(t.a.sr).to(s.c); s.adim = 0
        if A.elestirmen: s.E.load_state_dict(torch.load(A.elestirmen, map_location="cpu", weights_only=True)["E"])
        kw = dict(lr=A.hiz, betas=(.8, .99), fused=s.c == "cuda"); s.o1 = torch.optim.AdamW(s.d.parameters(), weight_decay=.01, **kw); s.o2 = torch.optim.AdamW(s.E.parameters(), weight_decay=0, **kw)
        s.yum = {k: v.detach().clone() for k, v in s.d.state_dict().items()}; s.bf = s.c == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    def oto(s): return torch.autocast("cuda", torch.bfloat16) if s.bf else contextlib.nullcontext()
    def durum(s): return {"adim": s.adim, "d": s.d.state_dict(), "E": s.E.state_dict(), "o1": s.o1.state_dict(), "o2": s.o2.state_dict(), "yum": s.yum}
    def ac(s, z): s.d.load_state_dict(z["d"]); s.E.load_state_dict(z["E"]); s.o1.load_state_dict(z["o1"]); s.o2.load_state_dict(z["o2"]); s.yum = {k: v.to(s.c) for k, v in z["yum"].items()}; s.adim = z["adim"]
    @torch.no_grad()
    def ozellik(s, b, ogretmen):
        """Donuk bölüm: gerçek sürelerle akustik özellikler. ogretmen: gerçek perde ve enerjinin verilme olasılığı."""
        m = s.m; g, _ = m.kodla(b["simge"]); k, km, boy = m.yay(g, b["sure"]); k, e = m.ezgi_tahmin(k, km); z = torch.rand(len(boy), 1, 1, device=k.device) < ogretmen
        return m.coz(k, torch.where(z, b["pro"][..., [0, 1, 3]], m.kosul(e)), km), boy
    def kesit(s, b, g, boy):
        """Her sesten aynı uzunlukta rastgele kesit. Kenar payı üretilir ama kayba girmez: süzgeç ve evrişim kenarda eksik görür."""
        A = s.A; L = min(A.kesit, int(boy.min())); i = (torch.rand(len(boy), device=g.device) * (boy - L + 1)).long()[:, None] + torch.arange(L, device=g.device); j = (i[..., None] * 256 + torch.arange(256, device=g.device)).flatten(1)
        return g.gather(1, i[..., None].expand(-1, -1, g.shape[-1])), b["pro"][..., 0].gather(1, i), b["pro"][..., 1].gather(1, i), b["ses"].gather(1, j), A.pay * 256
    def adimla(s, b):
        A, i = s.A, s.adim; torch.manual_seed(A.tohum + i); lr = A.hiz * min(1, (i + 1) / A.isinma) * .5 ** (i / A.yarilanma)
        for o in (s.o1, s.o2):
            for g in o.param_groups: g["lr"] = lr
        with s.oto():
            g, boy = s.ozellik(b, A.ogretmen); g, l, v, x, p = s.kesit(b, g, boy); his = torch.randn_like(x); f0 = s.m.titret(s.m.hertz(l), his)
            with torch.no_grad(): parca = s.m.suzgec.parcala(g, f0, his, 2 * math.pi * torch.rand(len(x), device=x.device))
            y = s.d(g.float(), torch.log(f0 / s.m.a.perde_ref), *parca)
        x = x[:, p:-p]; w = y[:, p:-p].detach().requires_grad_(); N = torch.full((len(x),), x.shape[1], device=x.device); K = {}; K["tayf"], K["mel"] = s.tayf(w, x, N)
        # kaydın perdesi titremesizdir: iki taraf da aynı, düz perdenin açısına kilitlenir
        aci = aci_izi(s.m.hertz(l), s.m.a.sr, 256)[0].float()[:, p:-p]; K["zarf"] = s.zarf(w, x, aci, v.repeat_interleave(256, 1)[:, p:-p])
        eg = torch.autograd.grad(A.w_tayf * K["tayf"] + A.w_mel * K["mel"] + A.w_zarf * K["zarf"], w)[0]
        with s.oto(): ke = elestirmen_kaybi(s.E(x), s.E(w.detach()))
        s.o2.zero_grad(set_to_none=True); ke.backward(); n2 = nn.utils.clip_grad_norm_(s.E.parameters(), 10)
        if torch.isfinite(n2): s.o2.step()
        s.E.requires_grad_(False)
        with s.oto():
            with torch.no_grad(): gr = s.E(x)
            kg = uretici_kaybi(gr, s.E(w), A.ozellik)
        e2 = torch.autograd.grad(kg, w)[0]; s.E.requires_grad_(True)
        olc = (A.gan_oran * min(1, (i + 1) / A.isinma) * eg.norm() / e2.norm().clamp_min(1e-12)).clamp(max=2000); K |= {"elestirmen": ke, "uretici": kg, "fark": (y[:, p:-p] - sum(parca[:2])[:, p:-p]).square().mean().sqrt() / x.square().mean().sqrt()}
        s.o1.zero_grad(set_to_none=True); y[:, p:-p].backward((eg + olc * e2).to(y.dtype)); n = nn.utils.clip_grad_norm_(s.d.parameters(), 10)
        if torch.isfinite(n): s.o1.step(); u = min(A.yumusatma, (i + 1) / (i + 10)); q = s.d.state_dict(); torch._foreach_lerp_(list(s.yum.values()), [q[k] for k in s.yum], 1 - u)
        else: print(f"UYARI adım {i}: eğim sonsuz, adım atlandı", flush=True)
        s.adim += 1; return {**{k: v.detach() for k, v in K.items()}, "egim": n}
    @contextlib.contextmanager
    def yumusak(s):
        ham = {k: v.clone() for k, v in s.d.state_dict().items()}; s.d.load_state_dict(s.yum)
        try: yield s.m
        finally: s.d.load_state_dict(ham)
    @torch.no_grad()
    def dogrula(s, V, R):
        """Modelin kendi tonlamasıyla, gerçek perdede bütün cümleler (egit.py'deki d_mel_kendi ile aynı ölçü)."""
        R = sorted(R, key=lambda r: r["kare"]); T = collections.defaultdict(float); n = 0
        for i in range(0, len(R), 16):
            b = V.topla(R[i:i + 16], s.c); his = torch.randn(b["ses"].shape, generator=torch.Generator().manual_seed(1)).to(s.c)
            with s.oto(): g, boy = s.ozellik(b, 0.0); y = s.m.ses_uret(g, b["pro"][..., 0], his)
            N = boy * 256; y = y * (torch.arange(y.shape[1], device=s.c)[None] < N[:, None]); t, m = s.tayf(y, b["ses"], N); T["d_mel_kendi"] += float(m) * len(N); T["d_tayf_kendi"] += float(t) * len(N); n += len(N)
        return {k: round(v / n, 4) for k, v in T.items()}

def main():
    p = argparse.ArgumentParser(); e = p.add_argument; e("--temel", required=True); e("--elestirmen", default=""); e("--veri", required=True); e("--cikti", required=True); e("--adim", type=int, default=30000); e("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    e("--taban", type=int, default=32); e("--kare", type=int, default=12000); e("--en-cok", type=int, default=32); e("--kesit", type=int, default=72, help="kare; iki yandaki pay dahil"); e("--pay", type=int, default=4); e("--ogretmen", type=float, default=.5)
    e("--hiz", type=float, default=3e-4); e("--isinma", type=int, default=500); e("--yarilanma", type=float, default=15000); e("--yumusatma", type=float, default=.999); e("--gan-oran", type=float, default=1.5); e("--ozellik", type=float, default=30.0); e("--w-tayf", type=float, default=1.0); e("--w-mel", type=float, default=10.0); e("--w-zarf", type=float, default=40.0); e("--titreme", type=float, default=.01)
    e("--kayit-dk", type=float, default=15); e("--ornek", type=int, default=2500); e("--log", type=int, default=100); e("--tohum", type=int, default=2026); A = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True; os.makedirs(f"{A.cikti}/ornek", exist_ok=True); V = Veri(A.veri); R, D = [r for r in V.bolum("egitim") if r["kare"] >= A.kesit], V.bolum("dogrulama"); s = Egitici(A); kayitlar = []
    for ad in ("son_a.pt", "son_b.pt"):
        try: kayitlar.append(torch.load(f"{A.cikti}/{ad}", map_location="cpu", weights_only=True))
        except FileNotFoundError: pass
        except Exception as h: print(f"UYARI {ad} okunamadı: {h!r}", flush=True)
    if kayitlar: s.ac(max(kayitlar, key=lambda z: z["adim"]))
    kayitlar.clear(); a = s.m.a; print(f"BASLADI adım {s.adim}/{A.adim}, dalga ağı {sum(q.numel() for q in s.d.parameters()):,}, toplam {sum(q.numel() for q in s.m.parameters()):,}, eğitim {len(R)} ses, bf16 {s.bf}", flush=True)
    def olc():
        with s.yumusak() as m:
            o = s.dogrula(V, D); k = f"{A.cikti}/ornek/{s.adim:06d}"; os.makedirs(k, exist_ok=True)
            for n, t in enumerate(TEST, 1): sf.write(f"{k}/{n}.wav", np.clip(torch.cat([m.seslendir(kodla(c)[0]) for c in cumleler(t)]).float().cpu().numpy(), -.99, .99), a.sr)
            kaydet(m, f"{A.cikti}/model_{s.adim:06d}.pt", adim=s.adim, olcu=o)
        return o
    turler = {}; hv = ThreadPoolExecutor(3); kuyruk = collections.deque(); konum = s.adim; kac = 0
    def paket(i):
        n = 0
        while True:
            if n not in turler: turler[n] = siralama(R, A.tohum + 7, n, A.kare, A.en_cok)
            if i < len(turler[n]): break
            i -= len(turler[n]); turler[n] = range(len(turler[n])); n += 1
        return [R[j] for j in turler[n][i]]
    sira = s.adim // A.ornek; t0 = tl = tk = time.time(); ilk = s.adim; top = collections.defaultdict(float); say = 0
    if s.adim == 0: print("BAŞLANGIÇ", olc(), flush=True); tl = time.time()
    while s.adim < A.adim:
        while len(kuyruk) < 6 and konum < A.adim: kuyruk.append(hv.submit(V.topla, paket(konum), s.c)); konum += 1
        for k, v in s.adimla(kuyruk.popleft().result()).items(): top[k] = top[k] + v
        say += 1; bit = s.adim == A.adim or os.path.exists(f"{A.cikti}/DUR"); orn = s.adim // A.ornek > sira or bit
        if s.adim % A.log == 0 or orn:
            z = {"adim": s.adim, **{k: round(float(v) / say, 4) for k, v in top.items()}, "adim_sn": round(say / (time.time() - tl), 2)}
            if orn: z |= olc(); sira = s.adim // A.ornek
            with open(f"{A.cikti}/gunluk.jsonl", "a") as f: f.write(json.dumps(z) + "\n")
            print(f"DURUM {s.adim}/{A.adim} mel {z['mel']} tayf {z['tayf']} zarf {z['zarf']} eleştirmen {z['elestirmen']} üretici {z['uretici']} fark {z['fark']} {z['adim_sn']} adım/sn, kalan {(A.adim - s.adim) / max((s.adim - ilk) / (time.time() - t0), 1e-9) / 3600:.1f} saat" + (f" | DOĞRULAMA mel {z['d_mel_kendi']}" if orn else ""), flush=True); top.clear(); say = 0; tl = time.time()
        if bit or time.time() - tk > A.kayit_dk * 60: kac += 1; yaz(s.durum(), f"{A.cikti}/son_{'ab'[kac % 2]}.pt"); tk = time.time(); print(f"KAYIT adım {s.adim}", flush=True)
        if bit: break
    print("EGITIM_BITTI" if s.adim >= A.adim else "DURDURULDU", flush=True); hv.shutdown(cancel_futures=True); os._exit(0)

if __name__ == "__main__": main()
