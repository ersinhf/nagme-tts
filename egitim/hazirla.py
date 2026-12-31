"""Ses paketlerini eğitimin okuyacağı hale getirir: ses, perde, enerji ve kare cinsinden harf süreleri.

python hazirla.py --ses <tar klasörü> --liste egitim.jsonl --cikti <klasör>
"""
import argparse, collections, glob, hashlib, io, json, os, random, tarfile, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf
from yazi import NO, UNLU_NO, kodla
SR, ADIM = 24000, 256
BAS, SON = 0.05, 0.15         # her sesin başında ve sonunda bırakılan pay (sn)
SES_DUZEYI = 0.08             # konuşulan karelerin ortalama gücü (RMS)
PERDE_REF = 225.0             # perde, bu frekansa göre logaritmik saklanır (Hz)

def perde(x, T):
    """(kesintisiz log perde, sesli mi, değerine güvenilir mi)"""
    import librosa
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); f, v, _ = librosa.pyin(x, fmin=90, fmax=500, sr=SR, frame_length=1024, hop_length=ADIM)
    f, v = np.nan_to_num(f[:T]), v[:T].copy(); p = np.log(np.maximum(f, 1) / PERDE_REF); guven = v.copy(); i = np.flatnonzero(v)
    if len(i) >= 3:                                       # yerel ortancadan yarım oktavdan çok sapan değerlere güvenme
        w = np.pad(p[i], 2, mode="edge"); ort = np.median(np.lib.stride_tricks.sliding_window_view(w, 5), 1); guven[i[np.abs(p[i] - ort) > .35]] = False
    g = np.flatnonzero(guven)
    if not len(g): return None
    return np.interp(np.arange(T), g, p[g]), v, guven

def isle(a):
    r, ham = a; x, sr = sf.read(io.BytesIO(ham), dtype="float32"); assert sr == SR
    S = [s for s in r["sureler"] if s[0] >= 0]; t0, t1 = S[0][1], S[-1][2]; k0 = round((t0 - BAS) * SR); k1 = round((t1 + SON) * SR)
    y = np.pad(x[max(k0, 0):k1], (max(-k0, 0), max(k1 - max(len(x), 0), 0))); n = SR // 100   # kesilen uçlar 10 ms'de söner
    y[:n] *= np.linspace(0, 1, n); m = min(len(x), k1) - k0; y[m - n:m] *= np.linspace(1, 0, n)
    T = -(-len(y) // ADIM); y = np.pad(y, (0, T * ADIM - len(y)))
    D, yer, ara = kodla(r["okunus"])
    if len(yer) != len(r["birim"]) or [NO[b] for b in r["birim"]] != [D[i] for i in yer]: return r["id"], "simge uyuşmuyor"
    # saniye -> kare: i. karenin ortası i*ADIM örneğindedir; sınırdan önceki kareler önceki simgenindir
    sn = [0.0] * len(D); sinir = lambda t: int(np.ceil((t * SR - k0) / ADIM)); sure = [0] * len(D); son = 0; onceki = None
    for b, s, e in r["sureler"]:
        if b >= 0: j = yer[b]; onceki = b
        elif onceki is None: j = 0
        elif onceki == len(yer) - 1: j = len(D) - 1
        else: j = ara[r["sozcuk"][onceki]]
        z = T if j == len(D) - 1 else min(max(sinir(e), 0), T); z = max(z, son); sure[j] += z - son; son = z
    sure[-1] += T - son
    for i in yer:                                         # her harf en az bir kare: gerekirse uzun komşudan al
        if sure[i] < 1:
            j = max((q for q in (i - 1, i + 1, i - 2, i + 2) if 0 <= q < len(D)), key=lambda q: sure[q])
            if sure[j] < 2: return r["id"], "çok kısa harf"
            sure[j] -= 1; sure[i] += 1
    if sum(sure) != T: return r["id"], "süre toplamı yanlış"
    K = np.lib.stride_tricks.sliding_window_view(np.pad(y, 512), 1024)[::ADIM][:T]; g = np.sqrt((K ** 2).mean(1)); konusma = g > g.max() * .1
    kat = min(SES_DUZEYI / np.sqrt((g[konusma] ** 2).mean()), .95 / np.abs(y).max()); y = y * kat; g = g * kat
    p = perde(y, T)
    if p is None: return r["id"], "perde bulunamadı"
    unlu = np.repeat(np.isin(D, UNLU_NO), sure); sesli = p[1] | unlu          # ünlü her zaman seslidir; ölçer kaçırsa da
    return r["id"], {"simge": D, "sure": sure, "ses": np.round(y * 32767).astype("int16"), "unlu_sesli": float(p[1][unlu].mean()),
                     "pro": np.stack([p[0], sesli, p[2], np.log(np.maximum(g, 1e-5))], 1).astype("float32")}

def main():
    a = argparse.ArgumentParser(); a.add_argument("--ses", required=True); a.add_argument("--liste", required=True); a.add_argument("--cikti", required=True)
    a.add_argument("--dogrulama", type=int, default=200); a.add_argument("--sinama", type=int, default=200); A = a.parse_args()
    ozet = hashlib.sha256(open(A.liste, "rb").read() + open(__file__, "rb").read()).hexdigest()[:16]; os.makedirs(A.cikti, exist_ok=True); hedef = f"{A.cikti}/dizin.json"
    if os.path.exists(hedef) and json.load(open(hedef))["ozet"] == ozet: print("HAZIR (daha önce hazırlanmış)"); return
    L = {r["ses"]: r for r in map(json.loads, open(A.liste, encoding="utf-8"))}; t0 = time.time(); R = {}; hata = collections.Counter(); T = sorted(glob.glob(f"{A.ses}/*.tar"))
    def oku(y):
        with tarfile.open(y) as t: return [(L[m.name], t.extractfile(m).read()) for m in t if m.name in L]
    with ProcessPoolExecutor(os.cpu_count()) as h:
        for n, y in enumerate(T, 1):
            for i, s in h.map(isle, oku(y), chunksize=8):
                if isinstance(s, str): hata[s] += 1
                else: R[i] = s
            if n % 10 == 0 or n == len(T): print(f"HAZIRLIK {n}/{len(T)} ses {len(R)} elenen {dict(hata)} {time.time() - t0:.0f} sn", flush=True)
    M = {r["id"]: r for r in L.values()}; ids = sorted(R); random.Random(7).shuffle(ids); nd, ns = A.dogrulama, A.sinama
    bolum = {i: "dogrulama" if k < nd else "sinama" if k < nd + ns else "egitim" for k, i in enumerate(ids)}
    ids.sort(); kare = 0; D = []; E = np.concatenate([R[i]["pro"][:, 3] for i in ids if bolum[i] == "egitim"])
    pro = np.concatenate([R[i]["pro"] for i in ids]); meta = {"enerji_ort": float(E.mean()), "enerji_sap": float(E.std()), "perde_ref": PERDE_REF}
    pro[:, 3] = (pro[:, 3] - meta["enerji_ort"]) / meta["enerji_sap"]
    for i in ids:
        n = len(R[i]["pro"]); D.append({"id": i, "bolum": bolum[i], "tur": M[i]["tur"], "okunus": M[i]["okunus"], "bas": kare, "kare": n, "simge": R[i]["simge"], "sure": R[i]["sure"]}); kare += n
    np.save(f"{A.cikti}/ses.npy", np.concatenate([R[i]["ses"] for i in ids])); np.save(f"{A.cikti}/pro.npy", pro)
    json.dump({"ozet": ozet, **meta, "sesler": D}, open(hedef + ".y", "w"), ensure_ascii=False); os.replace(hedef + ".y", hedef)
    print(f"HAZIR {len(D)} ses, {kare * ADIM / SR / 3600:.2f} saat, enerji {meta['enerji_ort']:.2f}±{meta['enerji_sap']:.2f}, ünlülerde sesli kare %{100 * np.mean([R[i]['unlu_sesli'] for i in ids]):.0f}, {time.time() - t0:.0f} sn")

if __name__ == "__main__": main()
