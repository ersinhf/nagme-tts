"""İkinci kalite kontrolü: bütün sesleri iki Türkçe harf modeliyle dinler, harf sürelerini ve puanlarını yazar.

python calistir.py --kaynak <tar klasörü> --cikti <klasör>     (yarıda kalırsa aynı komutla kaldığı yerden sürer)
Çıktı: hizalama_<ns>.jsonl parçaları. Eleme kararı burada verilmez, sec.py verir.
"""
import argparse, glob, io, json, os, tarfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from hizala import Kulak, hizala
from sureler import sureler
MODEL = ["mpoyraz/wav2vec2-xls-r-300m-cv8-turkish", "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish"]
DOLGU = 0.25  # başa ve sona eklenen sessizlik (sn)

def hazirla(x):
    y = np.pad(resample_poly(x, 2, 3).astype("float32"), int(DOLGU * 16000)); return (y - y.mean()) / (y.std() + 1e-7)

def birlestir(ad, okunus, x, Es):
    """İki modelin sonucunu tek kayda indirir. Harfin puanı, iki modelden daha olumlu olanınkidir."""
    Hs = [hizala(E, okunus, K) for E, K in zip(Es, KULAK)]; kay = {"ad": ad, "sure": round(len(x) / 24000, 3)}
    if any(h is None for h in Hs): return kay | {"hata": "ses metne göre çok kısa"}
    P = []
    for H in Hs:
        p = {}
        for c in H["C"]:
            if not c["sec"]: p[c["birim"]] = (round(c["bek"] - c["yab"], 1), c["duyulan"])
        P.append(p)
    B = Hs[0]["B"]; z = [None if i not in P[0] else max(P[0][i], P[1][i]) for i in range(len(B))]
    Z = [sureler(x, H, DOLGU) for H in Hs]
    assert [b for b, *_ in Z[0] if b >= 0] == list(range(len(B))), "süresi olmayan harf var"
    orta = [{b: (s + e) / 2 for b, s, e in q if b >= 0} for q in Z]; ort = [abs(orta[0][b] - orta[1][b]) for b in orta[0] if b in orta[1]]
    return kay | {"birim": [b for b, _ in B], "sozcuk": [k for _, k in B], "puan": [q and q[0] for q in z], "duyulan": [q and q[1] for q in z],
                  "sureler": Z[0], "fark": round(float(np.median(ort)), 3), "fark_max": round(max(ort), 3),
                  "fazla": round(min(H["fazla"] for H in Hs), 2), "fazla_harf": Hs[0]["fazla_harf"]}

KULAK = []
def kur(vocablar): KULAK[:] = [Kulak(v) for v in vocablar]
def isle(a):
    try: return birlestir(*a)
    except Exception as e: return {"ad": a[0], "hata": repr(e)}

def oku(yol):
    with tarfile.open(yol) as t:
        for m in t:
            x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32"); assert sr == 24000, m.name; yield m.name.rsplit(".", 1)[0], x

def main():
    import torch
    from transformers import Wav2Vec2ForCTC
    p = argparse.ArgumentParser(); p.add_argument("--kaynak", required=True); p.add_argument("--cikti", required=True); p.add_argument("--model", nargs=2, default=MODEL); p.add_argument("--sn", type=float, default=160, help="toplu işlemde en çok ses (sn)")
    A = p.parse_args(); os.makedirs(A.cikti, exist_ok=True); gpu = torch.cuda.is_available(); ct = "cuda" if gpu else "cpu"; torch.set_num_threads(2)
    metin = {}
    for l in open(f"{A.kaynak}/metinler.jsonl", encoding="utf-8"): r = json.loads(l); metin[r["id"]] = r["okunus"]
    bitti = {json.loads(l)["ad"] for y in glob.glob(f"{A.cikti}/hizalama_*.jsonl") for l in open(y, encoding="utf-8")}
    vocab = [];  M = []
    for m in A.model:
        if os.path.isdir(m): v = f"{m}/vocab.json"
        else:
            from huggingface_hub import hf_hub_download; v = hf_hub_download(m, "vocab.json")
        vocab.append(json.load(open(v, encoding="utf-8"))); q = Wav2Vec2ForCTC.from_pretrained(m).eval().to(ct); M.append(q.half() if gpu else q)
    kur(vocab); T = sorted(glob.glob(f"{A.kaynak}/*.tar")); t0 = time.time(); n = 0; print("tar", len(T), "daha önce biten ses", len(bitti), flush=True)
    with ProcessPoolExecutor(os.cpu_count(), initializer=kur, initargs=(vocab,)) as hv:
        for no, yol in enumerate(T, 1):
            X = sorted(((a, x) for a, x in oku(yol) if a not in bitti), key=lambda q: len(q[1])); top = []; is_ = []
            def gonder():
                if not top: return
                W = [hazirla(x) for _, x in top]; U = max(map(len, W)); g = torch.zeros(len(W), U); m = torch.zeros(len(W), U, dtype=torch.long)
                for i, w in enumerate(W): g[i, :len(w)] = torch.from_numpy(w); m[i, :len(w)] = 1
                with torch.inference_mode(): L = [q((g.half() if gpu else g).to(ct), attention_mask=m.to(ct)).logits.float().log_softmax(-1).cpu().numpy() for q in M]
                for i, (a, x) in enumerate(top):
                    k = int(M[0]._get_feat_extract_output_lengths(len(W[i]))); is_.append(hv.submit(isle, (a, metin[a.rsplit("_", 1)[0]], x, [K(l[i, :k]) for K, l in zip(KULAK, L)])))
                top.clear()
            for a, x in X:
                if top and (len(top) + 1) * (len(x) / 24000 + 2 * DOLGU) > A.sn: gonder()
                top.append((a, x))
            gonder(); R = [f.result() for f in is_]; n += len(R)
            if R:
                y = f"{A.cikti}/hizalama_{time.time_ns()}.jsonl"
                with open(y + ".yarim", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in R)
                os.replace(y + ".yarim", y)
            print(f"DURUM {no}/{len(T)} ses {n} hata {sum('hata' in r for r in R)} hiz {n / (time.time() - t0):.1f}/sn", flush=True)
    print("BITTI", flush=True)

if __name__ == "__main__": main()
