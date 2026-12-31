"""İki kontrolü birleştirip eğitime girecek sesleri seçer.  python sec.py --kaynak <tar klasörü> --hiza <klasör> --cikti egitim.jsonl

Geçer:    Whisper'dan geçmiş ve hiçbir harfi açıkça başka duyulmamış sesler.
Kurtarılır: Whisper'ın yazım farkı yüzünden elediği (22.05 / yirmi iki sıfır beş), ama her harfi temiz duyulan sesler.
"""
import argparse, collections, glob, json, re
HATALI = re.compile(r"\b(lira|kuruş|yolunda) mi\b")  # okuma listesindeki kendi yazım hatamız (doğrusu "mı", "mu")
ap = argparse.ArgumentParser(); ap.add_argument("--kaynak", required=True); ap.add_argument("--hiza", required=True); ap.add_argument("--cikti", required=True)
ap.add_argument("--harf", type=float, default=-4, help="en kötü harfin puanı bunun altındaysa ele"); ap.add_argument("--fazla", type=float, default=.7, help="metinde olmayan ses olasılığı bunun üstündeyse ele")
ap.add_argument("--kurtar", type=float, default=1, help="Whisper'dan kalan ses, en kötü harfi bunun üstündeyse kurtarılır"); A = ap.parse_args()
oku = lambda y: [json.loads(l) for l in open(y, encoding="utf-8")]
M = {r["id"]: r for r in oku(f"{A.kaynak}/metinler.jsonl")}; W = {f"{r['id']}_{r['deneme']}": r for r in oku(f"{A.kaynak}/sonuc.jsonl")}
aday = collections.defaultdict(list); neden = collections.Counter(); n = 0
for y in glob.glob(f"{A.hiza}/hizalama_*.jsonl"):
    for h in oku(y):
        n += 1; i = h["ad"].rsplit("_", 1)[0]; w = W.get(h["ad"])
        if HATALI.search(M[i]["okunus"]): neden["metni hatalı"] += 1; continue
        if "hata" in h or w is None: neden["hizalanamadı"] += 1; continue
        p = [q for q in h["puan"] if q is not None]; kotu = min(p) if p else -99; gecti = w["cer"] <= .05
        if kotu < (A.harf if gecti else A.kurtar): neden["harf farklı" if gecti else "Whisper'dan kaldı"] += 1; continue
        if h["fazla_harf"] != "y" and h["fazla"] > (A.fazla if gecti else .1): neden["fazladan ses" if gecti else "Whisper'dan kaldı"] += 1; continue
        aday[i].append((gecti, kotu, h))
S = []; kur = 0; tur = collections.Counter(); sn = collections.Counter()
for i, L in sorted(aday.items()):
    g, k, h = max(L, key=lambda q: q[:2]); kur += not g; t = M[i]["tur"]; tur[t] += 1; sn[t] += h["sure"]
    S.append({"id": i, "ses": h["ad"] + ".flac", "tur": t, "metin": M[i]["metin"], "okunus": M[i]["okunus"], "sure": h["sure"], "en_kotu": k, "birim": h["birim"], "sozcuk": h["sozcuk"], "sureler": h["sureler"]})
with open(A.cikti, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in S)
top = collections.Counter(r["tur"] for r in M.values()); print(f"dinlenen {n} ses, seçilen {len(S)}/{len(M)} cümle, {sum(sn.values()) / 3600:.2f} saat, kurtarılan {kur}"); print("elenen sesler:", dict(neden))
for t in top: print(f"  {t}: {tur[t]}/{top[t]} (%{100 * tur[t] / top[t]:.0f}), {sn[t] / 3600:.2f} saat")
