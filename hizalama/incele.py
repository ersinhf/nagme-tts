"""Kontrol sonuçlarının özeti: eşikler, en çok karışan harfler, elenenlerden örnekler."""
import json,glob,collections,random,sys,re
V=sys.argv[1]; oku=lambda y:[json.loads(l) for l in open(y,encoding="utf-8")]
M={r["id"]:r for r in oku(f"{V}/metinler.jsonl")}; W={f"{r['id']}_{r['deneme']}":r for r in oku(f"{V}/sonuc.jsonl")}
H=[h for y in glob.glob(f"{V}/hizalama/hizalama_*.jsonl") for h in oku(y)]; G=[h for h in H if "hata" not in h and W[h["ad"]]["cer"]<=.05]; K=[h for h in H if "hata" not in h and W[h["ad"]]["cer"]>.05]
kot=lambda h:min(p for p in h["puan"] if p is not None); m=lambda h:M[h["ad"].rsplit("_",1)[0]]
print("ses",len(H),"hata",sum("hata" in h for h in H),"whisperdan gecen",len(G),"kalan",len(K))
for e in (-8,-6,-5,-4,-3,-2,-1): print(f"harf<{e}: gecenlerden elenen %{100*sum(kot(h)<e for h in G)/len(G):.1f}  kalanlardan %{100*sum(kot(h)<e for h in K)/max(len(K),1):.1f}")
print("fazla>.7 %",round(100*sum(h["fazla"]>.7 for h in G)/len(G),2),"iki model yer farki medyan",sorted(h["fark"] for h in G)[len(G)//2],"en buyuk fark>.15sn %",round(100*sum(h["fark_max"]>.15 for h in G)/len(G),2))
c=collections.Counter(); t=collections.Counter(); wc=collections.Counter()
for h in G:
    w=re.findall(r"[^\W\d_]+",m(h)["okunus"].replace("'",""))
    for b,p,d,k in zip(h["birim"],h["puan"],h["duyulan"],h["sozcuk"]):
        t[b]+=1
        if p is not None and p<-4: c[(b,d)]+=1; wc[w[k] if k<len(w) else "?"]+=1
print("karisan",[(f"{a}>{b}",n,f"%{100*n/t[a]:.1f}") for (a,b),n in c.most_common(25)]); print("sozcuk",wc.most_common(25))
tt=collections.Counter(m(h)["tur"] for h in G); te=collections.Counter(m(h)["tur"] for h in G if kot(h)<-4); print({k:f"%{100*te[k]/tt[k]:.1f}" for k in tt})
random.seed(5)
for ad,L in (("ELENEN",[h for h in G if kot(h)<-4]),("FAZLA SES",[h for h in G if h["fazla"]>.7 and kot(h)>=-4]),("KURTARILAN",[h for h in K if kot(h)>=1 and h["fazla"]<=.1])):
    print("--",ad,len(L))
    for h in random.sample(L,min(16,len(L))): print("  ",m(h)["okunus"][:85],"|"," ".join(f"{b}>{d}({p})" for b,p,d in zip(h["birim"],h["puan"],h["duyulan"]) if p is not None and p<-4),f"faz {h['fazla_harf']} {h['fazla']}" if h["fazla"]>.7 else "","| W:",W[h["ad"]]["duyulan"][:70] if W[h["ad"]]["cer"]>.05 else "")
