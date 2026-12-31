"""dil.js ile Python metin kodunu aynı cümlelerde karşılaştırır:  python dil_sina.py metinler.jsonl [...]"""
import json, subprocess, sys, tempfile
from pathlib import Path
B = Path(__file__).resolve().parent; sys.path.insert(0, str(B.parent / "egitim"))
from yazi import SIMGE, cumleler, kodla
ORNEK = list(json.load(open(B.parent / "hizalama/ornek_okunus.json")))
T = []
for y in sys.argv[1:]:
    for s in open(y):
        d = json.loads(s); T += [d[k] for k in ("metin", "yazi", "text", "okunus") if isinstance(d.get(k), str)]
T = sorted(set(T)); T += ["\n".join(T[i:i + 3]) for i in range(0, 600, 3)] + [" ".join(T[i:i + 9]).replace(".", ",") for i in range(0, 900, 9)]
T += ["15.00'te 3'üncü 4'ü 4'e 24'ten 14:05'te 25:70 31.12.2026'da 99.99.2026 1.250,75 TL'ye 0,5 3,05 %12,5'i % 7 5. sınıf 1. Ahmet 12$ 7€'luk 100₺", "TBMM'nin TRT KDV THY'den ABD NATO ÇŞ WhatsApp'tan IPHONE'u İPHONE youtube Googleda google'da", "Dr.Ali Prof. Dr. Ayşe vb. vs. Sn.Veli KDr.", "ğ ğğ ağ a ğ b ağaç, dağ; (soğuk) \"düğün\" – eğer — sığır… yağmur?! kâğıt hâlâ x w q é", "1234567890123456789 0532 123 45 67 1.000.000 1.00 01 007", "Ne - ne?”  \"Evet.\" dedi. 'Hayır!' (Belki.) Sonra…", "", *ORNEK, " ".join(ORNEK), "123abc abc123 a1 _5_ 5_", "İSTANBUL ISPARTA ılık IŞIK", "a" * 500, "e\u0301 u\u0308 s\u0327", "😀 merhaba 👋🏽 dünya", "\t çok   boşluk \r\n satır\r\n\r\nson"]
with tempfile.TemporaryDirectory() as g:
    Path(g, "t.json").write_text(json.dumps(T)); Path(g, "k.mjs").write_text(f"import {{cumleler,kodla}} from {json.dumps(str(B / 'dil.js'))}; import fs from 'fs'; const T=JSON.parse(fs.readFileSync({json.dumps(g + '/t.json')})); fs.writeFileSync({json.dumps(g + '/c.json')},JSON.stringify(T.map(t=>cumleler(t).map(c=>[c,kodla(c)]))))")
    subprocess.run(["node", g + "/k.mjs"], check=True); J = json.loads(Path(g, "c.json").read_text())
h = 0
for t, j in zip(T, J):
    p = [[c, [SIMGE[i] for i in kodla(c)[0]]] for c in cumleler(t)]
    if p != j:
        h += 1
        if h <= 6: print("FARK", repr(t[:200])); [print("  py", a, "\n  js", b) for a, b in zip(p, j) if a != b][:1]; print(len(p), len(j))
print(f"{len(T)} metin, {h} fark"); sys.exit(h > 0)
