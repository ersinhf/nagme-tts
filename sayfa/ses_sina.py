"""Tarayıcı motorunu asıl modelle karşılaştırır (aynı gürültüyle):  python ses_sina.py --model model.pt --dosya sayfa_dosyalari --ort node_modules/onnxruntime-web"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
B = Path(__file__).resolve().parent; sys.path.insert(0, str(B.parent / "egitim"))
from model import yukle
from yazi import cumleler, kodla
from egit import TEST
p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--dosya", required=True); p.add_argument("--ort", required=True); A = p.parse_args(); m = yukle(A.model)
I = [(t, 1.0, 0.0, 1.0) for t in TEST] + [(TEST[1], 1.3, 0.0, 1.0), (TEST[1], .8, 2.0, 1.4), (TEST[0], 1.0, -3.0, .5)]
with tempfile.TemporaryDirectory() as g:
    J = []
    for i, (t, h, pe, e) in enumerate(I):
        y = m.seslendir(kodla(cumleler(t)[0])[0], h, pe, e, i).numpy(); y.astype("float32").tofile(f"{g}/{i}.py"); torch.randn(1, len(y), generator=torch.Generator().manual_seed(i)).numpy().tofile(f"{g}/{i}.g"); J.append([t, h, pe, e])
    Path(g, "i.json").write_text(json.dumps(J)); Path(g, "s.mjs").write_text(f"""
import * as ort from {json.dumps(str(Path(A.ort).resolve() / 'dist/ort.wasm.bundle.min.mjs'))}; import fs from 'fs'; import {{Motor}} from {json.dumps(str(B / 'motor.js'))}; import {{cumleler,kodla}} from {json.dumps(str(B / 'dil.js'))};
const D={json.dumps(str(Path(A.dosya).resolve()))}, oku=y=>{{const b=fs.readFileSync(y);return b.buffer.slice(b.byteOffset,b.byteOffset+b.length)}}; ort.env.wasm.numThreads=1; ort.env.wasm.wasmBinary=oku({json.dumps(str(Path(A.ort).resolve() / 'dist/ort-wasm-simd-threaded.wasm'))});
const t0=performance.now(), m=await Motor.kur(ort,JSON.parse(fs.readFileSync(D+'/ayar.json')),Object.fromEntries(['kodlayici','ezgi','akustik','dalga'].map(a=>[a,oku(`${{D}}/${{a}}.onnx`)]))); console.log('açılış',Math.round(performance.now()-t0),'ms');
for (const [i,[t,hiz,perde,ezgi]] of JSON.parse(fs.readFileSync({json.dumps(g)}+'/i.json')).entries()) {{ const g=new Float32Array(oku(`{g}/${{i}}.g`)), a=performance.now(), r=await m.oku(kodla(cumleler(t)[0]),{{hiz,perde,ezgi,gurultu:g}}); console.log((r.ses.length/24000).toFixed(2),'sn ses,',Math.round(performance.now()-a),'ms, toplam kare',r.sure.reduce((x,y)=>x+y,0)); fs.writeFileSync(`{g}/${{i}}.js`,Buffer.from(r.ses.buffer)) }}""")
    subprocess.run(["node", g + "/s.mjs"], check=True); kotu = 0
    for i, x in enumerate(I):
        a, b = np.fromfile(f"{g}/{i}.py", "float32"), np.fromfile(f"{g}/{i}.js", "float32")
        O = lambda y: torch.stft(torch.tensor(y), 1024, 256, window=torch.hann_window(1024), return_complex=True).abs().clamp_min(1e-3).log10() * 20
        s = 10 * np.log10((a ** 2).sum() / max(((a - b) ** 2).sum(), 1e-20)) if len(a) == len(b) else -99; kotu += s < 30; print(f"{i} tayf farkı {(O(a) - O(b)).abs().mean():.2f} dB, boy {len(a)} {len(b)} || fark sesin {s:.1f} dB altında | {x[0][:40]} {x[1:]}")
print("KOTU", kotu); sys.exit(int(kotu > 0))
