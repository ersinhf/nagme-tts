#!/bin/bash
# Yayına hazır klasörü kurar:  bash kur_sayfa.sh <onnx klasörü> <onnxruntime-web 1.22.0 klasörü> <çıktı>
set -e; cd "$(dirname "$0")"; mkdir -p "$3"; cp index.html isci.js motor.js dil.js "$1"/ayar.json "$3"; cp "$2"/dist/ort.wasm.bundle.min.mjs "$3"/ort.mjs; cp "$2"/dist/ort-wasm-simd-threaded.wasm "$3"/ort.wasm; cp "$2"/dist/ort-wasm-simd-threaded.mjs "$3"/ort-yukle.mjs
python3 - "$1" "$3" <<'PY'
import base64, json, os, sys
B = {}
for a in ("kodlayici", "ezgi", "akustik", "dalga"):
    x = open(f"{sys.argv[1]}/{a}.onnx", "rb").read(); y = f"{sys.argv[2]}/{a}.json"; n = 3 << 18
    with open(y, "w") as f: f.write('{"dosya": "%s.onnx", "kodlama": "base64", "veri": [\n' % a + ",\n".join(json.dumps(base64.b64encode(x[i:i + n]).decode()) for i in range(0, len(x), n)) + "\n]}\n")
    B[a + ".json"] = os.path.getsize(y)
B["ort.wasm"] = os.path.getsize(sys.argv[2] + "/ort.wasm"); json.dump(B, open(sys.argv[2] + "/boyut.json", "w"))
PY
ls -la "$3"
