// Ses üretimini arka planda yapar; sayfa donmaz. Tarayıcı izin vermezse aynı kod sayfanın içinde çalışır (baslat).
import * as ort from "./ort.mjs";
import { Motor } from "./motor.js";
import { cumleler, kodla, sozler } from "./dil.js";
const PARCA = ["kodlayici", "ezgi", "akustik", "dalga"];

// Ağırlıklar JSON içinde base64 satırları olarak durur: yayın yeri ham .onnx dosyası sunmuyor
const ac = b => { const P = JSON.parse(new TextDecoder().decode(b)).veri.map(s => { const x = atob(s), y = new Uint8Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x.charCodeAt(i); return y; }), y = new Uint8Array(P.reduce((a, x) => a + x.length, 0)); let i = 0; for (const x of P) { y.set(x, i); i += x.length; } return y.buffer; };

export function baslat(gonder) {
  let motor = null, sira = 0;
  const indir = async (yol, say) => {
    const y = await fetch(yol); if (!y.ok) throw new Error(`${yol} indirilemedi (${y.status})`); const o = y.body.getReader(), p = []; let n = 0;
    for (;;) { const { done, value } = await o.read(); if (done) break; p.push(value); n += value.length; say(value.length); }
    const b = new Uint8Array(n); let i = 0; for (const x of p) { b.set(x, i); i += x.length; } return b.buffer;
  };
  const kur = async kok => {
    const ayar = await (await fetch(new URL("ayar.json", kok))).json(), boy = await (await fetch(new URL("boyut.json", kok))).json(), top = Object.values(boy).reduce((x, y) => x + y, 0); let inen = 0;
    const say = n => gonder({ tur: "iniyor", inen: inen += n, top }), D = await Promise.all(["ort.wasm", ...PARCA.map(a => a + ".json")].map(a => indir(new URL(a, kok), say)));
    gonder({ tur: "kuruluyor" }); ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = D[0]; ort.env.wasm.wasmPaths = { mjs: new URL("ort-yukle.mjs", kok).href };
    motor = await Motor.kur(ort, ayar, Object.fromEntries(PARCA.map((a, i) => [a, ac(D[i + 1])]))); gonder({ tur: "hazir" });
  };
  const oku = async ({ metin, ayar, no }) => {
    sira = no; const C = cumleler(metin); gonder({ tur: "basladi", no, okunus: C.join(" "), adet: C.length });
    for (const [i, c] of C.entries()) {
      await new Promise(r => setTimeout(r)); if (sira !== no) return;            // yeni istek geldiyse bunu bırak
      const t = performance.now(), simge = kodla(c), s = await motor.oku(simge, { ...ayar, tohum: i }); if (sira !== no) return;
      gonder({ tur: "parca", no, simge, sozcuk: sozler(c), sure: s.sure, ses: s.ses, ms: performance.now() - t }, [s.ses.buffer]);
    }
    gonder({ tur: "bitti", no });
  };
  return async m => { try { if (m.tur === "kur") await kur(m.kok); else if (m.tur === "oku") await oku(m); else if (m.tur === "dur") sira = -1; } catch (e) { gonder({ tur: "hata", yazi: String(e?.message ?? e) }); } };
}
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) { const al = baslat((m, t) => self.postMessage(m, t ?? [])); self.onmessage = e => al(e.data); self.postMessage({ tur: "isci" }); }
