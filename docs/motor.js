// Ses motoru: dört ONNX parçası ve aralarındaki hesap (egitim/model.py ile aynı). Tarayıcıda da Node'da da çalışır.
const IKIPI = 2 * Math.PI, kis = (x, a, b) => Math.min(b, Math.max(a, x)), hann = n => Float64Array.from({ length: n }, (_, i) => .5 - .5 * Math.cos(IKIPI * i / n));

/** Yerinde, 2'nin kuvveti boyda hızlı Fourier dönüşümü */
function fftKur(n) {
  const c = new Float64Array(n / 2), s = new Float64Array(n / 2), t = new Uint16Array(n), b = Math.log2(n);
  for (let i = 0; i < n / 2; i++) { c[i] = Math.cos(IKIPI * i / n); s[i] = -Math.sin(IKIPI * i / n); }
  for (let i = 0; i < n; i++) { let q = 0; for (let j = 0; j < b; j++) q |= ((i >> j) & 1) << (b - 1 - j); t[i] = q; }
  return (R, I) => {
    for (let i = 0; i < n; i++) { const j = t[i]; if (j > i) { let q = R[i]; R[i] = R[j]; R[j] = q; q = I[i]; I[i] = I[j]; I[j] = q; } }
    for (let m = 1; m < n; m *= 2) for (let i = 0, d = n / 2 / m; i < n; i += 2 * m) for (let j = 0; j < m; j++) {
      const w = j * d, a = i + j, e = a + m, x = R[e] * c[w] - I[e] * s[w], y = R[e] * s[w] + I[e] * c[w]; R[e] = R[a] - x; I[e] = I[a] - y; R[a] += x; I[a] += y;
    }
  };
}
/** Zamanla değişen süzgeç. kepstrum(kare, C): o karenin n boylu kepstrumunu C'ye yazar. */
function suz(kaynak, n, adim, kepstrum) {
  const N = kaynak.length, y = n / 2, M = Math.floor((N + y) / adim) + 1, w = hann(n), f = fftKur(n), cik = new Float64Array(N + 2 * n), agir = new Float64Array(N + 2 * n), CR = new Float64Array(n), CI = new Float64Array(n), R = new Float64Array(n), I = new Float64Array(n);
  for (let t = 0; t < M; t++) {
    const b = t * adim - y; CR.fill(0); CI.fill(0); kepstrum(t, CR); f(CR, CI);
    for (let i = 0; i < n; i++) { const k = b + i; R[i] = k >= 0 && k < N ? kaynak[k] * w[i] : 0; I[i] = 0; }
    f(R, I);
    for (let k = 0; k <= y; k++) {
      const g = Math.exp(kis(CR[k], -14, 6)), c = g * Math.cos(CI[k]), s = g * Math.sin(CI[k]), a = R[k] * c - I[k] * s, z = k % y ? R[k] * s + I[k] * c : 0;
      R[k] = a; I[k] = -z; if (k % y) { R[n - k] = a; I[n - k] = z; }              // eşleniği: ileri dönüşümle geri dönmek için
    }
    f(R, I); for (let i = 0; i < n; i++) { cik[t * adim + i] += R[i] / n * w[i]; agir[t * adim + i] += w[i] * w[i]; }
  }
  return Float32Array.from({ length: N }, (_, i) => cik[i + y] / agir[i + y]);
}
export function rasgele(tohum) {                                                   // aynı tohum aynı sesi verir
  let a = (tohum * 2654435761 + 1013904223) >>> 0; const u = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return n => { const y = new Float32Array(n); for (let i = 0; i < n; i += 2) { const q = Math.sqrt(-2 * Math.log(1 - u())), z = IKIPI * u(); y[i] = q * Math.cos(z); if (i + 1 < n) y[i + 1] = q * Math.sin(z); } return y; };
}

export class Motor {
  /** ort: onnxruntime, ayar: ayar.json, dosya: {kodlayici, ezgi, akustik, dalga} -> ArrayBuffer */
  static async kur(ort, ayar, dosya) {
    const m = new Motor(); m.ort = ort; m.a = ayar; m.no = Object.fromEntries(ayar.simge.map((s, i) => [s, i])); m.o = {};
    for (const ad in dosya) m.o[ad] = await ort.InferenceSession.create(new Uint8Array(dosya[ad]), { executionProviders: ["cpu"], graphOptimizationLevel: "all" });
    return m;
  }
  f(d, ...boy) { return new this.ort.Tensor("float32", d, boy); }
  /** simgeler: kodla() çıktısı. Döner: { ses, kaynak, sure } - kaynak: dalga ağından önceki ses, sure: simge başına kare */
  async oku(simgeler, { hiz = 1, perde = 0, ezgi = 1, tohum = 0, dalga = true, gurultu = null } = {}) {
    const a = this.a, K = a.kanal, L = simgeler.length, no = simgeler.map(s => this.no[s]);
    const k = await this.o.kodlayici.run({ simge: new this.ort.Tensor("int64", BigInt64Array.from(no, BigInt), [1, L]) }), G = k.gizli.data, S = k.sure.data, W = a.yer_w, B = a.yer_b;
    const ham = this.ritimle(no, S), sure = no.map((s, i) => s >= 8 || S[2 * i + 1] > 0 ? Math.max(1, yuvarla(ham[i] * a.sure_carpani / hiz)) : 0), T = sure.reduce((x, y) => x + y, 0), kare = new Float32Array(T * K);
    for (let i = 0, t = 0; i < L; i++) for (let j = 0; j < sure[i]; j++, t++) { const q = (j + .5) / sure[i], z = Math.log1p(sure[i]) / 4; for (let c = 0; c < K; c++) kare[t * K + c] = G[i * K + c] + q * W[c] + (1 - q) * W[K + c] + z * W[2 * K + c] + B[c]; }
    const e = await this.o.ezgi.run({ kare: this.f(kare, 1, T, K) }), E = e.ezgi.data; let o = 0, n = 0;
    for (let t = 0; t < T; t++) if (E[3 * t + 1] > 0) { o += E[3 * t]; n++; } o /= Math.max(n, 1);
    const l = Float64Array.from({ length: T }, (_, t) => o + (E[3 * t] - o) * ezgi), kosul = new Float32Array(3 * T);
    for (let t = 0; t < T; t++) { kosul[3 * t] = kis(l[t], -1.2, 1.2); kosul[3 * t + 1] = E[3 * t + 1] > 0 ? 1 : 0; kosul[3 * t + 2] = kis(E[3 * t + 2], -4, 3); }
    const ak = await this.o.akustik.run({ gizli: e.gizli, kosul: this.f(kosul, 1, T, 3) }), N = T * a.adim, h = gurultu ?? rasgele(tohum)(N);
    const f0 = Float32Array.from({ length: T }, (_, t) => { let s = 0; for (let i = 0; i < a.adim; i++) s += h[t * a.adim + i]; return kis(a.perde_ref * Math.exp(l[t] + perde * Math.LN2 / 12), a.perde_alt, a.perde_ust) * Math.exp(a.titreme * kis(s / Math.sqrt(a.adim), -2.5, 2.5)); });
    const { ton, his, aci } = this.kaynakSuzgec(ak.ton.data, ak.his.data, f0, h, T), kaynak = ton.map((x, i) => x + his[i]);
    if (!dalga) return { ses: kaynak, kaynak, sure };
    const d = await this.o.dalga.run({ g: ak.g, perde: this.f(f0.map(x => Math.log(x / a.perde_ref)), 1, T), ton: this.f(ton, 1, N), hisirti: this.f(his, 1, N), aci: this.f(aci, 1, N) });
    return { ses: d.ses.data.slice(), kaynak, sure };
  }
  /** Uzun harfi biraz daha uzatır; cümlenin toplam süresi ve duraklar değişmez (model.py: ritimle) */
  ritimle(no, S) {
    const a = this.a, n = no.map((_, i) => Math.expm1(kis(S[2 * i], 0, 6))), h = no.map(s => s >= 8), top = v => v.reduce((x, y, i) => x + (h[i] ? y : 0), 0); if ((a.ritim ?? 1) === 1 || !a.sure_ort?.length) return n;
    const f = no.map((s, i) => S[2 * i] - a.sure_ort[s]), b = top(f) / Math.max(1, h.filter(Boolean).length), y = f.map((x, i) => Math.expm1(kis(a.sure_ort[no[i]] + b + (x - b) * (x > b ? a.ritim : a.ritim_kisa), 0, 6))), k = top(n) / Math.max(top(y), 1e-3);
    return n.map((x, i) => h[i] ? y[i] * k : x);
  }
  kaynakSuzgec(t, h, f0, hisirti, T) {
    const a = this.a, N = T * a.adim, aci = new Float32Array(N), d = new Float32Array(N), L = Float64Array.from(f0, x => Math.log(Math.max(x, 1))); let x = 0;
    for (let i = 0; i < N; i++) {
      const c = Math.floor(i / a.adim), w = i / a.adim - c, f = Math.exp(L[c] * (1 - w) + L[Math.min(c + 1, T - 1)] * w); x = (x + IKIPI * f / a.sr) % IKIPI; aci[i] = x;
      const K = Math.max(1, a.ust_sinir * a.sr / f), k = Math.floor(K), p = 2 * Math.sin(x / 2); d[i] = ((Math.abs(p) < 1e-7 ? k : Math.sin((k + .5) * x) / p - .5) + (K - k) * Math.cos((k + 1) * x)) * Math.sqrt(2 / K);
    }
    // süzgeç ayarları kareler arasında doğrusal ara değerle sıklaştırılır; kazanç her alt kare için ayrı
    const kol = (P, en, bas, q, kat, ilk) => (j, yaz) => { const i = Math.min(Math.floor(j / kat), T - 1), s = Math.min(i + 1, T - 1), w = (j % kat) / kat; for (let c = 0; c < q; c++) yaz(c, (P[i * en + bas + c] * (1 - w) + P[s * en + bas + c] * w) * ((c + ilk) ? 1 / (1 + (c + ilk) / 4) : 2)); };
    const q = a.ton_nedensel, r = a.ton_ters, nt = a.adim / a.ton_adim, nh = a.adim / a.his_adim, et = q + r + nt, eh = a.his_boy + nh, ileri = kol(t, et, 0, q, nt, 0), geri = kol(t, et, q, r, nt, 1), hk = kol(h, eh, 0, a.his_boy, nh, 0);
    const kaz = (P, en, bas, kat, j) => { j = Math.min(j, T * kat - 1); return P[Math.floor(j / kat) * en + bas + j % kat]; };
    const ton = suz(d, a.ton_fft, a.ton_adim, (j, C) => { ileri(j, (c, v) => C[c] = v); C[0] += kaz(t, et, q + r, nt, j); geri(j, (c, v) => C[a.ton_fft - 1 - c] = v); });
    const his = suz(hisirti, a.his_fft, a.his_adim, (j, C) => { hk(j, (c, v) => C[c] = v); C[0] += kaz(h, eh, a.his_boy, nh, j); });
    return { ton, his, aci };
  }
}
function yuvarla(x) { const t = Math.floor(x), k = x - t; return k > .5 || (k === .5 && t % 2) ? t + 1 : t; }   // torch gibi: yarımlar çifte
