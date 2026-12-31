"""Harf sınırlarını sesin kendisine bakarak keskinleştirir.

CTC modeli harfin 'nerede duyulduğunu' tek bir tepeyle söyler, nerede başlayıp bittiğini söylemez. Bu yüzden iki
komşu tepenin arasında, sesin rengi (log-mel) en belirgin nerede değişiyorsa sınır oraya konur.
"""
import numpy as np
SR = 24000; ADIM = 120; PENCERE = 600; KANAL = 40  # 5 ms adım, 25 ms pencere

def _mel():
    f = np.fft.rfftfreq(1024, 1 / SR); m = lambda h: 2595 * np.log10(1 + h / 700); u = 700 * (10 ** (np.linspace(m(60), m(9000), KANAL + 2) / 2595) - 1)
    return np.maximum(0, np.minimum((f[None] - u[:-2, None]) / (u[1:-1] - u[:-2])[:, None], (u[2:, None] - f[None]) / (u[2:] - u[1:-1])[:, None]))
MEL = _mel(); HAN = np.hanning(PENCERE)

def ozellik(x):
    """(log-mel, dB enerji): 5 ms'de bir; i. kare i*5 ms anını ortalar."""
    y = np.pad(x, PENCERE // 2); n = len(x) // ADIM + 1; K = np.lib.stride_tricks.sliding_window_view(y, PENCERE)[::ADIM][:n]
    G = np.abs(np.fft.rfft(K * HAN, 1024)) ** 2 @ MEL.T
    return np.log(G + 1e-6), 10 * np.log10((K ** 2).mean(1) + 1e-10)

def kirilma(M, a, b):
    """a..b kareleri arasında, iki yanını en iyi iki ayrı sese bölen kare."""
    if b - a < 2: return (a + b + 1) // 2
    X = M[a:b + 1]; n = len(X); c = np.cumsum(X, 0); k = np.arange(1, n)[:, None]; so = c[:-1] / k; sa = (c[-1] - c[:-1]) / (n - k)
    kazanc = (k * (n - k) / n * (so - sa) ** 2).sum(1)
    return a + 1 + int(kazanc.argmax())

def sureler(x, H, kayma):
    """H: hizala() sonucu. kayma: modele verirken başa eklenen sessizlik (sn).
    [(birim no ya da -1 (sessizlik), başlangıç sn, bitiş sn)]"""
    M, dB = ozellik(x); son = len(M) - 1; tepe = {}
    for c in H["C"]:
        t = ((c["a"] + c["s"]) / 2 * 0.02 + 0.0125 - kayma) * 200
        e = tepe.setdefault(c["birim"], [t, t, c["k"]]); e[1] = max(e[1], t)
    if not tepe: return None
    B = sorted(tepe); kisit = lambda t: int(min(max(round(t), 0), son)); T = [(b, kisit(tepe[b][0]), kisit(tepe[b][1]), tepe[b][2]) for b in B]
    taban = np.percentile(dB, 98) - 38; sessiz = dB < taban
    ses = np.flatnonzero(~sessiz); bas = min(int(ses[0]), T[0][1]); bit = max(int(ses[-1]) + 1, T[-1][2] + 1)
    A = [(-1, 0, bas)] if bas > 0 else []; onceki = bas
    for i in range(len(T) - 1):
        b, _, u, k = T[i]; b2, v, _, k2 = T[i + 1]; u, v = min(u, v), max(u, v); es = None
        if k != k2:                                        # sözcük arası: gerçek durak var mı?
            nokta = any(ch in ",.;:!?…–—-" for ch in H["S"][k][1]); q = sessiz[u:v + 1]; d = np.flatnonzero(np.diff(np.r_[0, q.astype(int), 0]))
            if len(d):
                w = (d[1::2] - d[::2]).argmax(); r = (u + int(d[2 * w]), u + int(d[2 * w + 1]))
                if r[1] - r[0] >= (12 if nokta else 24): es = r   # 60 / 120 ms
        if es: A += [(b, onceki, es[0]), (-1, es[0], es[1])]; onceki = es[1]
        else:
            z = max(kirilma(M, u, v), onceki + 1); A.append((b, onceki, z)); onceki = z
    A.append((T[-1][0], onceki, max(bit, onceki + 1)))
    if A[-1][2] < son: A.append((-1, A[-1][2], son + 1))
    # tek ses olarak duyulan ikiz harfler (elli, "ve eski"): süre iki harfe bölünür
    var = {b for b, *_ in A}; C = []
    for b, s, e in A:
        n = 1
        while b >= 0 and b + n < len(H["B"]) and b + n not in var: n += 1
        C += [(b + i if b >= 0 else b, s + (e - s) * i / n, s + (e - s) * (i + 1) / n) for i in range(n)]
    return [(b, round(s / 200, 4), round(e / 200, 4)) for b, s, e in C]
