"""Nağme modelini tarayıcı için dört ONNX parçasına böler:  python aktar.py --model model.pt --cikti sayfa_dosyalari/
kodlayici: simge -> gizli, süre | ezgi: kareler -> gizli, ezgi | akustik: gizli + koşul -> gizli, süzgeç ayarları | dalga: kaynak-süzgeç sesi -> ses
Aradaki süre yayma, darbe dizisi ve süzgeçleme motor.js içindedir. 32 bit sürüm asıl modelle aynı sesi verir (ses_sina.py)."""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, onnx, torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "egitim"))
import model as M
from model import yukle
from yazi import SIMGE

class Kodlayici(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, simge): g, k = s.m.kodla(simge); return g, s.m.sure(g, k)
class Ezgi(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, kare): return s.m.ezgi_tahmin(kare, torch.ones_like(kare[..., 0]) > 0)
class Akustik(nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, g, kosul): g = s.m.coz(g, kosul, torch.ones_like(g[..., 0]) > 0); return g, s.m.suzgec.ton(g), s.m.suzgec.his(g)
class Dalga(nn.Module):
    def __init__(s, d): super().__init__(); s.d = d
    def forward(s, g, perde, ton, hisirti, aci): return s.d(g, perde, ton, hisirti, aci)

def yari(yol):
    """Büyük ağırlıkları 16 bit tam sayı olarak saklar; her satırın kendi ölçeği var, yüklenirken 32 bite açılır.
    Yarım duyarlıklı kesirli sayıdan (float16) çok daha isabetli: orada yuvarlama perdeyi kaydırıyordu."""
    o = onnx.load(yol); yeni, ac = [], []
    for w in o.graph.initializer:
        x = numpy_helper.to_array(w)
        if w.data_type == TensorProto.FLOAT and x.size > 256:
            e = [int(np.argmin([np.abs(x).max(tuple(j for j in range(x.ndim) if j != i)).sum() / x.shape[i] if x.shape[i] < x.size / 8 else np.inf for i in range(x.ndim)]))]
            olc = np.maximum(np.abs(x).max(tuple(j for j in range(x.ndim) if j not in e), keepdims=True), 1e-12).astype("float32") / 32767
            yeni += [numpy_helper.from_array(np.round(x / olc).astype("int16"), w.name + "_t"), numpy_helper.from_array(olc, w.name + "_o")]
            ac += [helper.make_node("Cast", [w.name + "_t"], [w.name + "_k"], to=TensorProto.FLOAT), helper.make_node("Mul", [w.name + "_k", w.name + "_o"], [w.name])]
        else: yeni.append(w)
    d = ac + list(o.graph.node); del o.graph.initializer[:]; o.graph.initializer.extend(yeni); del o.graph.node[:]; o.graph.node.extend(d); onnx.checker.check_model(o); onnx.save(o, yol)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--cikti", required=True); p.add_argument("--yarim", action="store_true", help="ağırlıkları 16 bit sakla, dosya yarıya iner"); A = p.parse_args()
    m = yukle(A.model); C = Path(A.cikti); C.mkdir(parents=True, exist_ok=True); K, T = m.a.kanal, 40
    if m.dalga: m.dalga.sadelestir()
    F.scaled_dot_product_attention = lambda q, k, v, attn_mask=None, dropout_p=0: torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1) @ v   # tek cümle: maske gerekmez
    n = torch.zeros
    I = {"kodlayici": (Kodlayici(m), (torch.randint(8, 30, (1, 17)),), ["simge"], ["gizli", "sure"], [1]),
         "ezgi": (Ezgi(m), (n(1, T, K),), ["kare"], ["gizli", "ezgi"], [1]),
         "akustik": (Akustik(m), (n(1, T, K), n(1, T, 3)), ["gizli", "kosul"], ["g", "ton", "his"], [1, 1]),
         "dalga": (Dalga(m.dalga), (n(1, T, K), n(1, T), n(1, T * 256), n(1, T * 256), n(1, T * 256)), ["g", "perde", "ton", "hisirti", "aci"], ["ses"], [1, 1, 1, 1, 1])}
    for ad, (mod, x, gi, ci, ek) in I.items():
        y = str(C / f"{ad}.onnx"); eks = {a: {e: "N" if a in ("ton", "hisirti", "aci") and ad == "dalga" else "T"} for a, e in zip(gi, ek)}
        eks.update({c: {1: "N" if c == "ses" else "T"} for c in ci})
        torch.onnx.export(mod.eval(), x, y, input_names=gi, output_names=ci, dynamic_axes=eks, opset_version=17, dynamo=False); A.yarim and yari(y); print(ad, round(Path(y).stat().st_size / 1e6, 2), "MB")
    a = m.a; json.dump({"simge": SIMGE, "yer_w": m.kare_yeri.weight.T.flatten().tolist(), "yer_b": m.kare_yeri.bias.tolist(), **{k: getattr(a, k) for k in "sr adim kanal ton_fft ton_adim ton_nedensel ton_ters his_fft his_adim his_boy perde_ref perde_alt perde_ust ust_sinir titreme sure_carpani ritim ritim_kisa sure_ort".split()}}, open(C / "ayar.json", "w"), ensure_ascii=False)
