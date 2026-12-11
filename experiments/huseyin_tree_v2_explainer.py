"""huseyin_tree_v2_explainer.py - Karar agaci v2 sonuclari icin iki sade Turkce HTML sayfasi
=============================================================================================
huseyin_tree_v2.py'nin ciktilarini (outputs/huseyin_tree_v2/) okur ve iki sayfa uretir:
    experiments/results/huseyin_tree_v2_row_explainer.html       satir bazli agac (her satir = bir arac/surucu)
    experiments/results/huseyin_tree_v2_accident_explainer.html  kaza bazli agac (+ "Missing" olmadan duyarlilik kolu)

Ne yapar (sadece development; holdout okunmaz):
  1. Split v2'yi huseyin_tree_v2.load_development ile dogrular ve yukler.
  2. Her kolun secilen agacini development'in tamaminda yeniden egitir; yaprak sayisinin ve yaprak kurallarinin
     kayitli ciktilarla (selection.json, rules_*.csv) BIREBIR ayni oldugunu assert eder. Agac cizimi bu modelden.
  3. ROC egrilerini kayitli fold disi (out-of-fold) tahminlerden cizer; satir kolunun kaza skoru = kazanin
     satirlarinin en yuksek skoru (huseyin_tree_v2.both_units ile ayni tanim).
  4. Metindeki sayisal iddialari assert ile veriye karsi kontrol eder.

Calistirma (proje klasorunden; once huseyin_tree_v2.py calismis olmali):
    python experiments/huseyin_tree_v2_explainer.py
Ciktilar:
    experiments/results/huseyin_tree_v2_row_explainer.html, experiments/results/huseyin_tree_v2_accident_explainer.html
    outputs/huseyin_tree_v2/explainer_facts.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import ece_evaluation as E  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402
from accident_split_v2 import ACCIDENT_KEY  # noqa: E402
from experiments.huseyin_association_candidates_explainer import COLN, assert_claims  # noqa: E402
from experiments.huseyin_association_explainer import CSS, esc, n_, num, pct, table  # noqa: E402
from src.trees import CartModel  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
HTML_ROW = RESULTS / "huseyin_tree_v2_row_explainer.html"
HTML_ACC = RESULTS / "huseyin_tree_v2_accident_explainer.html"
FACTS = T.OUT / "explainer_facts.json"
NV = "Number_of_vehicles_involved"
AGE = "Age_band_of_driver"
ARM_NAME = {"row": "Satır bazlı", "accident": "Kaza bazlı", "accident_nomiss": "Kaza bazlı, \"Missing\" olmadan"}
ARM_VAR = {"row": "--s1", "accident": "--s2", "accident_nomiss": "--s3"}
FAMILY_TR = {
    "CART gini + ccp_alpha": "CART (gini), maliyet-karmaşıklık budaması: ccp_alpha büyüdükçe ağaç küçülür.",
    "CART entropy + ccp_alpha": "Aynısı, bölme ölçütü entropi (bilgi kazancı).",
    "CART gini + max_depth": "CART (gini), derinlik sınırı; her yaprakta en az 20 örnek.",
    "C4.5 + pessimistic pruning": "Ekibin kendi C4.5'i (gain ratio, çok yollu bölme), kötümser budama; CF küçüldükçe budama artar.",
    "C4.5 unpruned (config)": "C4.5, budamasız, derinlik ≤ 5 (config'teki varsayılan).",
}

PAGE_CSS = """
:root{--s1:#257de0;--s2:#f47230;--s3:#00b894;--grid:#e6e6e1;--axis:#8a8a85;--band:rgba(37,125,224,.10)}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])){--s1:#338ced;--s2:#e76624;--s3:#00a888;
--grid:#2c2c29;--axis:#77776f;--band:rgba(51,140,237,.16)}}
:root[data-theme="dark"]{--s1:#338ced;--s2:#e76624;--s3:#00a888;--grid:#2c2c29;--axis:#77776f;--band:rgba(51,140,237,.16)}
.chart{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:12px 12px 6px;margin:14px 0;
box-shadow:var(--shadow)}
.chart svg{display:block;width:100%;height:auto}
.chart svg text{fill:var(--muted);font-size:12px;font-family:inherit}
.chart svg .lbl{fill:var(--text);font-size:12.5px;font-weight:600}
.chart .cap{font-size:13.5px;color:var(--muted);margin:6px 4px 4px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px;margin:2px 4px 8px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:50%}
.legend i.line{width:18px;height:2px;border-radius:2px}
.hit{fill:transparent;cursor:default}
.tip{position:fixed;z-index:20;pointer-events:none;display:none;max-width:340px;background:var(--surface);
color:var(--text);border:1px solid var(--border);border-radius:10px;padding:8px 11px;font-size:13px;line-height:1.45;
box-shadow:0 4px 14px rgba(0,0,0,.14)}
ul.tree,ul.tree ul{list-style:none;margin:0;padding:0}
ul.tree ul{margin-left:22px;padding-left:16px;border-left:2px solid var(--border)}
ul.tree li{position:relative;margin:8px 0}
ul.tree ul>li::before{content:"";position:absolute;left:-16px;top:20px;width:14px;border-top:2px solid var(--border)}
.node{display:inline-block;background:var(--surface);border:1px solid var(--border);border-radius:10px;
padding:7px 12px;box-shadow:var(--shadow);min-width:260px;max-width:100%}
.node .c{font-weight:600;font-size:14.5px}
.node .m{font-size:13px;color:var(--muted);font-variant-numeric:tabular-nums}
.node.leaf{border-left:5px solid var(--border)}
.node.leaf.hi{border-left-color:var(--warm);background:var(--warm-soft)}
.node.leaf.lo{border-left-color:var(--accent)}
.rbar{display:inline-block;vertical-align:middle;width:120px;height:9px;background:var(--code);border-radius:5px;
position:relative;margin-left:8px;overflow:visible}
.rbar>b{position:absolute;left:0;top:0;bottom:0;border-radius:5px;background:var(--warm)}
.rbar>b.lo{background:var(--accent)}
.rbar>s{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--text);opacity:.55}
.hbars{display:grid;gap:7px;margin:12px 0}
.hb{display:grid;grid-template-columns:minmax(150px,240px) 1fr 64px;gap:10px;align-items:center;font-size:14px}
.hb .t{height:16px;background:var(--code);border-radius:4px;overflow:hidden}
.hb .t>span{display:block;height:100%;background:var(--s1);border-radius:0 4px 4px 0}
.hb .v{text-align:right;font-variant-numeric:tabular-nums}
tr.sel td{background:var(--warm-soft)}
.ex td,.ex th{font-size:13px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 14px;font-size:14px}
.kv dt{color:var(--muted)}.kv dd{margin:0}
.step b:not(:first-child){display:inline;margin:0}
.chart svg .lbl{paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}
.rbar>b.mid{background:var(--axis)}
"""

TIP_JS = r"""
(function(){var tip=document.createElement('div');tip.className='tip';document.body.appendChild(tip);
function show(t,x,y){tip.innerHTML=t.getAttribute('data-tip');tip.style.display='block';
var w=tip.offsetWidth,h=tip.offsetHeight,X=x+14,Y=y+14;if(X+w>innerWidth-8)X=x-w-14;if(Y+h>innerHeight-8)Y=y-h-14;
tip.style.left=X+'px';tip.style.top=Y+'px'}
document.addEventListener('mousemove',function(e){var t=e.target.closest&&e.target.closest('[data-tip]');
if(t)show(t,e.clientX,e.clientY);else tip.style.display='none'});
document.addEventListener('focusin',function(e){var t=e.target.closest&&e.target.closest('[data-tip]');
if(t){var r=t.getBoundingClientRect();show(t,r.right,r.top)}});
document.addEventListener('focusout',function(){tip.style.display='none'});})();
"""


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def load():
    settings = E.load_settings()
    raw, dev = T.load_development(settings)
    specs, meta = T.candidate_grid()
    cfg = json.loads((T.OUT / "experiment_config.json").read_text(encoding="utf-8"))
    if cfg["split_sha256_lf"] != T.SPLIT_SHA256_LF or cfg.get("holdout_used") is not False:
        raise ValueError("experiment_config.json baska bir split'e ait; once huseyin_tree_v2.py'yi calistirin.")
    if json.loads(json.dumps(specs)) != cfg["candidates"]:
        raise ValueError("Aday izgarasi degismis; once huseyin_tree_v2.py'yi calistirin.")
    R = {}
    for arm in T.ARMS:
        o = T.OUT / arm
        sel = json.loads((o / "selection.json").read_text(encoding="utf-8"))
        fin = sel["final"]
        R[arm] = {"sel": sel,
                  "summ": pd.read_csv(o / "cv_summary.csv", index_col=0),
                  "scores": pd.read_csv(o / "cv_scores.csv"),
                  "oof": pd.read_csv(o / "oof_predictions.csv"),
                  "rules": pd.read_csv(o / f"rules_{fin}.csv"),
                  "imp": pd.read_csv(o / f"importance_{fin}.csv", index_col=0)["importance"]}
        if set(R[arm]["oof"].candidate) != {fin}:
            raise ValueError(f"{arm}: oof_predictions.csv secilen adaya ait degil")
    paired = pd.read_csv(T.OUT / "paired_comparison.csv")
    return settings, raw, dev, specs, meta, cfg, R, paired


def refit(arm, raw, dev, spec, settings, saved_rules, saved_sel):
    """Secilen agaci development'in tamaminda yeniden egitir ve kayitli ciktilarla ayni oldugunu kontrol eder."""
    X, y = T.full_dev_data(arm, raw, dev, settings)
    model, _, cols = T.fit_predict(X, y, X, spec, settings)
    if not isinstance(model, CartModel):
        raise TypeError("Agac cizimi sadece CART icin yazildi.")
    if model.n_leaves != saved_sel["full_dev"]["n_leaves"] or model.depth != saved_sel["full_dev"]["depth"]:
        raise AssertionError(f"{arm}: yeniden egitilen agac kayitli secimle ayni degil")
    rr = T._rules_on_original(model, X[cols].reset_index(drop=True), pd.Series(y), "Serious")
    a = sorted(zip(rr["rule"], rr["support_n"]))
    b = sorted(zip(saved_rules["rule"], saved_rules["support_n"]))
    if a != b:
        raise AssertionError(f"{arm}: yaprak kurallari kayitli rules_*.csv ile ayni degil")
    return model, X[cols], np.asarray(y)


def tree_struct(model: CartModel, X: pd.DataFrame, y: np.ndarray):
    """Her dugum: kosul yolu, orneklem, agirliksiz ciddi orani."""
    Xe = model.encoder.transform(X)
    path = model.tree.decision_path(Xe).tocsc()
    yb = (y == "Serious").astype(float)
    n = np.asarray(path.sum(axis=0)).ravel()
    s = path.T.dot(yb)
    t = model.tree.tree_

    def build(node, conds):
        d = {"node": int(node), "conds": conds, "n": int(n[node]), "rate": float(s[node] / n[node]),
             "pred": str(model.classes_[int(np.argmax(t.value[node][0]))])}
        if t.children_left[node] == -1:
            d["leaf"] = True
            return d
        f, v = model.onehot_pairs[t.feature[node]]
        d["split"] = (f, v)
        d["children"] = [build(t.children_right[node], conds + [(f, "=", v)]),   # kosul dogru
                         build(t.children_left[node], conds + [(f, "!=", v)])]   # kosul yanlis
        return d
    return build(0, [])


def leaves_of(node):
    if node.get("leaf"):
        return [node]
    return [lf for c in node["children"] for lf in leaves_of(c)]


def val_tr(v: str) -> str:
    return {"Missing": "kayıtsız (Missing)"}.get(v, v)


def cond_tr(f: str, op: str, v: str) -> str:
    """Tek kosul -> sade Turkce. Kaza kolunun 0/1 sutunlari "A=v" adinda, degerleri "1"/"0"."""
    if "=" in f and v in ("0", "1"):
        col, val = f.split("=", 1)
        has = (op == "=") == (v == "1")
        return (f"en az bir satırda {COLN.get(col, col)} = {val_tr(val)}" if has
                else f"hiçbir satırda {COLN.get(col, col)} = {val_tr(val)} değil")
    name = COLN.get(f, f)
    return f"{name} = {val_tr(v)}" if op == "=" else f"{name} ≠ {val_tr(v)}"


def path_tr(conds) -> str:
    """Yol kosullarini sutun basina birlestirir: "≠ 1" ve "≠ 2" -> "1 ve 2 değil"."""
    if not conds:
        return "Hepsi"
    by, order = {}, []
    for f, op, v in conds:
        if f not in by:
            by[f] = {"eq": None, "neq": []}
            order.append(f)
        if op == "=":
            by[f]["eq"] = v
        else:
            by[f]["neq"].append(v)
    out = []
    for f in order:
        d = by[f]
        if d["eq"] is not None:
            out.append(cond_tr(f, "=", d["eq"]))
        elif len(d["neq"]) == 1:
            out.append(cond_tr(f, "!=", d["neq"][0]))
        else:
            out.append(f"{COLN.get(f, f)} {' ve '.join(val_tr(v) for v in sorted(d['neq']))} değil")
    return " <b>ve</b> ".join(esc(x) for x in out)


# -----------------------------------------------------------------------------
# HTML parcaciklari
# -----------------------------------------------------------------------------
def tip_attr(html_text: str, focus: bool = True) -> str:
    return f' data-tip="{esc(html_text)}"' + (' tabindex="0"' if focus else "")


def rbar(rate: float, base: float, vmax: float = 0.4) -> str:
    w = min(rate / vmax, 1) * 100
    cls = " class='mid'" if abs(rate - base) < 1e-9 else ("" if rate > base else " class='lo'")
    return f"<span class='rbar'><b{cls} style='width:{w:.1f}%'></b><s style='left:{min(base / vmax, 1) * 100:.1f}%'></s></span>"


def tree_html(root, base: float, unit: str) -> str:
    def node_html(d, first=False):
        if first:
            c = f"Bütün {unit}lar"
        else:
            f, op, v = d["conds"][-1]
            c = esc(cond_tr(f, op, v))
        cls = "node"
        tag = ""
        if d.get("leaf"):
            cls += " leaf " + ("hi" if d["rate"] >= base else "lo")
            tag = f" · <b>yaprak, karar: {'ciddi' if d['pred'] == 'Serious' else 'hafif'}</b>"
        m = (f"{n_(d['n'])} {unit} · ciddi oranı <b>{pct(d['rate'], 1)}</b>{rbar(d['rate'], base)}{tag}")
        inner = f"<div class='{cls}'><div class='c'>{c}</div><div class='m'>{m}</div></div>"
        if d.get("leaf"):
            return f"<li>{inner}</li>"
        return f"<li>{inner}<ul>{''.join(node_html(ch) for ch in d['children'])}</ul></li>"
    return f"<ul class='tree'>{node_html(root, first=True)}</ul>"


def leaf_table(root, base: float, unit: str) -> str:
    lv = sorted(leaves_of(root), key=lambda d: (-d["rate"], -d["n"]))
    rows = []
    for i, d in enumerate(lv, 1):
        rows.append([str(i), path_tr(d["conds"]), n_(d["n"]), f"{pct(d['rate'], 1)}{rbar(d['rate'], base)}",
                     num(d["rate"] / base), "ciddi" if d["pred"] == "Serious" else "hafif"])
    return table(["#", "Yaprak (koşullar)", unit.capitalize(), "Ciddi oranı", "Lift", "Ağacın kararı (eşik 0,5)"],
                 rows, num_cols=(0, 2, 4))


def importance_bars(imp: pd.Series) -> str:
    imp = imp[imp > 0].sort_values(ascending=False)
    top = float(imp.iloc[0])
    out = []
    for f, v in imp.items():
        if "=" in f:
            col, val = f.split("=", 1)
            nm = f"{COLN.get(col, col)} = {val_tr(val)} (0/1)"
        else:
            nm = COLN.get(f, f)
        out.append(f"<div class='hb'{tip_attr(f'<b>{esc(nm)}</b><br>önem {num(v, 3)}')}><span>{esc(nm)}</span>"
                   f"<span class='t'><span style='width:{v / top * 100:.1f}%'></span></span><span class='v'>{num(v, 3)}</span></div>")
    return f"<div class='hbars'>{''.join(out)}</div>"


def axis_ticks_y(lo, hi, step):
    i0, i1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return [round(i * step, 6) for i in range(i0, i1 + 1)]


def candidate_svg(summ: pd.DataFrame, key: str, sel: dict, k: int, specs: dict, meta: dict) -> str:
    """Her aday: x = yaprak sayisi (log), y = kendi birimindeki ortalama CV ROC-AUC. 1-SE bandi golgeli."""
    W, H, ml, mr, mt, mb = 720, 380, 60, 24, 18, 50
    pw, ph = W - ml - mr, H - mt - mb
    m, sd = summ[f"{key}_mean"], summ[f"{key}_std"]
    lo = math.floor((m.min() - 0.005) * 100) / 100
    hi = math.ceil((m.max() + 0.005) * 100) / 100
    xmax = min(v for v in (3, 10, 30, 100, 300, 1000, 3000, 10000, 30000) if v >= summ.n_leaves.max())

    def sx(v):
        return ml + math.log10(max(v, 1)) / math.log10(xmax) * pw

    def sy(v):
        return mt + (hi - v) / (hi - lo) * ph
    thr, best, fin = sel["one_se_threshold"], sel["best_by_metric"], sel["final"]
    g = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Adaylar: yaprak sayısı ve ROC-AUC'>",
         f"<rect x='{ml}' y='{sy(hi):.1f}' width='{pw}' height='{sy(thr) - sy(hi):.1f}' fill='var(--band)'/>"]
    for v in axis_ticks_y(lo, hi, 0.01):
        g.append(f"<line x1='{ml}' x2='{W - mr}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='var(--grid)'/>"
                 f"<text x='{ml - 8}' y='{sy(v) + 4:.1f}' text-anchor='end'>{num(v, 2)}</text>")
    for v in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000):
        if v <= xmax:
            g.append(f"<line x1='{sx(v):.1f}' x2='{sx(v):.1f}' y1='{mt}' y2='{H - mb}' stroke='var(--grid)'/>"
                     f"<text x='{sx(v):.1f}' y='{H - mb + 18}' text-anchor='middle'>{n_(v)}</text>")
    g.append(f"<line x1='{ml}' x2='{W - mr}' y1='{sy(thr):.1f}' y2='{sy(thr):.1f}' stroke='var(--s1)' stroke-dasharray='5 4'/>"
             f"<text x='{W - mr - 4}' y='{sy(thr) - 6:.1f}' text-anchor='end'>1-SE eşiği {num(thr, 4)}</text>")
    g.append(f"<text x='{ml + pw / 2}' y='{H - 8}' text-anchor='middle'>Yaprak sayısı (development'ın tamamında, log ölçek)</text>"
             f"<text transform='translate(14 {mt + ph / 2}) rotate(-90)' text-anchor='middle'>Ortalama ROC-AUC (10 fold)</text>")
    labels = [(fin, "seçilen")] + ([(best, "en yüksek ortalama")] if best != fin else [])
    for j, (c, lab) in enumerate(labels):   # etiketler sol alttaki bos alanda; noktaya ince bir cizgi
        x, y = sx(summ.loc[c, "n_leaves"]), sy(m[c])
        tx, ty = ml + 12, H - mb - 14 - 20 * (len(labels) - 1 - j)
        g.append(f"<line x1='{x:.1f}' y1='{y + 6:.1f}' x2='{tx + 60:.1f}' y2='{ty - 13:.1f}' stroke='var(--axis)' stroke-width='1'/>"
                 f"<text class='lbl' x='{tx:.1f}' y='{ty:.1f}'>{lab}: {esc(c)} ({n_(summ.loc[c, 'n_leaves'])} yaprak, {num(m[c], 4)})</text>")
    pts = {}
    for c in summ.index:   # ayni noktadaki adaylar tek isarette, ipucunda hepsi
        pts.setdefault((int(summ.loc[c, "n_leaves"]), round(float(m[c]), 6)), []).append(c)
    for (nl, mv), cs in sorted(pts.items(), key=lambda kv: (fin in kv[1], best in kv[1])):
        x, y = sx(nl), sy(mv)
        is_f = fin in cs
        tip = "<br><br>".join(
            f"<b>{esc(c)}</b><br>{esc(meta[c][0])}<br>yaprak {n_(nl)}<br>ROC-AUC {num(m[c], 4)} ± {num(sd[c], 3)}<br>"
            f"{'1-SE bandında' if m[c] >= thr else '1-SE bandının dışında'}"
            + ("<br><b>seçilen</b>" if c == fin else "") + ("<br><b>en yüksek ortalama</b>" if c == best else "") for c in cs)
        if len(cs) > 1:
            tip = f"<i>{len(cs)} aday aynı noktada</i><br><br>" + tip
        g.append(f"<g{tip_attr(tip)}><circle cx='{x:.1f}' cy='{y:.1f}' r='{7 if is_f else 5}' fill='{'var(--s2)' if is_f else 'var(--s1)'}' "
                 f"stroke='var(--surface)' stroke-width='2'/><circle class='hit' cx='{x:.1f}' cy='{y:.1f}' r='11'/></g>")
    g.append("</svg>")
    legend = ("<div class='legend'><span><i style='background:var(--s2)'></i>seçilen aday</span>"
              "<span><i style='background:var(--s1)'></i>diğer adaylar</span>"
              "<span><i style='background:var(--band);border-radius:2px'></i>1-SE bandı (en yüksek ortalamanın bir standart hatası içi)</span></div>")
    return f"<div class='chart'>{legend}{''.join(g)}</div>"


def candidate_table(summ: pd.DataFrame, key: str, sel: dict, meta: dict) -> str:
    thr = sel["one_se_threshold"]
    s = summ.sort_values(f"{key}_mean", ascending=False)
    rows = []
    for c, r in s.iterrows():
        nm = f"<b>{esc(c)}</b>" if c == sel["final"] else esc(c)
        rows.append([nm, esc(meta[c][0]), f"{esc(meta[c][1])} = {esc(meta[c][2])}", n_(r.n_leaves),
                     f"{num(r.row_roc_auc_mean, 4 if key == 'row_roc_auc' else 3)} ± {num(r.row_roc_auc_std, 3)}",
                     f"{num(r.acc_roc_auc_mean, 4 if key == 'acc_roc_auc' else 3)} ± {num(r.acc_roc_auc_std, 3)}",
                     pct(r.acc_recall_at_fpr30_mean, 1), "✓" if r[f"{key}_mean"] >= thr else ""])
    t = table(["Aday", "Aile", "Ayar", "Yaprak", "ROC-AUC satır", "ROC-AUC kaza", "Yakalama @ %30 y.a. (kaza)", "1-SE bandı"],
              rows, num_cols=(3, 4, 5, 6))
    return t.replace(f"<tr><td class=''><b>{esc(sel['final'])}</b>", f"<tr class='sel'><td class=''><b>{esc(sel['final'])}</b>")


def roc_points(y_bin: np.ndarray, score: np.ndarray):
    fpr, tpr, thr = roc_curve(y_bin, score, drop_intermediate=False)
    return fpr, tpr, thr


def roc_svg(curves, unit_note: str, mark=0.30) -> str:
    """curves: [{name, var, y, score, unit}] -> ROC egrileri; her kose = bir yaprak grubu daha isaretlendi."""
    W, H, ml, mr, mt, mb = 720, 520, 60, 24, 14, 50
    pw, ph = W - ml - mr, H - mt - mb

    def sx(v):
        return ml + v * pw

    def sy(v):
        return mt + (1 - v) * ph
    g = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='ROC eğrileri'>"]
    for v in np.linspace(0, 1, 6):
        g.append(f"<line x1='{sx(v):.1f}' x2='{sx(v):.1f}' y1='{mt}' y2='{H - mb}' stroke='var(--grid)'/>"
                 f"<line x1='{ml}' x2='{W - mr}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='var(--grid)'/>"
                 f"<text x='{sx(v):.1f}' y='{H - mb + 18}' text-anchor='middle'>{pct(v)}</text>"
                 f"<text x='{ml - 8}' y='{sy(v) + 4:.1f}' text-anchor='end'>{pct(v)}</text>")
    g.append(f"<line x1='{sx(0)}' y1='{sy(0)}' x2='{sx(1)}' y2='{sy(1)}' stroke='var(--axis)' stroke-dasharray='4 4'/>"
             f"<text x='{sx(0.62):.1f}' y='{sy(0.55):.1f}' transform='rotate(-{math.degrees(math.atan(ph / pw)):.1f} {sx(0.62):.1f} {sy(0.55):.1f})'>rastgele tahmin</text>"
             f"<line x1='{sx(mark):.1f}' x2='{sx(mark):.1f}' y1='{mt}' y2='{H - mb}' stroke='var(--axis)' stroke-dasharray='2 3'/>"
             f"<text x='{sx(mark) + 5:.1f}' y='{sy(0.04):.1f}'>{pct(mark)} yanlış alarm</text>"
             f"<text x='{ml + pw / 2}' y='{H - 8}' text-anchor='middle'>Yanlış alarm oranı (hafif olanların yüzde kaçı işaretlendi)</text>"
             f"<text transform='translate(14 {mt + ph / 2}) rotate(-90)' text-anchor='middle'>Yakalanan ciddi oranı</text>")
    legend = []
    for c in curves:
        fpr, tpr, thr = roc_points(c["y"], c["score"])
        P, N = int(c["y"].sum()), int((1 - c["y"]).sum())
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(fpr, tpr))
        g.append(f"<polyline points='{pts}' fill='none' stroke='var({c['var']})' stroke-width='2' stroke-linejoin='round'/>")
        for i in range(1, len(fpr) - 1):   # gorunmez isaret alanlari: uzerine gelince sayilar
            tip = (f"<b>{esc(c['name'])}</b><br>skoru ≥ {num(thr[i], 4)} olan {c['unit']}lar işaretlenince:<br>"
                   f"yanlış alarm {pct(fpr[i], 1)} ({n_(round(fpr[i] * N))}/{n_(N)})<br>"
                   f"yakalanan ciddi {pct(tpr[i], 1)} ({n_(round(tpr[i] * P))}/{n_(P)})")
            g.append(f"<circle class='hit'{tip_attr(tip, focus=False)} cx='{sx(fpr[i]):.1f}' cy='{sy(tpr[i]):.1f}' r='7'/>")
        t30 = float(np.interp(mark, fpr, tpr))
        tip = f"<b>{esc(c['name'])}</b><br>{pct(mark)} yanlış alarmda yakalanan ciddi: {pct(t30, 1)} (birleştirilmiş tahminler)"
        g.append(f"<g{tip_attr(tip)}><circle cx='{sx(mark):.1f}' cy='{sy(t30):.1f}' r='5.5' fill='var({c['var']})' "
                 f"stroke='var(--surface)' stroke-width='2'/><circle class='hit' cx='{sx(mark):.1f}' cy='{sy(t30):.1f}' r='11'/></g>")
        legend.append(f"<span><i class='line' style='background:var({c['var']})'></i>{esc(c['name'])} "
                      f"(AUC {num(roc_auc_score(c['y'], c['score']), 3)}; {pct(mark)} yanlış alarmda yakalama "
                      f"{pct(float(np.interp(mark, *roc_points(c['y'], c['score'])[:2])), 1)})</span>")
    g.append("</svg>")
    return (f"<div class='chart'><div class='legend'>{''.join(legend)}</div>{''.join(g)}"
            f"<p class='cap'>{unit_note} 10 fold'un test tahminleri birleştirilerek çizildi; her fold'un ağacı biraz farklı olduğu için "
            "eğride çok sayıda küçük adım var. Bu yüzden lejanttaki AUC ve %30'daki yakalama, tablodaki fold ortalamalarından biraz "
            "farklı. Eğrinin üzerine gelince o noktadaki sayılar görünüyor; noktalar %30 yanlış alarmdaki değer.</p></div>")


def fold_svg(series, ylab: str) -> str:
    """series: [{name, var, values(10)}] -> fold basina nokta grafigi."""
    W, H, ml, mr, mt, mb = 720, 300, 60, 20, 14, 46
    pw, ph = W - ml - mr, H - mt - mb
    allv = np.concatenate([np.asarray(s["values"]) for s in series])
    lo = math.floor((allv.min() - 0.005) * 50) / 50
    hi = math.ceil((allv.max() + 0.005) * 50) / 50
    k = len(series[0]["values"])

    def sx(i):
        return ml + (i + 0.5) / k * pw

    def sy(v):
        return mt + (hi - v) / (hi - lo) * ph
    g = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Fold başına sonuçlar'>"]
    for v in axis_ticks_y(lo, hi, 0.02):
        g.append(f"<line x1='{ml}' x2='{W - mr}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='var(--grid)'/>"
                 f"<text x='{ml - 8}' y='{sy(v) + 4:.1f}' text-anchor='end'>{num(v, 2)}</text>")
    for i in range(k):
        g.append(f"<text x='{sx(i):.1f}' y='{H - mb + 18}' text-anchor='middle'>{i + 1}</text>")
    g.append(f"<text x='{ml + pw / 2}' y='{H - 6}' text-anchor='middle'>Test fold'u</text>"
             f"<text transform='translate(14 {mt + ph / 2}) rotate(-90)' text-anchor='middle'>{esc(ylab)}</text>")
    off = np.linspace(-9, 9, len(series)) if len(series) > 1 else [0]
    for s, o in zip(series, off):
        mean = float(np.mean(s["values"]))
        g.append(f"<line x1='{ml}' x2='{W - mr}' y1='{sy(mean):.1f}' y2='{sy(mean):.1f}' stroke='var({s['var']})' "
                 f"stroke-dasharray='5 4' opacity='.8'/>")
        for i, v in enumerate(s["values"]):
            tip = f"<b>{esc(s['name'])}</b><br>fold {i + 1}: {num(v, 3)}<br>ortalama {num(mean, 3)}"
            g.append(f"<g{tip_attr(tip)}><circle cx='{sx(i) + o:.1f}' cy='{sy(v):.1f}' r='5' fill='var({s['var']})' "
                     f"stroke='var(--surface)' stroke-width='2'/><circle class='hit' cx='{sx(i) + o:.1f}' cy='{sy(v):.1f}' r='10'/></g>")
    g.append("</svg>")
    legend = "".join(f"<span><i style='background:var({s['var']})'></i>{esc(s['name'])} (ortalama {num(np.mean(s['values']), 3)}, "
                     f"kesikli çizgi)</span>" for s in series)
    return f"<div class='chart'><div class='legend'>{legend}</div>{''.join(g)}</div>"


def block_svg(shares: pd.Series, overall: float) -> str:
    W, H, ml, mr, mt, mb = 720, 260, 56, 20, 14, 46
    pw, ph = W - ml - mr, H - mt - mb
    hi = math.ceil(shares.max() * 20) / 20
    k = len(shares)
    bw = pw / k

    def sy(v):
        return mt + (hi - v) / hi * ph
    g = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Dosya bloklarına göre yaşı kayıtsız oranı'>"]
    for v in axis_ticks_y(0, hi, 0.05):
        g.append(f"<line x1='{ml}' x2='{W - mr}' y1='{sy(v):.1f}' y2='{sy(v):.1f}' stroke='var(--grid)'/>"
                 f"<text x='{ml - 8}' y='{sy(v) + 4:.1f}' text-anchor='end'>{pct(v)}</text>")
    for i, (b, v) in enumerate(shares.items()):
        x = ml + i * bw + 2
        g.append(f"<g{tip_attr(f'<b>Blok {b + 1}</b><br>yaşı kayıtsız satır: {pct(v, 1)}')}>"
                 f"<path d='M{x:.1f},{sy(0):.1f} V{sy(v) + 4:.1f} q0,-4 4,-4 H{x + bw - 8:.1f} q4,0 4,4 V{sy(0):.1f} Z' fill='var(--s1)'/>"
                 f"<rect class='hit' x='{x:.1f}' y='{mt}' width='{bw - 4:.1f}' height='{ph}'/></g>"
                 f"<text x='{x + (bw - 4) / 2:.1f}' y='{H - mb + 18}' text-anchor='middle'>{b + 1}</text>")
    g.append(f"<line x1='{ml}' x2='{W - mr}' y1='{sy(overall):.1f}' y2='{sy(overall):.1f}' stroke='var(--text)' stroke-dasharray='4 4' opacity='.6'/>"
             f"<text x='{W - mr - 4}' y='{sy(overall) - 6:.1f}' text-anchor='end'>genel {pct(overall)}</text>"
             f"<text x='{ml + pw / 2}' y='{H - 6}' text-anchor='middle'>Ham dosya sırasına göre 10 eşit blok (development satırları)</text>"
             f"<text transform='translate(14 {mt + ph / 2}) rotate(-90)' text-anchor='middle'>Yaşı kayıtsız</text></svg>")
    return f"<div class='chart'>{''.join(g)}</div>"


def spuan(x, d=1) -> str:
    """Iki oran arasindaki fark, yuzde puan olarak: -0,054 -> "−5,4 puan"."""
    return ("−" if x < 0 else "+") + num(abs(x) * 100, d) + " puan"


def fmtm(metric, v) -> str:
    return pct(v, 1) if "recall" in metric else num(v, 3)


def fmtd(metric, d, se) -> str:
    if "recall" in metric:
        return f"{spuan(d, 2)} ± {num(se * 100, 2)}"
    return f"{'−' if d < 0 else '+'}{num(abs(d), 4)} ± {num(se, 4)}"


def stat(v, label) -> str:
    return f"<div class='stat'><div class='v'>{v}</div><div class='l'>{label}</div></div>"


def page(title, eyebrow, lead, stats, toc, body) -> str:
    return f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>{CSS}{PAGE_CSS}</style></head><body><main>
<header class="hero"><p class="eyebrow">{eyebrow}</p><h1>{esc(title)}</h1><p class="lead">{lead}</p></header>
<div class="stats">{''.join(stats)}</div>
<nav class="toc"><b>İçindekiler</b><ol>{''.join(f"<li><a href='#{a}'>{t}</a></li>" for a, t in toc)}</ol></nav>
{body}
<script>{TIP_JS}</script></main></body></html>"""


# -----------------------------------------------------------------------------
# Hesaplar
# -----------------------------------------------------------------------------
def accident_scores(arm, R, dev):
    """Kaza duzeyinde (y, skor): row kolunda kazanin satirlarinin en yuksek skoru."""
    oof = R[arm]["oof"]
    y_acc = T.accident_target(dev.target.to_numpy(), dev.accident_id.to_numpy())
    if T.unit_of(arm) == "row":
        acc_of_row = pd.Series(dev.accident_id.to_numpy(), index=dev.row_id.to_numpy())
        s = oof.assign(acc=acc_of_row.loc[oof.id].to_numpy()).groupby("acc").p_serious.max()
    else:
        s = oof.set_index("id").p_serious
    s = s.sort_index()
    if not s.index.equals(y_acc.index):
        raise AssertionError(f"{arm}: OOF kaza kimlikleri development kazalariyla ayni degil")
    return (y_acc.to_numpy() == "Serious").astype(int), s.to_numpy()


def row_scores(R, dev):
    oof = R["row"]["oof"].set_index("id").p_serious.sort_index()
    y = pd.Series(dev.target.to_numpy(), index=dev.row_id.to_numpy()).sort_index()
    if not oof.index.equals(y.index):
        raise AssertionError("row: OOF satir kimlikleri development satirlariyla ayni degil")
    return (y.to_numpy() == "Serious").astype(int), oof.to_numpy()


def nv1_top(R, raw, dev):
    """Fold basina: "tek arac" grubunun yanlis alarm / yakalama noktasi (satir ve kaza duzeyinde) ve her kolun en riskli
    grubunun bu grup olup olmadigi (ayni FPR ve TPR)."""
    nv1_row = raw[NV].iloc[dev.row_id].astype(str).eq("1").to_numpy()
    d = pd.DataFrame({"acc": dev.accident_id.to_numpy(), "fold": dev.inner_fold.to_numpy(), "nv1": nv1_row,
                      "ser": dev.target.eq("Serious").to_numpy()})
    a = d.groupby("acc").agg(fold=("fold", "first"), nv1=("nv1", "first"), ser=("ser", "any"))
    if (d.groupby("acc").nv1.nunique() > 1).any():
        raise AssertionError("arac sayisi bir kazanin icinde degisiyor")
    ref = {}
    for unit, t in (("row", d), ("acc", a)):
        g = t.groupby("fold")
        ref[unit] = pd.DataFrame({"fpr": g.apply(lambda x: x.loc[~x.ser, "nv1"].mean()),
                                  "tpr": g.apply(lambda x: x.loc[x.ser, "nv1"].mean())}).sort_index()
    out = {"ref": ref}
    for arm in T.ARMS:
        sc = R[arm]["scores"]
        sc = sc[sc.candidate == R[arm]["sel"]["final"]].set_index("fold").sort_index()
        out[arm] = {u: (np.isclose(sc[f"{u}_top_group_fpr"], ref[u].fpr.to_numpy(), rtol=0, atol=1e-4)
                        & np.isclose(sc[f"{u}_top_group_tpr"], ref[u].tpr.to_numpy(), rtol=0, atol=1e-4)) for u in ("row", "acc")}
    return out


def final_row(R, arm):
    return R[arm]["summ"].loc[R[arm]["sel"]["final"]]


def fold_values(R, arm, metric):
    sc = R[arm]["scores"]
    return sc[sc.candidate == R[arm]["sel"]["final"]].sort_values("fold")[metric].to_numpy()


def pr(paired, a, b, metric):
    r = paired[(paired.a == a) & (paired.b == b) & (paired.metric == metric)]
    if len(r) != 1:
        raise KeyError((a, b, metric))
    return r.iloc[0]


def example_accident(raw, dev, settings):
    """Anlatim icin tipik bir ornek kaza: 3 satirli, 3 aracli, satirlarin siddeti ayni, surucu yaslari farkli (biri kayitsiz)."""
    rdev = raw.iloc[dev.row_id]
    prep = E.FoldPreprocessor(settings).fit(rdev)
    X = prep.transform(rdev).reset_index(drop=True)
    acc = dev.accident_id.to_numpy()
    cnt = pd.Series(acc).value_counts()
    nv = raw[NV].iloc[dev.row_id].astype(int).to_numpy()
    rules = [lambda tg, ages, idx: tg.nunique() == 1 and nv[idx[0]] == len(idx) and "Missing" in set(ages) and ages.nunique() == 3,
             lambda tg, ages, idx: tg.nunique() == 1 and nv[idx[0]] == len(idx) and ages.nunique() >= 2,
             lambda tg, ages, idx: True]
    feat = T.AccidentFeatures().fit(X)
    for rule in rules:
        for a in sorted(cnt[cnt == 3].index):
            idx = np.where(acc == a)[0]
            tg = dev.target.iloc[idx]
            if rule(tg, X[AGE].iloc[idx], idx):
                one = feat.transform(X.iloc[idx], acc[idx])
                return {"accident_id": int(a), "rows": raw.iloc[dev.row_id.iloc[idx]], "X": X.iloc[idx],
                        "target": tg.to_numpy(), "acc_row": one.iloc[0], "n_features_row": X.shape[1],
                        "n_features_acc": one.shape[1]}
    raise AssertionError("Uygun ornek kaza bulunamadi")


def block_shares(raw, dev):
    r = raw.iloc[dev.row_id].reset_index(drop=True)
    unk = r[AGE].eq("Unknown")
    block = pd.qcut(dev.row_id.to_numpy(), 10, labels=False)
    return unk.groupby(block).mean(), float(unk.mean())


# -----------------------------------------------------------------------------
# Ortak bolumler
# -----------------------------------------------------------------------------
def setup_steps(dev, cfg, specs, unit_sentence) -> str:
    k = dev.inner_fold.nunique()
    return f"""<div class="steps">
<div class="step"><b>Veri ve split.</b> Split v2'nin development kısmı: {n_(len(dev))} satır, {n_(dev.accident_id.nunique())} kaza.
Holdout (test için ayrılan kısım) hiç kullanılmadı. Split kaza bazlı: bir kazanın bütün satırları aynı tarafta.</div>
<div class="step"><b>{k} fold'luk çapraz doğrulama.</b> Development {k} parçaya bölündü; her seferinde 9 parçada eğitip kalan 1 parçada
ölçtük. Parçalar kazaları bölmüyor ve şiddet oranları her parçada yaklaşık aynı. Böylece test edilen kazanın hiçbir satırı eğitimde
görülmemiş oluyor.</div>
<div class="step"><b>Ön işleme her fold'da yeniden.</b> Eksik değer doldurma ve gruplama (Ece'nin <code>FoldPreprocessor</code>'ı) sadece o
fold'un eğitim satırlarından öğrenildi. Test parçasından bilgi sızmadı.</div>
<div class="step"><b>{len(specs)} aday ağaç.</b> Azra'nın aday listesi aynen kullanıldı: CART (gini ve entropi, farklı budama ve derinlik
ayarları) ve ekibin C4.5'i (farklı budama düzeyleri). Sınıf dengesizliği için <code>class_weight=balanced</code>, karar eşiği 0,5.</div>
<div class="step"><b>1-SE kuralı ile seçim.</b> Her adayın {k} fold'daki ROC-AUC ortalaması hesaplandı. En yüksek ortalamadan bir standart
hata (std/√{k}) aşağısına kadar olan adaylar "istatistiksel olarak aynı iyi" sayıldı. Bunların içinden development'ın tamamında eğitilince
<b>en az yapraklı</b> (en sade) olan seçildi. {unit_sentence}</div>
<div class="step"><b>İki birimde ölçüm.</b> Her ağaç hem satır hem kaza düzeyinde ölçüldü ki satır ve kaza bazlı ağaçlar
karşılaştırılabilsin: satır ağacının bir kaza için skoru = o kazanın satırlarından en yüksek olanı ("bir satır bile riskliyse kaza
riskli"); kaza ağacının bir satır için skoru = satırın kazasının skoru.</div></div>"""


def metrics_explainer() -> str:
    return """<details><summary>Metrikler ne anlatıyor? (kısa sözlük)</summary><ul>
<li><b>ROC-AUC:</b> Rastgele bir ciddi ve bir hafif örnek alınca, modelin ciddi olana daha yüksek skor verme olasılığı. 0,5 = yazı tura,
1 = mükemmel. Eşik seçmeden modelin sıralama gücünü ölçer.</li>
<li><b>Yanlış alarm oranı (FPR):</b> Hafif olanların yüzde kaçını yanlışlıkla "ciddi" diye işaretledik.</li>
<li><b>Yakalama (recall, TPR):</b> Gerçekten ciddi olanların yüzde kaçını işaretledik.</li>
<li><b>Yakalama @ %30 yanlış alarm:</b> Yanlış alarmı %30'da tuttuğumuzda yakaladığımız ciddi oranı. Farklı ağaçları "aynı sayıda yanlış
alarm" koşulunda karşılaştırmak için. Ağaçların az yaprağı olduğu için tam %30'a, sınırdaki yaprağın bir kısmını işaretleyerek (ROC
noktaları arasında doğrusal ara değerle) varılıyor. Sınır her test parçasının kendi etiketleriyle ayarlandığı için değer hafif
iyimser; kullanılabilir bir eşik değil, ağaçları karşılaştırma ölçüsü.</li>
<li><b>En riskli grup:</b> Sadece ağacın en yüksek skorlu yaprağı işaretlenince varılan yanlış alarm / yakalama noktası.</li>
<li><b>Lift:</b> Yaprağın ciddi oranı / genel ciddi oranı. 1'den büyükse ortalamadan riskli.</li></ul></details>"""


# -----------------------------------------------------------------------------
# Satir sayfasi
# -----------------------------------------------------------------------------
def row_page(F, R, dev, cfg, specs, meta, paired, trees, top) -> str:
    arm = "row"
    sel, summ = R[arm]["sel"], R[arm]["summ"]
    fin, s = sel["final"], final_row(R, arm)
    root, base = trees[arm]["root"], sel["full_dev"]["serious_rate"]
    lv = sorted(leaves_of(root), key=lambda d: -d["rate"])
    imp = R[arm]["imp"]
    k = dev.inner_fold.nunique()
    acc_s = final_row(R, "accident")
    p_ar = pr(paired, "row", "accident", "acc_roc_auc")
    p_ar_row = pr(paired, "row", "accident", "row_roc_auc")
    v1 = T.v1_reference()
    nv1_leaf = lv[0]
    serious_leaves = [d for d in lv if d["pred"] == "Serious"]
    under18 = any("Under 18" in r for r in R[arm]["rules"]["rule"])
    fam_in = {f: v for f, v in sel["families"].items()}
    rv = fold_values(R, arm, "row_roc_auc")

    # --- iddialar ----------------------------------------------------------------
    assert_claims(fin == "CART_gini_ccp_0p0015" and sel["full_dev"]["n_leaves"] == 10, "satir: secilen ve 10 yaprak")
    assert_claims(imp.index[0] == NV and imp.iloc[0] > 0.6, "satir: arac sayisi en onemli (>0,6)")
    assert_claims(nv1_leaf["conds"] == [(NV, "=", "1")], "satir: en riskli yaprak tek arac")
    assert_claims(not under18, "satir: v1'deki 18 yas alti yapragi yok")
    assert_claims(abs(p_ar.mean_diff_b_minus_a) < 2 * p_ar.se and abs(p_ar_row.mean_diff_b_minus_a) < 2 * p_ar_row.se,
                  "satir ve kaza kollari iki SE icinde")
    assert_claims(sel["best_by_metric"] != fin and summ.loc[sel["best_by_metric"], "n_leaves"] > sel["full_dev"]["n_leaves"],
                  "en yuksek ortalama baska ve daha buyuk agac")
    assert_claims(all(not summ.loc[c, "family"].startswith("C4.5") or summ.loc[c, "row_roc_auc_mean"] < sel["one_se_threshold"]
                      for c in summ.index), "C4.5 adaylarinin hicbiri 1-SE bandinda degil")
    assert_claims(any(c[0] == AGE and c[2] == "Missing" for d in lv for c in d["conds"]), "satir agacinda yas Missing bolunmesi var")
    assert_claims(5 <= top["row"]["row"].sum() < 10 and (top["ref"]["row"].fpr > 0.10).all(),
                  "satir: cogu fold'da en riskli grup tek arac; tek arac grubunun FPR'i %10'un ustunde")
    assert_claims(len(serious_leaves) == 2 and all((d["pred"] == "Serious") == (d["rate"] >= base) for d in lv),
                  "satir: iki yaprak 'ciddi'; karar = genel oranin ustu")

    toc = [("kisaca", "Kısaca"), ("nasil", "Ne yaptık?"), ("adaylar", "28 adayın hepsi ve seçim"),
           ("agac", "Seçilen ağaç"), ("onem", "Hangi değişkenler kullanılıyor?"), ("basari", "Ne kadar iyi?"),
           ("fold", "Fold'lar arasında ne kadar oynuyor?"), ("kiyas", "Önceki sürüm ve kaza bazlı ağaçla kıyas"),
           ("sinir", "Sınırlamalar"), ("dosya", "Dosyalar")]
    stats = [stat(f"{sel['full_dev']['n_leaves']} yaprak", f"Seçilen ağaç: <code>{esc(fin)}</code>"),
             stat(num(s.row_roc_auc_mean, 3), f"ROC-AUC, satır düzeyinde (± {num(s.row_roc_auc_std, 3)})"),
             stat(num(s.acc_roc_auc_mean, 3), f"ROC-AUC, kaza düzeyinde (± {num(s.acc_roc_auc_std, 3)})"),
             stat(pct(s.acc_recall_at_fpr30_mean), "ciddi kazaları yakalama, %30 yanlış alarmda (karşılaştırma ölçüsü)")]
    h = []
    gt = [d for d in lv if d["rate"] >= base]
    h.append(f"""<h2 id="kisaca">1. Kısaca</h2><div class="callout good"><ul>
<li>Bu sayfada <b>her satır (bir araç/sürücü) ayrı bir örnek</b>; hedef o satırın şiddeti (ciddi = Serious + Fatal). Development'ta
{n_(len(dev))} satır, ciddi oranı {pct(base, 1)}.</li>
<li>{len(specs)} aday ağaç, kazaları bölmeyen {k} fold'da denendi. 1-SE kuralı <b><code>{esc(fin)}</code></b>'i seçti:
{sel['full_dev']['n_leaves']} yapraklı, derinliği {sel['full_dev']['depth']} olan bir CART.</li>
<li>Ağacı belirleyen soru <b>"kazada tek araç mı var?"</b> (değişken önemi {num(imp.iloc[0], 2)}; bütün önemlerin toplamı 1). Tek araçlı satırlarda ciddi oranı
{pct(nv1_leaf['rate'], 1)}, genelin yaklaşık {num(nv1_leaf['rate'] / base, 1)} katı. Genel oranın üstünde kalan sadece {len(gt)} yaprak var.</li>
<li>Başarı sınırlı: rastgeleden belirgin şekilde iyi ama güçlü değil. Satır ROC-AUC {num(s.row_roc_auc_mean, 3)}, kaza ROC-AUC
{num(s.acc_roc_auc_mean, 3)}. Yanlış alarm oranı %30 iken ciddi kazaları yakalama oranı yaklaşık {pct(s.acc_recall_at_fpr30_mean)}
(karşılaştırma ölçüsü, hafif iyimser).</li>
<li>Kaza bazlı ağaçla aynı fold'larda karşılaştırınca fark istatistiksel olarak ayırt edilemiyor (kaza ROC-AUC farkı
{num(p_ar.mean_diff_b_minus_a, 4)} ± {num(p_ar.se, 4)}).</li></ul></div>""")

    h.append(f"""<h2 id="nasil">2. Ne yaptık?</h2>
<p>Amaç, yeni (kaza bazlı) split'te karar ağacını <b>yeniden seçmek</b>. Eski seçim (Azra'nın) v1 split'te yapılmıştı ve orada aynı kazanın
satırları hem eğitimde hem testte olabiliyordu. Bu sayfa <b>satır bazlı</b> kolu anlatıyor; kaza bazlı kol ayrı bir sayfada.</p>
{setup_steps(dev, cfg, specs, "Satır bazlı ağaçta seçim satır düzeyindeki ROC-AUC ile yapıldı.")}
{metrics_explainer()}""")

    fam_rows = []
    for fam, f in fam_in.items():
        r = summ.loc[f["pick"]]
        nm = f"<b>{esc(f['pick'])}</b>" if f["pick"] == fin else esc(f["pick"])
        fam_rows.append([esc(fam), esc(FAMILY_TR.get(fam, "")), nm, "✓" if f["inside_global_band"] else "✗",
                         n_(r.n_leaves), f"{num(r.row_roc_auc_mean, 3)} ± {num(r.row_roc_auc_std, 3)}"])
    best = sel["best_by_metric"]
    h.append(f"""<h2 id="adaylar">3. 28 adayın hepsi ve seçim</h2>
<p>Aşağıdaki grafikte her nokta bir aday. Sağa gittikçe ağaç büyüyor (daha çok yaprak), yukarı gittikçe sıralama gücü artıyor. Mavi bant
1-SE bandı: bu bandın içindeki adaylar en iyisinden istatistiksel olarak ayırt edilemiyor. Bant içinden en sade olan seçildi.</p>
{candidate_svg(summ, 'row_roc_auc', sel, k, specs, meta)}
<div class="callout info"><ul>
<li>En yüksek ortalama <code>{esc(best)}</code>'de: {num(summ.loc[best, 'row_roc_auc_mean'], 3)}, {n_(summ.loc[best, 'n_leaves'])} yaprak.
Seçilen <code>{esc(fin)}</code> ise {num(s.row_roc_auc_mean, 3)} ve {sel['full_dev']['n_leaves']} yaprak: fark bir standart hatadan küçük,
ağaç daha sade.</li>
<li>Çok büyük ağaçlar (yüzlerce, binlerce yaprak) daha kötü: veriyi ezberliyorlar. C4.5 adaylarının hiçbiri 1-SE bandına girmedi.</li></ul></div>
<h3>Aileler</h3>
<p>Her ailede bandın içindeki en sade aday (bandın içinde adayı olmayan ailede ailenin en iyisi, ✗ ile).</p>
{table(["Aile", "Ne?", "Aday", "Bantta", "Yaprak", "ROC-AUC satır"], fam_rows, num_cols=(4, 5))}
<details><summary>28 adayın tam tablosu</summary>{candidate_table(summ, 'row_roc_auc', sel, meta)}
<p class="small">Ortalama ± std, {k} fold. Yaprak sayısı development'ın tamamında eğitilen ağaçtan. "Yakalama @ %30 y.a." kaza düzeyinde.</p></details>""")

    h.append(f"""<h2 id="agac">4. Seçilen ağaç</h2>
<p><code>{esc(fin)}</code> development'ın tamamında ({n_(len(dev))} satır) eğitildi. Her kutu bir düğüm: üstte o düğüme gelmek için gereken
koşul, altta kaç satır düştüğü ve gerçek ciddi oranı (ağırlıksız). Çubuktaki dikey çizgi genel ciddi oranı ({pct(base, 1)}). Turuncu
kenarlı yapraklar genelden riskli, mavi kenarlılar daha az riskli.</p>
<div class="card">{tree_html(root, base, 'satır')}</div>
<h3>Yapraklar, riskliden aza</h3>
{leaf_table(root, base, 'satır')}
<div class="callout warn"><h3>Nasıl okunmalı?</h3><ul>
<li><b>Ana mesaj tek bölünmede:</b> tek araçlı satırlar ({n_(nv1_leaf['n'])} satır) {pct(nv1_leaf['rate'], 1)} ile en riskli grup.
Diğer bütün yapraklar çok araçlı kazalar ve çoğu genel oranın altında.</li>
<li><b>Çok araçlı tarafta</b> ağaç küçük farklar için bölünüyor (sürücü yaşının kayıtsız olması, hava, gün, gün dilimi). Bunların
bir kısmı yüzlerce satırlık gruplar ve fold'dan fold'a değişebilir; ağacın sıralama gücünün çoğu ilk bölünmeden geliyor.</li>
<li><b>"Yaşı kayıtsız" bölünmesi</b> bir kayıt izi olabilir: kadın sürücülerin çoğunda yaş yazılmamış ve kayıtsızlık dosyanın belirli
kısımlarında yoğun. Ama fark aynı dosya bloğu ve aynı cinsiyet içinde de sürüyor; ayrıntısı kaza bazlı sayfada.</li>
<li><b>Ağacın kararı:</b> sınıf ağırlıkları dengelendiği için 0,5 eşiğinde genel oranın üstündeki yapraklar "ciddi" deniyor. Bu yüzden
"ciddi" kararı sadece {len(gt)} yaprakta.</li></ul></div>""")

    h.append(f"""<h2 id="onem">5. Hangi değişkenler kullanılıyor?</h2>
<p>Değişken önemi: ağacın bütün bölünmelerinde o değişkenin sağladığı toplam saflık artışı (toplam 1). Sıfır olanlar ağaçta hiç
kullanılmıyor; 23 değişkenden sadece {int((imp > 0).sum())} tanesi kullanılıyor.</p>
{importance_bars(imp)}
<p>Azra'nın v1 ağacında bulunan <b>"18 yaş altı + tek araç"</b> yaprağı v2'de yok. Association kurallarında da "18 yaş altı" satır
sayımında 5/5 tekrar edip kaza sayımında eleniyordu; yani zayıf ve sayım birimine duyarlı bir sinyal.</p>""")

    yr, sr = row_scores(R, dev)
    ya, sa = accident_scores("row", R, dev)
    rows_m = []
    for nm, pre in (("Satır düzeyinde", "row"), ("Kaza düzeyinde", "acc")):
        rows_m.append([nm, f"{num(s[f'{pre}_roc_auc_mean'], 3)} ± {num(s[f'{pre}_roc_auc_std'], 3)}",
                       f"{pct(s[f'{pre}_recall_at_fpr30_mean'], 1)}",
                       f"{pct(s[f'{pre}_top_group_fpr_mean'])} / {pct(s[f'{pre}_top_group_tpr_mean'])}",
                       f"{pct(s[f'{pre}_recall_Serious_mean'], 1)} / {pct(s[f'{pre}_precision_Serious_mean'], 1)}"])
    h.append(f"""<h2 id="basari">6. Ne kadar iyi?</h2>
<p>Aşağıdaki ROC eğrisi, ağacın yapraklarını riskliden aza doğru tek tek "ciddi" diye işaretlediğimizde ne olduğunu gösteriyor. Eğri
köşegene ne kadar uzaksa model o kadar iyi.</p>
{roc_svg([{"name": "Satır düzeyinde", "var": "--s1", "y": yr, "score": sr, "unit": "satır"},
          {"name": "Kaza düzeyinde (kazanın en riskli satırı)", "var": "--s2", "y": ya, "score": sa, "unit": "kaza"}],
         "Satır bazlı ağacın fold dışı tahminleri.")}
{table(["Ölçüm", "ROC-AUC", "Yakalama @ %30 yanlış alarm", "En riskli grup: yanlış alarm / yakalama", "Eşik 0,5: yakalama / kesinlik"],
       rows_m, num_cols=(1, 2))}
<p class="small">Ortalama, {k} fold. Kesinlik (precision): "ciddi" dediklerimizin yüzde kaçı gerçekten ciddi.</p>
<div class="callout info"><ul>
<li><b>En riskli grup:</b> 10 fold'dan {int(top['row']['row'].sum())} tanesinde ağacın en yüksek skorlu grubu tek araçlı satırlar.
O fold'larda bu grup tek başına işaretlenince yanlış alarm oranı {pct(top['ref']['row'].fpr[top['row']['row']].mean())}, yakalama oranı
{pct(top['ref']['row'].tpr[top['row']['row']].mean())}. Diğer fold'larda en üstte daha küçük bir yaprak
var; tablodaki ortalama ({pct(s.row_top_group_fpr_mean)} / {pct(s.row_top_group_tpr_mean)}) bu yüzden daha düşük. Ağaç ilk grubun
altında ayrım yapamadığı için çok düşük yanlış alarm düzeylerindeki (ör. %10) değerler sadece bu ilk noktanın orantılı bir parçası;
karşılaştırmada ROC-AUC ve %30 kullanıldı.</li>
<li>Eşik 0,5'te yakalama oranı {pct(s.row_recall_Serious_mean)}, kesinlik {pct(s.row_precision_Serious_mean)} (ağacın "ciddi"
dediklerinden gerçekten ciddi olanların payı; genel oran {pct(base, 1)}). Bu değişkenlerle tek bir ağaç bu ayrımı ancak zayıf
yapabiliyor.</li></ul></div>""")

    h.append(f"""<h2 id="fold">7. Fold'lar arasında ne kadar oynuyor?</h2>
<p>Aynı ağaç ayarı 10 farklı test parçasında ölçüldü. Noktalar arasındaki fark, tek bir test kümesine bakmanın ne kadar yanıltıcı
olabileceğini gösteriyor.</p>
{fold_svg([{"name": "Satır ROC-AUC", "var": "--s1", "values": rv}], "ROC-AUC (satır)")}
<p>En düşük fold {num(rv.min(), 3)}, en yüksek {num(rv.max(), 3)}; standart sapma {num(rv.std(ddof=1), 3)}. Farklı adaylar arasındaki
farkların çoğu bu oynamadan küçük, 1-SE kuralı bu yüzden kullanılıyor.</p>""")

    v1_txt = ""
    if v1:
        v1_txt = (f"<li><b>Azra'nın v1 seçimi</b> <code>{esc(v1['final'])}</code>: satır ROC-AUC {num(v1['roc_auc_mean'], 3)} ± "
                  f"{num(v1['roc_auc_std'], 3)}, {v1['n_leaves']} yaprak. v2'deki satır ağacı {num(s.row_roc_auc_mean, 3)}, "
                  f"{sel['full_dev']['n_leaves']} yaprak; yani benzer bir ağaç ve benzer bir skor. İki seçim farklı development satırlarıyla "
                  "ve farklı fold'larla yapıldığı için bu fark tek başına \"sızıntının etkisi\" diye okunmamalı.</li>")
    h.append(f"""<h2 id="kiyas">8. Önceki sürüm ve kaza bazlı ağaçla kıyas</h2><ul>{v1_txt}
<li><b>Kaza bazlı ağaç</b> (<code>{esc(R['accident']['sel']['final'])}</code>, {R['accident']['sel']['full_dev']['n_leaves']} yaprak):
kaza ROC-AUC {num(acc_s.acc_roc_auc_mean, 3)}, satır ROC-AUC {num(acc_s.row_roc_auc_mean, 3)}. Aynı fold'larda fark: kaza ROC-AUC'de
{num(p_ar.mean_diff_b_minus_a, 4)} ± {num(p_ar.se, 4)} ({p_ar.b_wins}/10 fold'da kaza ağacı önde), satır ROC-AUC'de
{num(p_ar_row.mean_diff_b_minus_a, 4)} ± {num(p_ar_row.se, 4)}. İkisi de iki standart hatanın içinde: <b>bu veriyle ayırt edilemiyorlar</b>.
Ayrıntılar <a href="huseyin_tree_v2_accident_explainer.html">kaza bazlı sayfada</a>.</li></ul>""")

    h.append(f"""<h2 id="sinir">9. Sınırlamalar</h2><ul>
<li><b>Satırlar bağımsız değil.</b> Aynı kazanın satırları hava, ışık, saat gibi bilgileri ve çoğu zaman şiddeti paylaşıyor. Fold'lar kazaları
bölmediği için ölçüm adil, ama eğitimde bir kaza satır sayısı kadar ağırlık alıyor (çok araçlı kazalar daha çok sayılıyor).</li>
<li><b>Az yapraklı ağaç = kaba skor.</b> Sadece {sel['full_dev']['n_leaves']} farklı skor var; aynı yapraktaki satırlar sıralanamıyor.</li>
<li><b>Kayıt izi olabilecek bölünmeler.</b> "Yaşı kayıtsız" gibi bölünmeler verinin nasıl kaydedildiğini yakalıyor olabilir.</li>
<li><b>Birliktelik, nedensellik değil.</b> "Tek araç" riskli çıkıyor, ama bunun nedeni kaza tipinin kendisi (devrilme, yayaya çarpma vb.)
olabilir.</li>
<li><b>Holdout açılmadı.</b> Bütün sayılar development'ın fold dışı tahminlerinden. Holdout, bütün kararlar dondurulduktan sonra bir kez
açılmalı.</li></ul>""")
    h.append(files_section())
    h.append(f"<footer>Rakamlar script çalışırken <code>outputs/huseyin_tree_v2/</code> çıktılarından hesaplandı; seçilen ağaç yeniden eğitilip "
             f"kayıtlı kurallarla karşılaştırıldı, metindeki iddialar assert ile kontrol ediliyor. Development: {n_(len(dev))} satır, "
             f"{n_(dev.accident_id.nunique())} kaza. Holdout kullanılmadı.</footer>")
    F["row"] = {"final": fin, "n_leaves": sel["full_dev"]["n_leaves"], "pooled_auc_row": float(roc_auc_score(yr, sr)),
                "pooled_auc_acc": float(roc_auc_score(ya, sa)), "leaves": [(d["n"], d["rate"]) for d in lv]}
    return page("Karar ağacı, satır bazlı: her araç/sürücü bir örnek",
                "DS518 · Hüseyin · karar ağacı · satır bazlı (split v2)",
                "Kazaları bölmeyen yeni split'te 28 aday ağacı denedik ve 1-SE kuralıyla birini seçtik. Bu sayfa satır bazlı kolun "
                "sonuçlarını sade bir dille anlatıyor.", stats, toc, "\n".join(h))


def files_section() -> str:
    return """<h2 id="dosya">10. Dosyalar</h2><ul>
<li>Koşu scripti: <code>experiments/huseyin_tree_v2.py</code> (üç kol: <code>row</code>, <code>accident</code>,
<code>accident_nomiss</code>); kısa rapor: <code>experiments/results/huseyin_tree_v2.md</code></li>
<li>Çıktılar: <code>outputs/huseyin_tree_v2/&lt;kol&gt;/</code> (<code>cv_scores.csv</code> her aday × fold, <code>cv_summary.csv</code>,
<code>selection.json</code>, <code>oof_predictions.csv</code>, <code>rules_*.csv</code>, <code>importance_*.csv</code>);
<code>comparison.csv</code>, <code>paired_comparison.csv</code></li>
<li>Bu sayfaları üreten script: <code>experiments/huseyin_tree_v2_explainer.py</code></li>
<li>Diğer sayfa: <a href="huseyin_tree_v2_row_explainer.html">satır bazlı</a> ·
<a href="huseyin_tree_v2_accident_explainer.html">kaza bazlı</a>; veri seti rehberi:
<a href="huseyin_dataset_explainer.html">huseyin_dataset_explainer.html</a></li></ul>"""


# -----------------------------------------------------------------------------
# Kaza sayfasi
# -----------------------------------------------------------------------------
def accident_page(F, R, raw, dev, cfg, specs, meta, paired, trees, ex, settings, top) -> str:
    arm = "accident"
    sel, summ = R[arm]["sel"], R[arm]["summ"]
    fin, s = sel["final"], final_row(R, arm)
    root, base = trees[arm]["root"], sel["full_dev"]["serious_rate"]
    lv = sorted(leaves_of(root), key=lambda d: -d["rate"])
    nsel, ns = R["accident_nomiss"]["sel"], final_row(R, "accident_nomiss")
    nroot = trees["accident_nomiss"]["root"]
    rs = final_row(R, "row")
    imp = R[arm]["imp"]
    k = dev.inner_fold.nunique()
    n_acc = dev.accident_id.nunique()
    row_base = float((dev.target == "Serious").mean())
    p_ar = {m: pr(paired, "row", "accident", m) for m in T.PAIR_METRICS}
    p_nm = {m: pr(paired, "accident", "accident_nomiss", m) for m in T.PAIR_METRICS}
    fa = T.age_missing_facts(raw, dev)
    shares, overall = block_shares(raw, dev)
    miss_leaf = [d for d in lv if any(c[0] == f"{AGE}=Missing" for c in d["conds"][-1:])]
    has_miss = [d for d in lv if d["conds"] and d["conds"][-1][0] == f"{AGE}=Missing"
                and ((d["conds"][-1][1] == "=") == (d["conds"][-1][2] == "1"))]
    no_miss = [d for d in lv if d["conds"] and d["conds"][-1][0] == f"{AGE}=Missing" and d not in has_miss]
    nv1 = lv[0]
    n_rows_acc = dev.groupby("accident_id").size()
    mixed = int((dev.groupby("accident_id").target.nunique() > 1).sum())
    nv_acc = raw[NV].iloc[dev.row_id].astype(int).groupby(dev.accident_id.to_numpy()).first()
    more_rows = float((n_rows_acc.to_numpy() > nv_acc.loc[n_rows_acc.index].to_numpy()).mean())

    # --- iddialar ----------------------------------------------------------------
    assert_claims(fin == "CART_gini_ccp_0p002" and sel["full_dev"]["n_leaves"] == 3, "kaza: secilen ve 3 yaprak")
    assert_claims(nv1["conds"] == [(NV, "=", "1")] and len(has_miss) == 1 and len(no_miss) == 1 and len(miss_leaf) == 2,
                  "kaza agaci: tek arac, sonra yas kayitsiz bolunmesi")
    assert_claims(nsel["full_dev"]["n_leaves"] == 2 and leaves_of(nroot)[0]["conds"][0][0] == NV, "nomiss: sadece tek arac sorusu")
    assert_claims(p_nm["acc_roc_auc"].b_wins == 0 and p_nm["acc_roc_auc"].mean_diff_b_minus_a < -2 * p_nm["acc_roc_auc"].se,
                  "nomiss 10 fold'un hicbirinde daha iyi degil, fark 2 SE'den buyuk")
    assert_claims(all(abs(p_ar[m].mean_diff_b_minus_a) < 2 * p_ar[m].se for m in T.PAIR_METRICS), "satir-kaza farki 2 SE icinde")
    assert_claims(top["row"]["acc"].sum() >= 6 and top["accident"]["acc"].sum() >= 6, "iki kolda da cogu fold'da en riskli grup tek arac")
    assert_claims(fa["female_unknown"] > 0.7 and fa["male_unknown"] < 0.12, "kadinlarin cogunda yas kayitsiz")
    assert_claims(fa["block_share_max"] > 3 * fa["block_share_min"], "kayitsizlik bloklarda yogunlasiyor")
    assert_claims(abs(fa["diff_mh_block"]) < abs(fa["diff_raw"]) and fa["diff_mh_block"] < -0.03 and fa["diff_mh_block_sex"] < -0.03,
                  "blok icinde fark biraz kuculuyor ama suruyor; blok x cinsiyet icinde de suruyor")
    assert_claims(abs(fa["rate_female"] - fa["rate_other"]) < 0.01 and fa["female_rate_unknown"] < fa["female_rate_known"] - 0.05,
                  "kadinlarin ciddi orani farkli degil; kadinlarda da kayitsiz yas daha dusuk")
    assert_claims(base > row_base + 0.01, "kaza tabani satir tabanindan yuksek")
    assert_claims(all((d["pred"] == "Serious") == (d is nv1) for d in lv), "kaza agacinda tek 'ciddi' yaprak tek arac")
    assert_claims(abs(F["row"]["leaves"][0][1] - nv1["rate"]) > 0.003, "tek arac orani satir ve kaza sayiminda farkli")

    toc = [("kisaca", "Kısaca"), ("kaza", "Satırlardan kazaya: veri nasıl kuruldu?"), ("nasil", "Ne yaptık?"),
           ("adaylar", "28 adayın hepsi ve seçim"), ("agac", "Seçilen ağaç"), ("yas", "\"Yaşı kayıtsız\" bölünmesi ve duyarlılık kolu"),
           ("kiyas", "Satır bazlı ağaçla karşılaştırma"), ("madde3", "3. madde için ne anlama geliyor?"), ("sinir", "Sınırlamalar"),
           ("dosya", "Dosyalar")]
    stats = [stat(f"{sel['full_dev']['n_leaves']} yaprak", f"Seçilen ağaç: <code>{esc(fin)}</code>"),
             stat(num(s.acc_roc_auc_mean, 3), f"ROC-AUC, kaza düzeyinde (± {num(s.acc_roc_auc_std, 3)})"),
             stat(pct(s.acc_recall_at_fpr30_mean), "ciddi kazaları yakalama, %30 yanlış alarmda (karşılaştırma ölçüsü)"),
             stat(num(ns.acc_roc_auc_mean, 3), "\"Missing\" göstergeleri olmadan kaza ROC-AUC")]
    h = []
    h.append(f"""<h2 id="kisaca">1. Kısaca</h2><div class="callout good"><ul>
<li>Bu sayfada <b>her kaza bir örnek</b> ({n_(n_acc)} kaza). Hedef: kazanın en az bir satırı ciddi (Serious/Fatal) mi? Ciddi kaza oranı
{pct(base, 1)}; satır sayınca {pct(row_base, 1)}.</li>
<li>Aynı {len(specs)} aday, aynı {k} fold. 1-SE kuralı <b><code>{esc(fin)}</code></b>'yi seçti: sadece
<b>{sel['full_dev']['n_leaves']} yapraklı</b> bir ağaç.</li>
<li>İlk soru yine <b>"tek araç mı?"</b>: tek araçlı kazalarda ciddi oranı {pct(nv1['rate'], 1)}. Çok araçlı kazalar sonra
"bir sürücünün yaşı kayıtsız mı?" diye bölünüyor (yaşı kayıtsız sürücü yoksa {pct(no_miss[0]['rate'], 1)}, varsa
{pct(has_miss[0]['rate'], 1)}).</li>
<li>Bu ikinci bölünme bir <b>kayıt izi olabilir</b>. "Missing" göstergeleri çıkarılınca ağaç tek bir soruya iniyor ve kaza ROC-AUC
düşüyor: {num(s.acc_roc_auc_mean, 3)} → {num(ns.acc_roc_auc_mean, 3)} (10 fold'un hepsinde düşüş).</li>
<li>Satır bazlı ağaçla aynı fold'larda fark ayırt edilemiyor: kaza ROC-AUC farkı {num(p_ar['acc_roc_auc'].mean_diff_b_minus_a, 4)} ±
{num(p_ar['acc_roc_auc'].se, 4)}.</li></ul></div>""")

    # --- satirlardan kazaya ---
    exr = ex["rows"]
    show_cols = ["Time", "Day_of_week", NV, "Light_conditions", "Weather_conditions", AGE, "Sex_of_driver", "Type_of_vehicle",
                 "Accident_severity"]
    ex_rows = [[esc(x) for x in r] for r in exr[show_cols].astype(str).itertuples(index=False)]
    ex_tab = table([esc(COLN.get(c, c)) if c != "Accident_severity" else "Şiddet (ham)" for c in show_cols], ex_rows)
    ar = ex["acc_row"]
    lvl = [c for c in T.ACCIDENT_LEVEL if c in ar.index]
    ex_lvl = "".join(f"<dt>{esc(COLN.get(c, c))}</dt><dd>{esc(ar[c])}</dd>" for c in lvl)
    vary_show = []
    for col in (AGE, "Sex_of_driver", "Type_of_vehicle"):
        on = [c.split("=", 1)[1] for c in ar.index if c.startswith(col + "=") and ar[c] == "1"]
        off = [c.split("=", 1)[1] for c in ar.index if c.startswith(col + "=") and ar[c] == "0"]
        rest = f"; diğer {len(off)} değer 0" if off else "; bütün değerler 1"
        vary_show.append(f"<dt>{esc(COLN.get(col, col))}</dt><dd>1 olanlar: <b>{esc(', '.join(on))}</b>{rest}</dd>")
    ex_target = "Ciddi" if (ex["target"] == "Serious").any() else "Hafif"
    h.append(f"""<h2 id="kaza">2. Satırlardan kazaya: veri nasıl kuruldu?</h2>
<p>Ham veride her satır bir araç/sürücü. Aynı kazanın satırları dosyada art arda geliyor ve {len(ACCIDENT_KEY)} sütunda birebir aynı:
{esc(', '.join(COLN.get(c, c) for c in ACCIDENT_KEY))}. Split v2 kaza kimliğini bu şekilde kurdu (ayrıntı:
<a href="huseyin_dataset_explainer.html#kaza">veri seti rehberi, bölüm 7</a>). Kaza bazlı ağaç için her kazayı tek bir satıra indirdik:</p>
<div class="steps">
<div class="step"><b>Kaza düzeyi sütunlar olduğu gibi.</b> {esc(', '.join(COLN.get(c, c) for c in lvl))}: kazanın bütün satırlarında
aynı oldukları için ilk satırdan alındı (script bunu her fold'da kontrol ediyor). Anahtardaki saat ön işlemede gün dilimine
çevriliyor; yaralı sayısı ise sonuca çok yakın olduğu için modele hiç girmiyor, sadece kaza kimliğini kurmakta kullanıldı.</div>
<div class="step"><b>Satıra göre değişen sütunlar 0/1 göstergelere.</b> Sürücü yaşı, araç tipi gibi sütunların her değeri için "kazanın en az
bir satırında bu değer var mı?" sütunu. Böylece {ex['n_features_row']} sütun {ex['n_features_acc']} sütuna dönüşüyor. Hangi değerlerin
gösterge olacağı sadece eğitim satırlarından öğreniliyor.</div>
<div class="step"><b>Hedef.</b> Kazanın en az bir satırı ciddi ise kaza ciddi. Association kurallarındaki kaza tanımıyla aynı.</div></div>
<h3>Örnek: kaza {ex['accident_id']}</h3>
<p>Development'tan {len(exr)} satırlı bir kaza (ham değerler):</p>
<div class="ex">{ex_tab}</div>
<p>Kaza bazlı veride bu kaza <b>tek bir satır</b> oluyor:</p>
<div class="card"><dl class="kv">{ex_lvl}{''.join(vary_show)}<dt>Hedef</dt><dd><b>{ex_target}</b> ({'en az bir satır ciddi' if ex_target == 'Ciddi' else 'hiçbir satır ciddi değil'})</dd></dl></div>
<p class="small">Bu kaza tipik: satırların şiddeti aynı ve satır sayısı araç sayısına eşit. Development'ta satırları farklı şiddette olan
kaza sadece {n_(mixed)} tane ({pct(mixed / n_acc, 1)}), yani "en az bir satır ciddi" kuralı hedefi çok nadiren değiştiriyor. Satır sayısı araç
sayısından fazla olan kazalar ise {pct(more_rows, 0)} (bir araçta birden fazla sürücü kaydı gibi).</p>
<p class="small">Ön işlemede "Unknown" gibi değerler "Missing" olarak gruplanıyor; bazı nadir değerler birleştiriliyor. Bu yüzden
gösterge adları ham değerlerden biraz farklı olabilir.</p>
<div class="callout info"><b>Neden taban oran değişiyor?</b> Satır sayınca ciddi oranı {pct(row_base, 1)}, kaza sayınca {pct(base, 1)}.
Çok araçlı kazalar çoğunlukla hafif ve satır sayımında birkaç kez sayılıyor; kaza sayımında her kaza bir kez. Ortalama bir kazada
{num(n_rows_acc.mean(), 2)} satır var.</div>""")

    h.append(f"""<h2 id="nasil">3. Ne yaptık?</h2>
<p>Satır bazlı kolla aynı düzen; tek fark örneğin kaza olması.</p>
{setup_steps(dev, cfg, specs, "Kaza bazlı ağaçta seçim kaza düzeyindeki ROC-AUC ile yapıldı.")}
<div class="callout info"><b>Duyarlılık kolu (<code>accident_nomiss</code>).</b> Kaza bazlı kolla aynı, ama "Missing" (kayıtsız) değerleri
için 0/1 gösterge üretilmiyor. Amacı, "yaşı kayıtsız" gibi kayıt izlerinin sonucu ne kadar etkilediğini görmek (bölüm 6).</div>
{metrics_explainer()}""")

    fam_rows = []
    for fam, f in sel["families"].items():
        r = summ.loc[f["pick"]]
        nm = f"<b>{esc(f['pick'])}</b>" if f["pick"] == fin else esc(f["pick"])
        fam_rows.append([esc(fam), esc(FAMILY_TR.get(fam, "")), nm, "✓" if f["inside_global_band"] else "✗",
                         n_(r.n_leaves), f"{num(r.acc_roc_auc_mean, 3)} ± {num(r.acc_roc_auc_std, 3)}"])
    best = sel["best_by_metric"]
    h.append(f"""<h2 id="adaylar">4. 28 adayın hepsi ve seçim</h2>
<p>Her nokta bir aday: sağa gittikçe ağaç büyüyor, yukarı gittikçe kaza düzeyinde sıralama gücü artıyor. Mavi bant içindekiler en
iyisinden ayırt edilemiyor; içlerinden en sadesi seçildi.</p>
{candidate_svg(summ, 'acc_roc_auc', sel, k, specs, meta)}
<div class="callout info"><ul>
<li>En yüksek ortalama <code>{esc(best)}</code>: {num(summ.loc[best, 'acc_roc_auc_mean'], 3)}, {n_(summ.loc[best, 'n_leaves'])} yaprak.
Seçilen <code>{esc(fin)}</code> {num(s.acc_roc_auc_mean, 3)} ile bandın içinde ve {sel['full_dev']['n_leaves']} yaprakla en sadesi.</li>
<li>Kaza bazlı veride iyi ağaçlar satır bazlıdakinden de küçük: 3–4 yaprak yetiyor.</li></ul></div>
<h3>Aileler</h3>
{table(["Aile", "Ne?", "Aday", "Bantta", "Yaprak", "ROC-AUC kaza"], fam_rows, num_cols=(4, 5))}
<details><summary>28 adayın tam tablosu</summary>{candidate_table(summ, 'acc_roc_auc', sel, meta)}
<p class="small">Ortalama ± std, {k} fold. Yaprak sayısı development'ın tamamında eğitilen ağaçtan.</p></details>""")

    h.append(f"""<h2 id="agac">5. Seçilen ağaç</h2>
<p><code>{esc(fin)}</code> development'ın tamamında ({n_(n_acc)} kaza) eğitildi. Çubuktaki dikey çizgi genel ciddi kaza oranı
({pct(base, 1)}).</p>
<div class="card">{tree_html(root, base, 'kaza')}</div>
{leaf_table(root, base, 'kaza')}
<div class="callout warn"><h3>Nasıl okunmalı?</h3><ul>
<li><b>Tek araçlı kazalar</b> ({n_(nv1['n'])} kaza): ciddi oranı {pct(nv1['rate'], 1)}, genelin {num(nv1['rate'] / base, 2)} katı.
Ağacın "ciddi" dediği tek yaprak bu.</li>
<li><b>Çok araçlı kazalar</b> ikiye ayrılıyor: hiçbir sürücüsünün yaşı kayıtsız olmayanlar {pct(no_miss[0]['rate'], 1)}
({n_(no_miss[0]['n'])} kaza), en az bir sürücünün yaşı kayıtsız olanlar {pct(has_miss[0]['rate'], 1)} ({n_(has_miss[0]['n'])} kaza).</li>
<li>Değişken önemi: {', '.join(f"{esc(COLN.get(i.split('=')[0], i.split('=')[0]) + (' = ' + val_tr(i.split('=', 1)[1]) + ' (0/1)' if '=' in i else ''))} {num(v, 3)}" for i, v in imp[imp > 0].items())}.</li></ul></div>""")

    h.append(f"""<h2 id="yas">6. "Yaşı kayıtsız" bölünmesi ve duyarlılık kolu</h2>
<p>Bir ağacın "sürücü yaşı yazılmamış" bilgisini kullanması şüpheli: yaşın yazılmaması kazanın şiddetinden çok verinin nasıl kaydedildiğiyle
ilgili olabilir. Development satırlarında kontrol ettik:</p>
<ul><li>Yaşı kayıtsız satır oranı {pct(fa['unknown_share'])}; ama <b>kadın sürücülerde {pct(fa['female_unknown'])}</b>, diğerlerinde
{pct(fa['male_unknown'])}.</li>
<li>Kayıtsızlık dosyada eşit dağılmıyor: ham dosya sırasıyla 10 bloğa bölününce oran {pct(fa['block_share_min'])} ile
{pct(fa['block_share_max'])} arasında değişiyor (aşağıdaki grafik).</li>
<li>Ciddi oranı yaşı kayıtsız satırlarda {pct(fa['rate_unknown'], 1)}, kayıtlı satırlarda {pct(fa['rate_known'], 1)} (fark
{spuan(fa['diff_raw'])}). Aynı dosya bloğu içinde karşılaştırınca (Mantel-Haenszel) fark {spuan(fa['diff_mh_block'])}; aynı blok ve aynı
cinsiyet içinde {spuan(fa['diff_mh_block_sex'])}.</li>
<li>Kadın sürücülerin ciddi oranı ({pct(fa['rate_female'], 1)}) diğerlerinden ({pct(fa['rate_other'], 1)}) farklı değil; yaşı kayıtsız
kadınlarda {pct(fa['female_rate_unknown'], 1)}, yaşı kayıtlı kadınlarda {pct(fa['female_rate_known'], 1)}.</li></ul>
<p><b>Yani:</b> yaşın kayıtsız olması rastgele değil (cinsiyete ve dosya konumuna bağlı), ama şiddetle ilişkisini dosya konumu ya da
cinsiyet tek başına açıklamıyor. Bölünme gerçek bir sinyal de olabilir, kayıt düzeninin bir izi de; bu veriyle ayırt edemiyoruz.</p>
{block_svg(shares, overall)}
<h3>"Missing" göstergeleri olmadan</h3>
<p>Aynı seçimi "Missing" göstergeleri olmadan yaptık. Seçilen ağaç <code>{esc(nsel['final'])}</code>, sadece
{nsel['full_dev']['n_leaves']} yaprak:</p>
<div class="card">{tree_html(nroot, base, 'kaza')}</div>
{table(["Metrik", "Kaza bazlı", "\"Missing\" olmadan", "Fark ± SE", "\"Missing\" olmadan daha iyi olduğu fold"],
       [[nm, fmtm(m, s[m + '_mean']), fmtm(m, ns[m + '_mean']), fmtd(m, p_nm[m].mean_diff_b_minus_a, p_nm[m].se),
         f"{p_nm[m].b_wins}/10"] for nm, m in (("ROC-AUC kaza", "acc_roc_auc"), ("ROC-AUC satır", "row_roc_auc"),
                                               ("Yakalama @ %30 y.a. (kaza)", "acc_recall_at_fpr30"))], num_cols=(1, 2, 3))}
<div class="callout warn"><b>Sonuç.</b> "Missing" bu veride tahmine gerçekten katkı sağlıyor (10 fold'un hiçbirinde onsuz ağaç daha iyi
değil). Katkının kayıt düzeninden gelmesi mümkün; öyleyse başka biçimde kaydedilmiş bir veride tutmaz. Onsuz kalan ağaç tek bir
sorudan oluşuyor: "tek araç mı?". Yorum ve 3. madde için bu ağaç temkinli bir temel; "Missing"li ağaç da ikinci bir referans olarak
raporlanabilir.</div>""")

    ya_r, sa_r = accident_scores("row", R, dev)
    ya, sa = accident_scores("accident", R, dev)
    yn, sn = accident_scores("accident_nomiss", R, dev)
    if not (np.array_equal(ya_r, ya) and np.array_equal(ya, yn)):
        raise AssertionError("kollarin kaza hedefleri ayni degil")
    cmp_rows = []
    for a in T.ARMS:
        r = final_row(R, a)
        sl = R[a]["sel"]
        cmp_rows.append([esc(ARM_NAME[a]), f"<code>{esc(sl['final'])}</code>", n_(sl["full_dev"]["n_leaves"]),
                         f"{num(r.acc_roc_auc_mean, 3)} ± {num(r.acc_roc_auc_std, 3)}",
                         f"{num(r.row_roc_auc_mean, 3)} ± {num(r.row_roc_auc_std, 3)}", pct(r.acc_recall_at_fpr30_mean, 1),
                         f"{pct(r.acc_top_group_fpr_mean)} / {pct(r.acc_top_group_tpr_mean)}"])
    h.append(f"""<h2 id="kiyas">7. Satır bazlı ağaçla karşılaştırma</h2>
<p>Üç ağacı aynı ölçüyle, <b>kaza düzeyinde</b> karşılaştırıyoruz. Satır bazlı ağacın kaza skoru, kazanın en riskli satırının skoru.</p>
{roc_svg([{"name": ARM_NAME['row'], "var": ARM_VAR['row'], "y": ya_r, "score": sa_r, "unit": "kaza"},
          {"name": ARM_NAME['accident'], "var": ARM_VAR['accident'], "y": ya, "score": sa, "unit": "kaza"},
          {"name": ARM_NAME['accident_nomiss'], "var": ARM_VAR['accident_nomiss'], "y": yn, "score": sn, "unit": "kaza"}],
         "Kaza düzeyinde, üç kolun fold dışı tahminleri.")}
{table(["Kol", "Seçilen", "Yaprak", "ROC-AUC kaza", "ROC-AUC satır", "Yakalama @ %30 y.a.", "En riskli grup: y.a. / yakalama"],
       cmp_rows, num_cols=(2, 3, 4, 5))}
<h3>Aynı fold'larda, fold fold</h3>
{fold_svg([{"name": ARM_NAME[a], "var": ARM_VAR[a], "values": fold_values(R, a, "acc_roc_auc")} for a in T.ARMS], "ROC-AUC (kaza)")}
{table(["Karşılaştırma", "Metrik", "Ortalama fark ± SE", "İkinci kolun önde olduğu fold"],
       [[f"{esc(ARM_NAME[b])} − {esc(ARM_NAME[a])}", nm, fmtd(m, p.mean_diff_b_minus_a, p.se), f"{p.b_wins}/10"]
        for (a, b, P) in (("row", "accident", p_ar), ("accident", "accident_nomiss", p_nm))
        for nm, m in (("ROC-AUC kaza", "acc_roc_auc"), ("ROC-AUC satır", "row_roc_auc"), ("Yakalama @ %30 y.a.", "acc_recall_at_fpr30"))
        for p in [P[m]]], num_cols=(2,))}
<div class="callout info"><ul>
<li><b>Satır bazlı ve kaza bazlı ağaç ayırt edilemiyor.</b> Bütün farklar iki standart hatanın içinde. Kaza ağacı kendi biriminde
(kaza ROC-AUC) biraz önde, satır ağacı kendi biriminde (satır ROC-AUC) biraz önde; ikisi de beklenen.</li>
<li><b>İki ağacın en riskli grubu çoğunlukla aynı:</b> kaza düzeyinde en yüksek skorlu grup, satır bazlı ağaçta 10 fold'dan
{int(top['row']['acc'].sum())} tanesinde, kaza bazlı ağaçta {int(top['accident']['acc'].sum())} tanesinde tek araçlı kazalar. Eğrilerin baştaki
dik kısmı bu grup.</li>
<li><b>Kaza bazlı ağaç çok daha sade</b> ({sel['full_dev']['n_leaves']} yaprak, satır bazlı {R['row']['sel']['full_dev']['n_leaves']}). Aynı
başarıyı daha az kuralla veriyor.</li></ul></div>""")

    h.append(f"""<h2 id="madde3">8. 3. madde için ne anlama geliyor?</h2>
<p>3. madde: association kurallarını ağaca 0/1 değişken olarak ekleyip ağacın daha iyi olup olmadığına bakmak (her fold'da kurallar
sadece eğitim kazalarından çıkarılacak).</p><ul>
<li><b>Karşılaştırma temeli:</b> "Missing" olmadan seçilen kaza ağacı (kaza ROC-AUC {num(ns.acc_roc_auc_mean, 3)}). Bu ağaç sadece
"tek araç mı?" sorusu; kurallar bunun ötesine bir şey katmalı.</li>
<li><b>Beklenti gerçekçi olmalı:</b> en güçlü association kurallarının neredeyse hepsi "tek araç" içeriyor ve ağaç bu bilgiyi zaten
kullanıyor. Katkı, ağacın tek başına bulamadığı etkileşimlerden gelebilir (örneğin karanlık × tek araç).</li>
<li><b>Ölçüm:</b> kaza düzeyinde ROC-AUC ve aynı yanlış alarm oranında yakalama; aynı 10 fold'da eşleştirilmiş fark. "Katkı yok" sonucu
da raporlanabilir bir bulgu.</li></ul>""")

    h.append(f"""<h2 id="sinir">9. Sınırlamalar</h2><ul>
<li><b>Kaza kimliği bir tahmin.</b> Verinin kendi kaza numarası yok; kazalar art arda gelen ve {len(ACCIDENT_KEY)} sütunda aynı olan
satırlardan kuruldu.</li>
<li><b>Bazı "kaza düzeyi" sütunlar kazanın içinde değişiyor</b> (kaza bölgesi, şerit, çarpışma türü; veri seti rehberi bölüm 8). Bunlar
burada satır sütunu gibi 0/1 göstergeye çevrildi.</li>
<li><b>3 yapraklı ağaç = çok kaba skor.</b> Sadece 3 farklı skor var; aynı yapraktaki kazalar sıralanamıyor.</li>
<li><b>Birliktelik, nedensellik değil.</b></li>
<li><b>Holdout açılmadı.</b> Bütün sayılar development'ın fold dışı tahminlerinden.</li></ul>""")
    h.append(files_section())
    h.append(f"<footer>Rakamlar script çalışırken <code>outputs/huseyin_tree_v2/</code> çıktılarından hesaplandı; seçilen ağaçlar yeniden eğitilip "
             f"kayıtlı kurallarla karşılaştırıldı, metindeki iddialar assert ile kontrol ediliyor. Development: {n_(len(dev))} satır, "
             f"{n_(n_acc)} kaza. Holdout kullanılmadı.</footer>")
    F["accident"] = {"final": fin, "n_leaves": sel["full_dev"]["n_leaves"], "pooled_auc_acc": float(roc_auc_score(ya, sa)),
                     "pooled_auc_acc_row_arm": float(roc_auc_score(ya_r, sa_r)),
                     "pooled_auc_acc_nomiss": float(roc_auc_score(yn, sn)), "example_accident": ex["accident_id"],
                     "leaves": [(d["n"], d["rate"]) for d in lv], "age_missing": {k_: float(v) for k_, v in fa.items()}}
    return page("Karar ağacı, kaza bazlı: her kaza bir örnek",
                "DS518 · Hüseyin · karar ağacı · kaza bazlı (split v2)",
                "Her kazayı tek bir satıra indirip aynı 28 aday ağacı denedik. Bu sayfa kaza bazlı ağacı, şüpheli bir bölünmeyi "
                "ve satır bazlı ağaçla karşılaştırmayı anlatıyor.", stats, toc, "\n".join(h))


def main() -> None:
    settings, raw, dev, specs, meta, cfg, R, paired = load()
    trees = {}
    for arm in T.ARMS:
        sel = R[arm]["sel"]
        model, X, y = refit(arm, raw, dev, specs[sel["final"]], settings, R[arm]["rules"], sel)
        root = tree_struct(model, X, y)
        lv = leaves_of(root)
        if sorted((d["n"], round(d["rate"], 4)) for d in lv) != sorted(
                zip(R[arm]["rules"].support_n, R[arm]["rules"].Serious_rate.round(4))):
            raise AssertionError(f"{arm}: agac cizimindeki yapraklar kayitli kurallarla ayni degil")
        trees[arm] = {"root": root}
    ex = example_accident(raw, dev, settings)
    F = {}
    top = nv1_top(R, raw, dev)
    if not top['accident_nomiss']['acc'].all():
        raise AssertionError("'Missing' olmadan agacin en riskli grubu her fold'da tek arac olmali")
    row_html = row_page(F, R, dev, cfg, specs, meta, paired, trees, top)
    acc_html = accident_page(F, R, raw, dev, cfg, specs, meta, paired, trees, ex, settings, top)
    RESULTS.mkdir(parents=True, exist_ok=True)
    HTML_ROW.write_text(row_html, encoding="utf-8")
    HTML_ACC.write_text(acc_html, encoding="utf-8")
    F.update({"split_sha256_lf": T.SPLIT_SHA256_LF, "holdout_used": False})
    FACTS.write_text(json.dumps(F, indent=2, ensure_ascii=False), encoding="utf-8")
    for p, t in ((HTML_ROW, row_html), (HTML_ACC, acc_html)):
        print(f"HTML: {p.relative_to(ROOT)} ({len(t) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
