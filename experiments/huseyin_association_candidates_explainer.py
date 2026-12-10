"""huseyin_association_candidates_explainer.py - Kaza duzeyi association kurallari: butun adaylar + sade anlatim (HTML)
====================================================================================================================
Ne yapar (sadece development; holdout okunmaz):
  1. Kaza duzeyindeki ana kosunun (huseyin_association_rules.py --unit accident) kural madenciligini AYNI ayarlarla
     yeniden calistirir ve filtrelerden ONCEKI butun aday kurallari alir (mine_targets(...)["candidates"]).
  2. Her aday icin hangi filtreden gectigini / elendigini yazar; filtrelerden gecenlerin ana kosunun
     dev_rules_*.csv dosyalarindakiyle BIREBIR ayni oldugunu assert eder.
  3. Kalan kurallari ana kosunun capraz dogrulama (cross-fit) sonuclari ve kesif analiziyle
     (huseyin_association_insights.py) birlestirip sade Turkce anlatir; butun adaylari aranabilir bir tabloda verir.

Calistirma (proje klasorunden; once kaza kosusu ve insights calismis olmali):
    python experiments/huseyin_association_candidates_explainer.py

Ciktilar:
    outputs/huseyin_association_v2_candidates/candidates_<hedef>.csv, funnel.csv, facts.json
    experiments/results/huseyin_association_v2_candidates_explainer.html
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import experiments.huseyin_association_rules as H  # noqa: E402
from experiments.huseyin_association_explainer import CSS, esc, n_, num, pct, table  # noqa: E402
from experiments.huseyin_dataset_explainer import TR  # noqa: E402

ACC_RUN, INS_RUN = "huseyin_association_v2_accident", "huseyin_association_v2_insights"
OUT = ROOT / "outputs" / "huseyin_association_v2_candidates"
HTML_OUT = ROOT / "experiments" / "results" / "huseyin_association_v2_candidates_explainer.html"
SER, FAT = "target=Serious", "severity_original=Fatal injury"
NV1 = "Number_of_vehicles_involved=1"
COLN = {c: v[0] for c, v in TR.items()}
COLN["Time_period"] = "Gün dilimi"
# filtreler, uygulanma sirasiyla: (kod, Turkce ad, aciklama)
FILTERS = [
    ("sup", "Destek (MMS)", "Koşul + hedef birlikte yeterince sık görülmeli."),
    ("nX", "n(X) ≥ 30", "Koşul en az 30 kazada görülmeli."),
    ("lift", "Lift ≥ 1,2", "Koşul varken ciddi kaza olasılığı en az %20 artmalı."),
    ("imp", "Improvement ≥ 0,02", "Uzun kural, kısa hallerinden en az 2 puan daha yüksek oran vermeli."),
    ("sig", "BH anlamlılık", "Binlerce aday test edildiği için düzeltilmiş p-değeri 0,05'ten küçük olmalı."),
]


def assert_claims(ok, msg):
    if not ok:
        raise AssertionError(f"Metindeki iddia veriyle uyusmuyor, metni guncelleyin: {msg}")


def item_tr(item: str) -> str:
    col, val = item.split("=", 1)
    return f"{COLN.get(col, col)} = {val}"


def rule_html(antecedent: str) -> str:
    items = antecedent.split(" AND ")
    return (" <b>+</b> ".join(esc(item_tr(i)) for i in items)
            + f"<span class='raw'>{esc(antecedent)}</span>")


def key_of(antecedent: str) -> str:
    return " AND ".join(sorted(antecedent.split(" AND ")))


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def mine():
    raw_dev, dev_ids, outer, groups, info = H.load_development()
    data = H.prepare_data(raw_dev)
    assoc = H.association_settings()
    feats = H.select_features(data.feature_cols, assoc.get("features"), where="ASSOCIATION")
    units = H.check_units(groups, len(data.df))
    mined = H.mine_targets(data.df, feats, assoc, units)
    B, names = H.build_items(data.df, feats, H.EXCLUDED_ITEM_VALUES)
    return dict(info=info, assoc=assoc, feats=feats, mined=mined, names=list(names), data=data)


def possible_itemsets(names, max_len: int) -> dict:
    """Farkli ozelliklerden en fazla max_len kosul: kac kombinasyon mumkun (veride gorulsun gorulmesin)."""
    per_feat = pd.Series([n.split("=", 1)[0] for n in names]).value_counts().to_numpy()
    out = {}
    for k in range(1, max_len + 1):
        out[k] = int(sum(np.prod(c) for c in combinations(per_feat, k)))
    return out


def label_candidates(cand: pd.DataFrame, rules: pd.DataFrame, assoc: dict, min_imp: float) -> pd.DataFrame:
    c = cand.copy()
    fail = pd.DataFrame({
        "sup": ~c["passes_support"],
        "nX": c["count_X"] < assoc["min_antecedent_count"],
        "lift": c["lift"] < assoc["min_lift"],
        "imp": c["improvement"] < min_imp,
        "sig": ~c["significant"],
    })
    for k, _, _ in FILTERS:
        c[f"fails_{k}"] = fail[k]
    c["n_failed"] = fail.sum(axis=1)
    first = pd.Series("kept", index=c.index)
    for k, _, _ in reversed(FILTERS):
        first[fail[k]] = k
    c["first_failed"] = first
    c["kept"] = c["n_failed"] == 0
    prod = rules.set_index("rule_key")["productive"] if len(rules) else pd.Series(dtype=bool)
    c["productive"] = c["rule_key"].map(prod)
    return c


def load_run():
    def csv(run, name):
        return pd.read_csv(ROOT / "outputs" / run / f"{name}.csv", encoding="utf-8-sig")
    acc = {"R": csv(ACC_RUN, "dev_rules_target_Serious"), "F": csv(ACC_RUN, "dev_rules_severity_original_Fatal_injury"),
           "OV": csv(ACC_RUN, "crossfit_overall"),
           "CFG": json.loads((ROOT / "outputs" / ACC_RUN / "experiment_config.json").read_text(encoding="utf-8"))}
    ins = {k: csv(INS_RUN, k) for k in ["severity_ladder", "stratified_effects", "single_vehicle_modifiers",
                                         "subgroups_protective", "subgroups_risk"]}
    ins["J"] = json.loads((ROOT / "outputs" / INS_RUN / "insights.json").read_text(encoding="utf-8"))
    return acc, ins


# -----------------------------------------------------------------------------
# HTML parcalari
# -----------------------------------------------------------------------------
EXTRA_CSS = """
.funnel{display:grid;gap:6px;margin:14px 0}
.fstep{display:grid;grid-template-columns:200px 1fr 110px;gap:10px;align-items:center;font-size:14px}
.fbar{height:22px;background:var(--code);border-radius:6px;position:relative;overflow:hidden}
.fbar>span{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:6px}
.fbar.k>span{background:var(--good)}
.fstep .n{text-align:right;font-variant-numeric:tabular-nums}
.ctrl{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:10px 0;font-size:14px}
.ctrl input[type=text]{min-width:220px}
.ctrl input,.ctrl select,.ctrl button{font:inherit;padding:4px 8px;border:1px solid var(--border);border-radius:8px;
background:var(--surface);color:var(--text)}
.ctrl button{cursor:pointer}
#ctable th{cursor:pointer;user-select:none}
#ctable th.sorted-asc::after{content:" ▲"}
#ctable th.sorted-desc::after{content:" ▼"}
#ctable td{font-size:13px}
.fb{display:inline-block;font-size:11px;padding:0 6px;border-radius:999px;margin:1px 2px 1px 0;white-space:nowrap}
.fb.sup{background:#e8e1f5;color:#553c8b}.fb.nX{background:#f3e6d8;color:#7a4b16}.fb.lift{background:#dcecf7;color:#1d4f7a}
.fb.imp{background:#f6dfe3;color:#8b2c3c}.fb.sig{background:#e4e4e0;color:#4a4a46}.fb.kept{background:var(--good-soft);color:var(--good)}
@media (prefers-color-scheme: dark){.fb.sup,.fb.nX,.fb.lift,.fb.imp,.fb.sig{filter:brightness(.85)}}
.pager{display:flex;gap:8px;align-items:center;font-size:14px;margin:8px 0}
.pager button{font:inherit;padding:2px 10px;border:1px solid var(--border);border-radius:8px;background:var(--surface);
color:var(--text);cursor:pointer}
.ex{font-size:14px}
.small{font-size:13px;color:var(--muted)}
.rulecard{border-left:4px solid var(--accent)}
.rulecard.f{border-left-color:var(--warm)}
.step b:not(:first-child){display:inline;margin:0}
"""


def fail_badges(row) -> str:
    if row["kept"]:
        return "<span class='fb kept'>kaldı</span>"
    return "".join(f"<span class='fb {k}'>{esc(nm)}</span>" for k, nm, _ in FILTERS if row[f"fails_{k}"])


def build_js_data(C_by_target: dict, names: list[str]) -> str:
    idx = {nm: i for i, nm in enumerate(names)}
    out = {"items": [item_tr(n) for n in names], "raw": names, "targets": {}}
    codes = {k: i for i, (k, _, _) in enumerate(FILTERS)}
    for t, c in C_by_target.items():
        rows = []
        for r in c.itertuples(index=False):
            mask = sum(1 << codes[k] for k in codes if getattr(r, f"fails_{k}"))
            rows.append([[idx[i] for i in r.antecedent.split(" AND ")], int(r.count_X), int(r.count_XT),
                         round(float(r.support), 5), round(float(r.confidence), 4), round(float(r.lift), 3),
                         round(float(r.improvement), 4), float(f"{r.p_adj_BH:.3g}"), round(float(r.mis_threshold), 5),
                         mask, -1 if pd.isna(r.productive) else int(bool(r.productive))])
        out["targets"][t] = rows
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


JS = r"""
const D = JSON.parse(document.getElementById('cdata').textContent);
const FN = ['Destek (MMS)','n(X) ≥ 30','Lift ≥ 1,2','Improvement ≥ 0,02','BH anlamlılık'];
const FC = ['sup','nX','lift','imp','sig'];
const COLS = [ // [baslik, satir->deger, sayi mi]
 ['Koşullar (X)', r => r.text, false], ['Koşul sayısı', r => r.k, true], ['n(X) kaza', r => r.r[1], true],
 ['n(X ve hedef)', r => r.r[2], true], ['Destek', r => r.r[3], true], ['Confidence', r => r.r[4], true],
 ['Lift', r => r.r[5], true], ['Improvement', r => r.r[6], true], ['BH p', r => r.r[7], true],
 ['MMS eşiği', r => r.r[8], true], ['Durum', r => r.r[9], true]];
let rows = [], view = [], page = 0, sortCol = 6, sortDir = -1;
const PER = 50;
const fmt = (v, d) => v.toFixed(d).replace('.', ',');
const pfmt = v => v < 0.001 ? (v === 0 ? '0' : v.toExponential(1).replace('.', ',')) : fmt(v, 3);
function load(t) {
  rows = D.targets[t].map(r => ({r, k: r[0].length,
    text: r[0].map(i => D.items[i]).join(' + '),
    search: (r[0].map(i => D.items[i] + ' ' + D.raw[i]).join(' ')).toLowerCase()}));
  page = 0; apply();
}
function apply() {
  const q = document.getElementById('q').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const st = document.getElementById('st').value, k = +document.getElementById('k').value;
  const mn = +document.getElementById('mn').value || 0;
  view = rows.filter(o => {
    const m = o.r[9];
    if (st === 'kept' && m !== 0) return false;
    if (st === 'near' && !(m !== 0 && (m & (m - 1)) === 0)) return false;
    if (st.startsWith('f') && !(m & (1 << +st.slice(1)))) return false;
    if (st.startsWith('o') && m !== (1 << +st.slice(1))) return false;
    if (k && o.k !== k) return false;
    if (o.r[1] < mn) return false;
    return q.every(w => o.search.includes(w));
  });
  const get = COLS[sortCol][1];
  view.sort((a, b) => { const x = get(a), y = get(b); return (x < y ? -1 : x > y ? 1 : 0) * sortDir; });
  page = 0; render();
}
function badges(m, p) {
  if (m === 0) return "<span class='fb kept'>kaldı</span>" + (p === 1 ? " <span class='fb kept'>productive</span>" : p === 0 ? " <span class='fb sig'>productive değil</span>" : '');
  let s = ''; for (let i = 0; i < 5; i++) if (m & (1 << i)) s += `<span class='fb ${FC[i]}'>${FN[i]}</span>`; return s;
}
function esc(s) { return s.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function render() {
  const head = document.querySelector('#ctable thead tr');
  head.innerHTML = COLS.map((c, i) => `<th class='${c[2] ? 'n' : ''} ${i === sortCol ? (sortDir > 0 ? 'sorted-asc' : 'sorted-desc') : ''}' data-i='${i}'>${c[0]}</th>`).join('');
  head.querySelectorAll('th').forEach(th => th.onclick = () => {
    const i = +th.dataset.i; if (i === sortCol) sortDir = -sortDir; else { sortCol = i; sortDir = COLS[i][2] ? -1 : 1; } apply(); });
  const s = view.slice(page * PER, page * PER + PER);
  document.querySelector('#ctable tbody').innerHTML = s.map(o => { const r = o.r; return `<tr>
    <td>${esc(o.text)}<span class='raw'>${esc(r[0].map(i => D.raw[i]).join(' AND '))}</span></td>
    <td class='n'>${o.k}</td><td class='n'>${r[1].toLocaleString('tr-TR')}</td><td class='n'>${r[2].toLocaleString('tr-TR')}</td>
    <td class='n'>%${fmt(r[3] * 100, 2)}</td><td class='n'>%${fmt(r[4] * 100, 1)}</td><td class='n'><b>${fmt(r[5], 2)}</b></td>
    <td class='n'>${fmt(r[6], 3)}</td><td class='n'>${pfmt(r[7])}</td><td class='n'>%${fmt(r[8] * 100, 2)}</td>
    <td>${badges(r[9], r[10])}</td></tr>`; }).join('');
  const pages = Math.max(1, Math.ceil(view.length / PER));
  document.getElementById('info').textContent = `${view.length.toLocaleString('tr-TR')} aday (toplam ${rows.length.toLocaleString('tr-TR')}) · sayfa ${page + 1} / ${pages}`;
}
document.getElementById('tg').onchange = e => load(e.target.value);
['q', 'st', 'k', 'mn'].forEach(id => document.getElementById(id).addEventListener('input', apply));
document.getElementById('prev').onclick = () => { if (page > 0) { page--; render(); } };
document.getElementById('next').onclick = () => { if ((page + 1) * PER < view.length) { page++; render(); } };
load(document.getElementById('tg').value);
"""


def build_html(M, C, acc, ins, funnel, possible, facts) -> str:
    assoc, info = M["assoc"], M["info"]
    cs, cf = C[SER], C[FAT]
    meta_s, meta_f = M["mined"][SER]["meta"], M["mined"][FAT]["meta"]
    R, F = acc["R"], acc["F"]
    R = R.assign(strong=R["productive"] & (R["folds_found"] >= 4))
    J = ins["J"]
    N, base, nT = meta_s["N"], meta_s["p_target"], meta_s["n_target"]
    ov = acc["OV"]
    ovg = ov[(ov.setting == "baseline") & (ov.scheme == "accident-grouped")].set_index("target")
    sat = R[R.antecedent.map(key_of) == key_of(f"Day_of_week=Saturday AND {NV1}")].iloc[0]
    nv1 = R[R.antecedent == NV1].iloc[0]
    dark_nl = R[R.antecedent.map(key_of) == key_of(f"Light_conditions=Darkness - no lighting AND {NV1}")].iloc[0]
    male_dark = R[R.antecedent.map(key_of) == key_of(f"Sex_of_driver=Male AND Light_conditions=Darkness - no lighting AND {NV1}")].iloc[0]
    lit = R[R.antecedent.map(key_of) == key_of(f"Light_conditions=Darkness - lights lit AND {NV1}")].iloc[0]
    resid = R[R.antecedent.map(key_of) == key_of(f"Area_accident_occured=Residential areas AND {NV1}")].iloc[0]
    emp_eve = R[R.antecedent.map(key_of) == key_of(f"Vehicle_driver_relation=Employee AND {NV1} AND Time_period=Evening (18-24)")].iloc[0]
    eve = R[R.antecedent.map(key_of) == key_of(f"{NV1} AND Time_period=Evening (18-24)")].iloc[0]
    fat = F.iloc[0]
    u18 = cs[cs.rule_key == key_of(f"Age_band_of_driver=Under 18 AND {NV1}")].iloc[0]
    ped_nj = cs[cs.rule_key == key_of(f"Types_of_Junction=No junction AND Type_of_collision=Collision with pedestrians AND {NV1}")].iloc[0]
    assert_claims(u18.first_failed == "sup" and u18.n_failed == 1 and ped_nj.first_failed == "sup" and ped_nj.n_failed == 1,
                  "18 alti + tek arac ve yaya + kavsak yok sadece destege takiliyor")
    lad = ins["severity_ladder"].set_index("condition")
    strat = ins["stratified_effects"].set_index("condition")
    svm = ins["single_vehicle_modifiers"].set_index("subgroup_in_single_vehicle")
    lb = J["light_by_vehicles"]

    # --- iddialar ---------------------------------------------------------------
    assert_claims(len(R) == 22 and len(F) == 1 and int(R.strong.sum()) == 9, "22 + 1 kural, 9 guclu")
    assert_claims(int(R.antecedent.map(lambda a: NV1 in a.split(" AND ")).sum()) == 21, "21 kuralda tek arac")
    assert_claims(sat.productive and sat.folds_found >= 4, "cumartesi guclu")
    assert_claims(dark_nl.folds_found <= 1 and male_dark.folds_found == 0, "aydinlatmasiz karanlik tekrar etmiyor")
    assert_claims(nv1.folds_found == 5 and lit.folds_found == 5 and eve.folds_found == 5, "tek arac / lambali karanlik / aksam 5/5")
    assert_claims(lb["dark_vs_day_multi"]["p"] > 0.05 and lb["dark_vs_day_single"]["p"] < 0.01, "karanlik sadece tek aracta")
    assert_claims(lad.loc["Dark, lights lit", "p_value_fatal_given_serious"] < 0.01, "lambali karanlik Fatal|Serious")
    assert_claims(strat.loc["Driver under 18", "folds_adjusted_or_gt1"] == 5, "18 alti 5/5")
    assert_claims(svm.loc["Pedestrian collision + no junction", "q"] < 0.05, "yaya + kavsak yok")
    assert_claims(svm.loc["Pedestrian collision + no junction", "folds_higher_than_rest"] == 5, "yaya + kavsak yok 5/5")

    order = [k for k, _, _ in FILTERS]
    fr = funnel[funnel.target == SER].set_index("step")
    ff = funnel[funnel.target == FAT].set_index("step")

    def funnel_html(fr, total):
        rows = [("Adaylar", total, False)] + [(nm, int(fr.loc[k, "remaining"]), k == "sig") for k, nm, _ in FILTERS]
        out = []
        for lab, v, k in rows:
            w = 100 * np.sqrt(v / total) if v else 0   # karekok olcek: kucuk sayilar da gorunsun
            out.append(f"<div class='fstep'><div>{'' if lab == 'Adaylar' else 'sonra: '}{esc(lab)}</div>"
                       f"<div class='fbar {'k' if k else ''}'><span style='width:{w:.1f}%'></span></div>"
                       f"<div class='n'>{n_(v)}</div></div>")
        return "<div class='funnel'>" + "".join(out) + "</div>"

    # filtre basina ornek: o adimda ilk elenen en yuksek lift'li aday (anlamli bir ornek icin n(X) >= 30 tercih)
    def example(c, k):
        e = c[c.first_failed == k]
        e2 = e[e.count_X >= 30] if k != "nX" else e
        e = e2 if len(e2) else e
        return e.sort_values("lift", ascending=False).iloc[0] if len(e) else None

    ex_rows = []
    for k, nm, why in FILTERS:
        e = example(cs, k)
        if e is None:
            continue
        ex_rows.append([f"<b>{esc(nm)}</b><br><span class='small'>{esc(why)}</span>", rule_html(e.antecedent),
                        n_(e.count_X), n_(e.count_XT), num(e.lift, 2),
                        {"sup": f"destek %{num(e.support * 100, 2)} &lt; eşik %{num(e.mis_threshold * 100, 2)}",
                         "nX": f"sadece {n_(e.count_X)} kaza",
                         "lift": f"lift {num(e.lift, 4)} &lt; 1,2",
                         "imp": f"improvement {num(e.improvement, 3)} &lt; 0,02" + (" (kısa haliyle aynı kazalar)" if abs(e.improvement) < 5e-4 else ""),
                         "sig": f"BH p = {num(e.p_adj_BH, 3)}"}[k]])

    only_rows = [[esc(nm), n_(int(cs[f'fails_{k}'].sum())), n_(int((cs[f'fails_{k}'] & (cs.n_failed == 1)).sum())),
                  n_(int(cf[f'fails_{k}'].sum())), n_(int((cf[f'fails_{k}'] & (cf.n_failed == 1)).sum()))]
                 for k, nm, _ in FILTERS]

    # improvement ornegi: "Male" eklenince
    male_nv1 = cs[cs.rule_key == key_of(f"Sex_of_driver=Male AND {NV1}")]
    male_nv1 = male_nv1.iloc[0] if len(male_nv1) else None
    nv1_c = cs[cs.rule_key == NV1].iloc[0]

    # kalan kurallar tablosu
    def status(r):
        if r.strong:
            return "<span class='badge b-good'>güçlü</span>"
        if r.productive:
            return "<span class='badge b-warn'>tekrarı zayıf</span>"
        return "<span class='badge b-muted'>productive değil</span>"
    surv = [[str(i + 1), rule_html(r.antecedent), n_(r.count_X), n_(r.count_XT), pct(r.confidence, 1), num(r.lift, 2),
             num(r.improvement, 3), "evet" if r.productive else "hayır", f"{int(r.folds_found)}/5",
             num(r.heldout_lift_median, 2) if pd.notna(r.heldout_lift_median) else "–", status(r)]
            for i, r in R.sort_values("lift", ascending=False).reset_index(drop=True).iterrows()]

    # elenen ama dikkat cekici: tek bir filtreye takilan, n(X) >= 30, lift en yuksek
    near = cs[(cs.n_failed == 1) & (cs.count_X >= 30)].sort_values("lift", ascending=False)
    near_rows = [[rule_html(r.antecedent), n_(r.count_X), n_(r.count_XT), num(r.lift, 2),
                  fail_badges(r)] for _, r in near.head(12).iterrows()]
    near_counts = near.first_failed.value_counts()
    # koruyucu: en dusuk lift, n(X) >= 200
    prot = cs[(cs.count_X >= 200)].sort_values("lift").head(10)
    n_multi_prot = int(prot.antecedent.str.contains("Number_of_vehicles_involved=2|Number_of_vehicles_involved=3").sum())
    assert_claims(n_multi_prot >= len(prot) - 2, "koruyucularin cogu cok aracli")
    prot_rows = [[rule_html(r.antecedent), n_(r.count_X), n_(r.count_XT), pct(r.confidence, 1), num(r.lift, 2)]
                 for _, r in prot.iterrows()]
    sg_prot = ins["subgroups_protective"]
    sg_prot_robust = sg_prot[sg_prot.robust]

    h = []
    toc = [("ozet", "Kısa özet"), ("kavram", "Ölçüler: support, confidence, lift..."), ("aday", "Adaylar nereden geliyor?"),
           ("eleme", "Eleme: hangi filtre kaç adayı eledi?"), ("kalan", "Kalan 22 + 1 kural"),
           ("ilginc", "Neden önemli, neden ilginç?"), ("yakin", "Elenen ama dikkat çekenler"),
           ("oneri", "Öneriler: hangi koşullarda dikkat?"), ("tablo", "Bütün adaylar (aranabilir tablo)"),
           ("sinir", "Sınırlamalar"), ("dosya", "Dosyalar")]
    h.append(f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Association kuralları: bütün adaylar, eleme ve öne çıkanlar (kaza düzeyi)</title>
<style>{CSS}{EXTRA_CSS}</style></head><body><main>
<header class="hero"><p class="eyebrow">DS518 · Hüseyin · association rules · kaza düzeyi</p>
<h1>Hangi koşullar ciddi kaza riskiyle birlikte görülüyor?</h1>
<p class="lead">Bütün aday kurallar, hangisinin neden elendiği ve kalanların neden önemli olduğu, sade bir dille.
Development: {n_(N)} kaza ({n_(info['n_development'])} satır). Holdout kullanılmadı.</p></header>
<nav class="toc"><b>İçindekiler</b><ol>{''.join(f"<li><a href='#{a}'>{t}</a></li>" for a, t in toc)}</ol></nav>""")

    # --- ozet ------------------------------------------------------------------
    h.append(f"""<h2 id="ozet">1. Kısa özet</h2>
<div class="stats">
<div class="stat"><div class="v">{n_(len(cs))}</div><div class="l">Serious için aday kural</div></div>
<div class="stat"><div class="v">{len(R)}</div><div class="l">bütün filtrelerden geçen Serious kuralı</div></div>
<div class="stat"><div class="v">{int(R.strong.sum())}</div><div class="l">güçlü kural (productive + 5 tekrarın en az 4'ünde bulundu)</div></div>
<div class="stat"><div class="v">{n_(len(cf))} → {len(F)}</div><div class="l">Fatal (ölümlü) için aday → kalan kural</div></div></div>
<div class="callout good"><ul>
<li><b>Ana bulgu: tek araçlı kazalar.</b> Kayıtlarda tek araçlı geçen kazaların {pct(nv1.confidence, 1)} kadarı ciddi
ya da ölümlü; bütün kazalarda bu oran {pct(base, 1)} (lift {num(nv1.lift, 2)}). 22 kuralın 21'i "tek araç" içeriyor.</li>
<li><b>Tek araçlı kazada riski daha da artıran koşullar:</b> karanlık, akşam saatleri, cumartesi, yerleşim alanı. Karanlığın
etkisi sadece tek araçlı kazalarda var; çok araçlı kazalarda yok.</li>
<li><b>Ölümlü kazalar:</b> tek kural kalıyor: lambalar yanarken karanlıkta tek araçlı kaza (lift {num(fat.lift, 2)}).</li>
<li>Kurallar <b>nedensellik değil birliktelik</b> gösteriyor, ve veri kalitesi sorunları var (veri seti sayfası, bölüm 8).</li></ul></div>""")

    # --- kavramlar --------------------------------------------------------------
    h.append(f"""<h2 id="kavram">2. Ölçüler: support, confidence, lift...</h2>
<p>Bir kural şöyle okunuyor: <b>"X koşulları varsa → kaza ciddi."</b> X en fazla 3 koşul. Her şey <b>kaza</b> sayarak
hesaplanıyor: bir kaza X'i taşıyor = kazanın <b>en az bir satırı</b> X'in bütün koşullarını birlikte taşıyor. Bir kaza ciddi =
kazanın en az bir satırı Serious ya da Fatal.</p>
<div class="card ex"><b>Örnek kural: "Cumartesi + tek araç → ciddi"</b>
<ul><li>Development'ta {n_(N)} kaza var, {n_(nT)} tanesi ciddi. <b>Taban oran</b> = {n_(nT)} / {n_(N)} = {pct(base, 1)}.</li>
<li>Cumartesi olan tek araçlı kaza: <b>n(X) = {n_(sat.count_X)}</b>. Bunların {n_(sat.count_XT)} tanesi ciddi.</li>
<li><b>Support</b> (destek) = X ve ciddi birlikte / bütün kazalar = {n_(sat.count_XT)} / {n_(N)} = {pct(sat.support, 2)}.
Kuralın ne kadar sık olduğunu söyler.</li>
<li><b>Confidence</b> (güven) = X olan kazaların ne kadarı ciddi = {n_(sat.count_XT)} / {n_(sat.count_X)} = {pct(sat.confidence, 1)}.</li>
<li><b>Lift</b> = confidence / taban oran = {pct(sat.confidence, 1)} / {pct(base, 1)} = <b>{num(sat.lift, 2)}</b>. Bu koşullarda ciddi kaza
olasılığı ortalamanın {num(sat.lift, 2)} katı. Lift 1 = koşulun etkisi yok; 1'den küçük = koşul varken risk daha düşük.</li>
<li><b>Improvement</b> = kuralın confidence'ı − kısa hallerinin en yükseği. "Tek araç" tek başına {pct(nv1.confidence, 1)};
cumartesi eklenince {pct(sat.confidence, 1)}: improvement {num(sat.improvement, 3)}. Yani cumartesi gerçekten bir şey ekliyor.</li>
<li><b>p-değeri</b> (Fisher testi): koşulla ciddi kaza arasında hiç ilişki olmasaydı bu kadar ciddi kazayı şans eseri görme
olasılığı. Binlerce aday test edildiği için <b>BH düzeltmesi</b> uygulanıyor.</li>
<li><b>Productive</b>: kuralın her koşulu ayrı ayrı gerekli mi? Bir koşul çıkarıldığında oran anlamlı olarak düşüyorsa evet.</li>
<li><b>Tekrar (cross-fit)</b>: development 5 parçaya bölündü. Kurallar 4 parçada yeniden arandı, 5. parçada (hiç görülmemiş
kazalarda) ölçüldü. "4/5" = kural 5 denemenin 4'ünde yeniden bulundu.</li></ul></div>""")

    # --- adaylar ---------------------------------------------------------------
    h.append(f"""<h2 id="aday">3. Adaylar nereden geliyor?</h2>
<div class="steps">
<div class="step"><b>Koşul listesi (item'lar)</b>{len(M['feats'])} özelliğin değerleri: {len(M['names'])} koşul (ör. "Araç sayısı = 1",
"Işık durumu = Darkness - lights lit"). <code>Missing</code> ve <code>Rare</code> değerleri koşul olarak kullanılmıyor.</div>
<div class="step"><b>Bütün olası kombinasyonlar</b>Farklı özelliklerden en fazla 3 koşul: 1'li {n_(possible[1])}, 2'li {n_(possible[2])},
3'lü {n_(possible[3])}; toplam <b>{n_(sum(possible.values()))}</b> kombinasyon. Hepsini test etmek hem yavaş hem de
şans eseri "iyi" görünen binlerce kural demek.</div>
<div class="step"><b>Apriori: ciddi kazalarda yeterince görülenler</b>Sadece en az <b>{meta_s['min_count']} ciddi kazada</b>
(kazaların %{num(meta_s['LS'] * 100, 1)} kadarı) görülen kombinasyonlar aday oluyor. Apriori bunu hızlı yapıyor: bir
kombinasyon nadirse, onu içeren daha uzun kombinasyonlar da nadirdir, onlara hiç bakılmaz.
Sonuç: <b>{n_(len(cs))} Serious adayı</b> (1'li {n_((cs.n_conditions == 1).sum())}, 2'li {n_((cs.n_conditions == 2).sum())},
3'lü {n_((cs.n_conditions == 3).sum())}).</div>
<div class="step"><b>Fatal için ayrı arama</b>Ölümlü kaza çok nadir ({n_(meta_f['n_target'])} kaza, {pct(meta_f['p_target'], 1)}).
Eşik daha düşük: en az {meta_f['min_count']} ölümlü kaza. <b>{n_(len(cf))} Fatal adayı</b>.</div></div>
<div class="callout info"><b>Neden tek bir destek eşiği değil? (MMS)</b> Sık koşullar (ör. "hava normal", kazaların çoğunda var)
için yüksek, nadir koşullar (ör. "aydınlatma yok") için düşük eşik kullanıyoruz: her koşulun eşiği = max(0,1 × o koşulun
sıklığı, %0,3). Bir kuralın eşiği içindeki koşulların ve hedefin eşiklerinin en küçüğü. Tek bir yüksek eşik nadir ama
önemli koşulları kaybettirirdi; tek bir düşük eşik ise sık koşullardan binlerce önemsiz kural üretirdi.</div>""")

    # --- eleme -----------------------------------------------------------------
    h.append(f"""<h2 id="eleme">4. Eleme: hangi filtre kaç adayı eledi?</h2>
<p>Filtreler sırayla uygulandı. Her satırda o filtreden sonra kalan aday sayısı (çubuklar karekök ölçekli, küçük sayılar
da görünsün diye).</p>
<h3>Serious</h3>{funnel_html(fr, len(cs))}
<h3>Fatal</h3>{funnel_html(ff, len(cf))}
<p>Sıra önemli değil: beş filtreden geçen küme hangi sırayla uygulanırsa uygulansın aynı. Aşağıdaki tabloda her filtrenin
<b>tek başına</b> kaç adayı elediği ve kaç adayın <b>sadece o filtreye</b> takıldığı (diğer dördünü geçtiği) var.</p>
{table(["Filtre", "Serious: eleyen", "Serious: sadece bu", "Fatal: eleyen", "Fatal: sadece bu"], only_rows, num_cols=(1, 2, 3, 4))}
<div class="callout warn"><ul>
<li><b>Sırayla</b> uygulanınca en çok adayı <b>destek</b> eliyor ({n_(len(cs) - int(fr.loc['sup', 'remaining']))}), sonra
<b>lift</b> ({n_(int(fr.loc['nX', 'remaining']) - int(fr.loc['lift', 'remaining']))}). Çoğu kombinasyon ya nadir ya da riski
artırmıyor: adayların {pct((cs.lift < 1).mean(), 0)} kadarının lift'i 1'in bile altında.</li>
<li><b>Tek tek</b> bakınca en çok adaya takılan filtreler BH ({n_(int(cs.fails_sig.sum()))}) ve improvement
({n_(int(cs.fails_imp.sum()))}). Yani adayların çoğu birden fazla filtreye takılıyor; tek bir eşiği gevşetmek kural sayısını
pek artırmıyor.</li>
<li><b>Fatal</b>'da destek filtresi hiçbir adayı elemiyor: Fatal için eşik zaten aday olma eşiğiyle aynı ({meta_f['min_count']} ölümlü kaza).</li>
<li><b>Improvement</b> uzun kuralların çoğunu eliyor. Örnek: "tek araç" tek başına {pct(nv1_c.confidence, 1)} confidence veriyor.
{f'"Sürücü erkek + tek araç" {pct(male_nv1.confidence, 1)} veriyor: improvement {num(male_nv1.improvement, 3)} &lt; 0,02. Erkek eklemek bir şey katmıyor (sürücülerin çoğu zaten erkek), kural eleniyor.' if male_nv1 is not None else ''}</li>
<li><b>Fatal</b> adaylarının neredeyse hepsi improvement filtresine takılıyor: ölümlü kaza oranı {pct(meta_f['p_target'], 1)} olduğu için
2 puanlık artış çok büyük bir istek. Bu bilinçli bir seçim; Fatal'da sadece çok güçlü kurallar kalsın.</li></ul></div>
<h3>Her filtreden bir örnek</h3>
<p>Her filtrede ilk kez elenen adaylar arasında lift'i en yüksek olan (en az 30 kazalık):</p>
{table(["Filtre", "Elenen aday", "n(X)", "n(X, ciddi)", "Lift", "Neden"], ex_rows, num_cols=(2, 3, 4))}""")

    # --- kalanlar ---------------------------------------------------------------
    fat_row = [[rule_html(fat.antecedent), n_(fat.count_X), n_(fat.count_XT), pct(fat.confidence, 1), num(fat.lift, 2),
                "evet" if fat.productive else "hayır", f"{int(fat.folds_found)}/5",
                num(fat.heldout_lift_median, 2) if pd.notna(fat.heldout_lift_median) else "–"]]
    h.append(f"""<h2 id="kalan">5. Kalan 22 + 1 kural</h2>
<p>Bütün filtrelerden geçen kurallar, lift'e göre. Son iki sütun çapraz doğrulamadan: kural 5 denemenin kaçında yeniden
bulundu ve hiç görülmemiş kazalarda lift'i (medyan). <span class="badge b-good">güçlü</span> = productive ve en az 4/5.</p>
{table(["#", "Koşullar (X) → ciddi", "n(X)", "n(X, ciddi)", "Confidence", "Lift", "Improvement", "Productive", "Tekrar", "Görülmemiş kazada lift", "Durum"], surv, num_cols=(0, 2, 3, 4, 5, 6, 8, 9))}
<h3>Fatal (ölümlü kaza) kuralı</h3>
{table(["Koşullar (X) → ölümlü", "n(X)", "n(X, ölümlü)", "Confidence", "Lift", "Productive", "Tekrar", "Görülmemiş kazada lift"], fat_row, num_cols=(1, 2, 3, 4, 6, 7))}
<div class="callout info"><b>Görülmemiş kazalarda ne oldu?</b> Beş denemede bulunan bütün Serious kuralların
{pct(ovg.loc[SER, 'share_val_lift_gt1'], 0)} kadarı hiç görülmemiş kazalarda da lift &gt; 1 verdi (medyan lift
{num(ovg.loc[SER, 'median_disc_lift'], 2)} → {num(ovg.loc[SER, 'median_val_lift'], 2)}). Yani kurallar büyük ölçüde gerçek, ama
keşifte ölçülen lift biraz iyimser.</div>""")

    # --- ilginc ----------------------------------------------------------------
    dsing, dmult = lb["dark_vs_day_single"], lb["dark_vs_day_multi"]
    h.append(f"""<h2 id="ilginc">6. Neden önemli, neden ilginç?</h2>
<div class="card rulecard"><h3>6.1 Tek araçlı kaza: her şeyin merkezi</h3>
<p>"Tek araç" tek başına en güçlü ve en kararlı kural: {n_(nv1.count_X)} kaza, lift {num(nv1.lift, 2)}, 5/5 tekrar, görülmemiş
kazalarda lift {num(nv1.heldout_lift_median, 2)}. Neden önemli: tek araçlı kaza genelde araç devrilmesi, yol kenarındaki bir
nesneye ya da yayaya çarpma demek; çarpışmayı emecek ikinci bir araç yok ve hız çoğu zaman yüksek. (Bu veride çarpışma türü
araç sayısıyla tutarsız girildiği için bunu doğrudan kontrol edemiyoruz.) Diğer kuralların
çoğu aslında "tek araçlı kazada <b>hangi ek koşul</b> riski daha da artırıyor?" sorusunun cevabı.</p></div>
<div class="card rulecard"><h3>6.2 Karanlık sadece tek araçlı kazada tehlikeli</h3>
<p>Tek araçlı kazalarda karanlık, gün ışığına göre ciddi kaza ihtimalini artırıyor (odds oranı {num(dsing['or'], 2)}, p = {num(dsing['p'], 4)}).
Çok araçlı kazalarda karanlığın etkisi yok (odds oranı {num(dmult['or'], 2)}, p = {num(dmult['p'], 2)}). İki etkinin farkı da anlamlı
(p = {num(lb['interaction_dark_x_single']['p'], 3)}) ve 5 parçanın 5'inde aynı yönde.
Bu, verinin tamamına bakınca görünmeyen bir şey: bütün kazalarda karanlık neredeyse etkisiz görünüyor, çünkü iki grup birbirini
dengeliyor.</p>
<ul><li><b>Lambalar yanarken karanlık + tek araç</b>: {n_(lit.count_X)} kaza, lift {num(lit.lift, 2)}, 5/5 tekrar. Güçlü.</li>
<li><b>Aydınlatma yok + tek araç</b>: lift {num(dark_nl.lift, 2)} ile en yüksek lift'li kurallardan biri, ama sadece {n_(dark_nl.count_X)}
kaza ve 5 denemenin {int(dark_nl.folds_found)} tanesinde bulundu. <b>Yönü güvenilir, büyüklüğü belirsiz.</b> "Erkek sürücü"
eklenmiş hali ({n_(male_dark.count_X)} kaza) listenin başında ama hiçbir denemede yeniden bulunmadı: n(X) = 30 sınırında, şansa çok açık.</li></ul></div>
<div class="card rulecard"><h3>6.3 Akşam, cumartesi, yerleşim alanı</h3>
<ul><li><b>Akşam (18–24) + tek araç</b>: lift {num(eve.lift, 2)}, 5/5. İşveren aracını kullanan sürücüde (Employee) lift
{num(emp_eve.lift, 2)}, yine 5/5. Bu, iş sonrası yorgunluk ya da hız olabilir; veri bunu ayırt edemiyor.</li>
<li><b>Cumartesi + tek araç</b>: lift {num(sat.lift, 2)}, {int(sat.folds_found)}/5. Hafta sonu gecesi, alkol gibi açıklamalar akla
geliyor ama veride bunu doğrulayacak bir değişken yok.</li>
<li><b>Yerleşim alanı + tek araç</b>: lift {num(resid.lift, 2)}, 5/5. Yerleşim alanında karanlıkta (lambalar yanarken) tek araçlı
kazaların {pct(svm.loc['Residential area + dark, lights lit', 'serious_rate'], 0)} kadarı ciddi
({n_(svm.loc['Residential area + dark, lights lit', 'accidents'])} kaza). Yaya trafiği burada rol oynuyor olabilir.</li></ul></div>
<div class="card rulecard f"><h3>6.4 Ölümlü kaza: lambalar yanarken karanlıkta tek araç</h3>
<p>Fatal için kalan tek kural. Bu koşulda {n_(fat.count_X)} kazanın {n_(fat.count_XT)} tanesi ölümlü ({pct(fat.confidence, 1)};
tabanda {pct(meta_f['p_target'], 1)}). İlginç olan: lambalar yanarken karanlık, kaza <b>ciddi</b> olduğunda onun <b>ölümlü</b>
olma ihtimalini de artırıyor (ciddi kazalar içinde ölümlü payı {pct(lad.loc['Dark, lights lit', 'p_fatal_given_serious_with'], 0)} vs
{pct(lad.loc['Dark, lights lit', 'p_fatal_given_serious_without'], 0)}). Tek araç ise sadece ciddi olma ihtimalini artırıyor, ciddi kaza
içinde ölümlü payını değiştirmiyor ({pct(lad.loc['Single vehicle', 'p_fatal_given_serious_with'], 1)} vs
{pct(lad.loc['Single vehicle', 'p_fatal_given_serious_without'], 1)}). Yani iki koşul şiddetin farklı basamaklarında etkili.</p></div>
<div class="card rulecard"><h3>6.5 Kurallarda görünmeyen ama keşif analizinde çıkanlar</h3>
<ul><li><b>18 yaş altı sürücü</b> kurallarda yok: tek başına lift'i düşük. Ama araç sayısına göre düzeltilince odds oranı
{num(strat.loc['Driver under 18', 'or_adjusted_for_vehicles'], 2)} ve 5 parçanın 5'inde 1'in üstünde. Genç sürücüler daha çok
çok araçlı (daha hafif) kazalarda olduğu için etkileri gizleniyor. Aday tablosunda "18 yaş altı + tek araç" var:
{n_(u18.count_X)} kaza, lift {num(u18.lift, 2)}; sadece destek eşiğine takılıyor.</li>
<li><b>Kamyonlar zıt yönde</b>: 11–40 q kamyon riski artırıyor (düzeltilmiş OR {num(strat.loc['Lorry (11-40 q)', 'or_adjusted_for_vehicles'], 2)}),
41–100 q kamyon azaltıyor ({num(strat.loc['Lorry (41-100 q)', 'or_adjusted_for_vehicles'], 2)}). Hepsi "kamyon" diye birleştirilince
etki kayboluyor ({num(strat.loc['Any lorry', 'or_adjusted_for_vehicles'], 2)}).</li>
<li><b>Tek araçlı yaya çarpması, kavşak dışında</b>: {n_(svm.loc['Pedestrian collision + no junction', 'accidents'])} kazanın
{pct(svm.loc['Pedestrian collision + no junction', 'serious_rate'], 0)} kadarı ciddi (5/5 parçada tek araçlı diğer kazalardan yüksek).
Destek eşiğinin altında kaldığı için kural olarak çıkmadı.</li></ul></div>""")

    # --- yakin -----------------------------------------------------------------
    h.append(f"""<h2 id="yakin">7. Elenen ama dikkat çekenler</h2>
<h3>7.1 Sadece bir filtreye takılanlar</h3>
<p>Dört filtreyi geçip tek bir filtreye takılan ve en az 30 kazada görülen {n_(len(near))} aday var
({', '.join(f"{n_(v)} tanesi {dict((k, nm) for k, nm, _ in FILTERS)[k]}" for k, v in near_counts.items())}).
Lift'i en yüksek 12 tanesi:</p>
{table(["Aday", "n(X)", "n(X, ciddi)", "Lift", "Takıldığı filtre"], near_rows, num_cols=(1, 2, 3))}
<p class="small">Bunlar "neredeyse kural". Destek eşiğine takılanlar nadir ama güçlü; improvement'a takılanlar ise kısa
hallerinin söylediğini tekrar ediyor. Sunumda "kural" olarak değil, "takip edilecek aday" olarak anılmalılar.</p>
<h3>7.2 Riski düşüren koşullar (lift &lt; 1)</h3>
<p>Kural araması sadece riski <b>artıran</b> koşulları arıyor. Ama aday tablosunda riski düşürenler de var. En az 200 kazada
görülen ve lift'i en düşük 10 aday:</p>
{table(["Aday", "n(X)", "n(X, ciddi)", "Confidence", "Lift"], prot_rows, num_cols=(1, 2, 3, 4))}
<p>{n_multi_prot} / {len(prot)} tanesi çok araçlı (2 ya da 3 araç) kazalar: çok araçlı kazalar genelde daha hafif. Keşif analizinde riski düşüren alt gruplar ayrıca
sistematik olarak tarandı: {len(sg_prot)} alt grup seçildi, sadece {len(sg_prot_robust)} tanesi görülmemiş kazalarda tutarlı çıktı.
Koruyucu bulgular, risk bulgularından daha zayıf.</p>""")

    # --- oneri -----------------------------------------------------------------
    h.append(f"""<h2 id="oneri">8. Öneriler: hangi koşullarda dikkat?</h2>
<p>Bunlar kuralların söylediği risk durumları. Neden-sonuç kanıtı değiller; politika önerisi olarak sunulacaksa "bu
durumlarda ciddi kaza oranı belirgin şekilde yüksek, araştırılmalı" diye sunulmalı.</p>
<div class="steps">
<div class="step"><b>Tek araçlı kazalar öncelikli</b>Ciddi kaza oranı ortalamanın {num(nv1.lift, 1)} katı. Yol kenarı
güvenlik önlemleri (bariyer, yol kenarındaki sabit nesnelerin kaldırılması), devrilme ve yoldan çıkma riskine karşı hız denetimi.</div>
<div class="step"><b>Karanlıkta, özellikle tek araçlı sürüşte</b>Karanlık tek araçlı kazalarda riski artırıyor. Aydınlatmasız
yolların aydınlatılması, yansıtıcı yol çizgileri ve işaretler. Lambalar yansa bile risk yüksek ve ölümlü kaza kuralı tam bu durum:
aydınlatma tek başına yeterli değil, gece hız denetimi de gerekiyor olabilir.</div>
<div class="step"><b>Akşam saatleri ve cumartesi</b>Tek araçlı kazalarda akşam 18–24 ve cumartesi riski yüksek. Bu saatlerde
denetim ve kampanyalar (yorgunluk, alkol, hız).</div>
<div class="step"><b>İşveren aracı kullanan sürücüler, akşam</b>Çalışan sürücülerin akşam tek araçlı kazaları riskli. İşverenler için
çalışma saati / dinlenme kuralları ve sürücü eğitimi.</div>
<div class="step"><b>Yerleşim alanları</b>Yerleşim alanında tek araçlı kazalar riskli, karanlıkta daha da fazla. Yerleşim içi hız
sınırları ve yaya geçitlerinin aydınlatılması.</div></div>""")

    # --- tablo -----------------------------------------------------------------
    h.append(f"""<h2 id="tablo">9. Bütün adaylar (aranabilir tablo)</h2>
<p>Serious için {n_(len(cs))}, Fatal için {n_(len(cf))} aday. Başlığa tıklayınca sıralanır. Arama kutusu Türkçe ve İngilizce
değerlerde arar (ör. <code>karanlık</code> değil <code>darkness</code> ya da <code>Işık</code>; birden fazla kelime yazılırsa
hepsini içerenler). "Durum" sütununda adayın takıldığı <b>bütün</b> filtreler var.</p>
<div class="ctrl">
<label>Hedef <select id="tg"><option value="{SER}">Serious (ciddi + ölümlü)</option><option value="{FAT}">Fatal (ölümlü)</option></select></label>
<label>Durum <select id="st"><option value="all">hepsi</option><option value="kept">kalanlar</option>
<option value="near">sadece bir filtreye takılanlar</option>
{''.join(f'<option value="f{i}">{esc(nm)} filtresine takılanlar</option>' for i, (_, nm, _) in enumerate(FILTERS))}
{''.join(f'<option value="o{i}">sadece {esc(nm)} filtresine takılanlar</option>' for i, (_, nm, _) in enumerate(FILTERS))}
</select></label>
<label>Koşul sayısı <select id="k"><option value="0">hepsi</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></label>
<label>En az n(X) <input id="mn" type="number" min="0" step="10" value="0" style="width:80px"></label>
<label>Ara <input id="q" type="text" placeholder="ör. Araç sayısı = 1 darkness"></label></div>
<div class="pager"><button id="prev">‹ önceki</button><button id="next">sonraki ›</button><span id="info" class="small"></span></div>
<div class="tbl"><table id="ctable"><thead><tr></tr></thead><tbody></tbody></table></div>
<p class="small">Destek = n(X ve hedef) / {n_(N)}. MMS eşiği = bu adayın geçmesi gereken destek. BH p = düzeltilmiş p-değeri.
Productive sadece kalan kurallar için hesaplanıyor. Aynı tablo CSV olarak <code>outputs/huseyin_association_v2_candidates/</code>
klasöründe.</p>""")

    # --- sinir / dosya ----------------------------------------------------------
    h.append(f"""<h2 id="sinir">10. Sınırlamalar</h2>
<ul><li><b>Birliktelik, nedensellik değil.</b> "Cumartesi" riski artırmıyor olabilir; cumartesi başka bir şeyle (alkol, hız,
gece trafiği) birlikte geliyor olabilir.</li>
<li><b>Veri kalitesi.</b> Çarpışma türü araç sayısından bağımsız girilmiş, ışık ile saat bazen çelişiyor, kaza bölgesi aynı kazanın
satırlarında rastgele değişiyor (veri seti sayfası, bölüm 8). "Tek araç" = kayıtta araç sayısı 1.</li>
<li><b>Küçük gruplar.</b> n(X) = 30 civarındaki kurallar (aydınlatmasız karanlık) şansa açık; lift'leri yüksek ama kararsız.</li>
<li><b>Tek bir ayar seti.</b> Eşikler (lift 1,2, n(X) 30, improvement 0,02) ana koşunun duyarlılık analizinde değiştirildi;
"tek araç" bütün ayarlarda kalıyor, sınırdaki kurallar ayarla gelip gidiyor.</li>
<li><b>Holdout açılmadı.</b> Bütün sayılar development'tan. Son kontrol, bütün kararlar dondurulduktan sonra holdout'ta bir kez yapılacak.</li></ul>
<h2 id="dosya">11. Dosyalar</h2>
<ul><li>Script: <code>experiments/huseyin_association_candidates_explainer.py</code> (kural madenciliğini ana koşuyla aynı ayarlarla
yeniden çalıştırır; kalan kuralların ana koşuyla birebir aynı olduğunu kontrol eder)</li>
<li>Adaylar: <code>outputs/huseyin_association_v2_candidates/candidates_target_Serious.csv</code>,
<code>candidates_severity_original_Fatal_injury.csv</code>, <code>funnel.csv</code></li>
<li>Ana koşu: <code>outputs/huseyin_association_v2_accident/</code>; keşif analizi: <code>outputs/huseyin_association_v2_insights/</code></li>
<li>Veri seti rehberi: <code>experiments/results/huseyin_dataset_explainer.html</code></li></ul>
<footer>Rakamlar script çalışırken hesaplandı; metindeki iddialar assert ile kontrol ediliyor. Development: {n_(N)} kaza.
Holdout kullanılmadı.</footer>
<script type="application/json" id="cdata">{build_js_data({SER: cs, FAT: cf}, M['names'])}</script>
<script>{JS}</script>
</main></body></html>""")
    return "\n".join(h)


def main() -> None:
    M = mine()
    acc, ins = load_run()
    # ana kosuyla ayni ayarlar mi?
    run_assoc = acc["CFG"]["association_settings"]
    now = json.loads(json.dumps(M["assoc"]))
    if {k: v for k, v in now.items()} != run_assoc:
        raise ValueError("config.ASSOCIATION changed since the accident run; rerun huseyin_association_rules.py first.")
    if acc["CFG"]["split"]["split_sha256_lf"] != M["info"]["split_sha256_lf"]:
        raise ValueError("Different split file than the accident run.")
    C, funnel_rows = {}, []
    for t, csvname in ((SER, "R"), (FAT, "F")):
        mt = M["mined"][t]
        c = label_candidates(mt["candidates"], mt["rules"], M["assoc"], mt["min_improvement_used"])
        kept = set(c.loc[c.kept, "rule_key"])
        expected = set(acc[csvname]["antecedent"].map(key_of))
        if kept != expected:
            raise AssertionError(f"{t}: kept candidates differ from the accident run's dev rules")
        C[t] = c
        alive = pd.Series(True, index=c.index)
        for k, nm, _ in FILTERS:
            alive &= ~c[f"fails_{k}"]
            funnel_rows.append({"target": t, "step": k, "filter": nm, "remaining": int(alive.sum()),
                                "fails_alone": int(c[f"fails_{k}"].sum()),
                                "only_this_filter": int((c[f"fails_{k}"] & (c.n_failed == 1)).sum())})
    funnel = pd.DataFrame(funnel_rows)
    possible = possible_itemsets(M["names"], M["assoc"]["max_antecedent_len"])
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["antecedent", "n_conditions", "count_X", "count_XT", "support", "confidence", "lift", "coverage",
            "improvement", "mis_threshold", "p_value", "p_adj_BH"] + [f"fails_{k}" for k, _, _ in FILTERS] + \
           ["n_failed", "first_failed", "kept", "productive"]
    for t, c in C.items():
        c.sort_values("lift", ascending=False)[cols].to_csv(
            OUT / f"candidates_{t.replace('=', '_').replace(' ', '_')}.csv", index=False, encoding="utf-8-sig",
            float_format="%.6g")
    funnel.to_csv(OUT / "funnel.csv", index=False, encoding="utf-8-sig")
    facts = {"possible_itemsets": possible, "items": len(M["names"]), "features": len(M["feats"]),
             "candidates": {t: int(len(c)) for t, c in C.items()}, "kept": {t: int(c.kept.sum()) for t, c in C.items()},
             "meta": {t: {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                          for k, v in M["mined"][t]["meta"].items()} for t in C},
             "split_sha256_lf": M["info"]["split_sha256_lf"], "holdout_used": False}
    (OUT / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    html_text = build_html(M, C, acc, ins, funnel, possible, facts)
    HTML_OUT.write_text(html_text, encoding="utf-8")
    print(f"HTML: {HTML_OUT.relative_to(ROOT)} ({len(html_text) / 1024:.0f} KB); tables: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
