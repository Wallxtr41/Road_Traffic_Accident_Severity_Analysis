"""huseyin_association_row_candidates_explainer.py - Satir duzeyi association kurallari: butun adaylar + sade anlatim
=====================================================================================================================
Kaza duzeyi sayfasinin (huseyin_association_candidates_explainer.py) satir sayan esi. Ayni split v2, ayni ayarlar;
tek fark sayim birimi: her SATIR (arac/surucu) bir sepet.

Ne yapar (sadece development; holdout okunmaz):
  1. Satir duzeyindeki koşunun (huseyin_association_rules.py --unit row -> outputs/huseyin_association_v2/) kural
     madenciligini AYNI ayarlarla yeniden calistirir ve filtrelerden ONCEKI butun aday kurallari alir.
  2. Her aday icin hangi filtreden gectigini / elendigini yazar; filtrelerden gecenlerin satir kosusunun
     dev_rules_*.csv dosyalarindakiyle BIREBIR ayni oldugunu assert eder.
  3. Her adayin kac farkli KAZADAN geldigini sayar ve kaza duzeyi aday tablosundaki (huseyin_association_v2_candidates)
     durumunu ekler: ayni kosul kaza sayilinca kaliyor mu, hangi filtreye takiliyor?
  4. Satir ve kaza sayiminin neden farkli kurallar sectigini, kalan kurallari ve elenenleri sade Turkce anlatir;
     butun adaylari aranabilir bir tabloda verir.

Calistirma (proje klasorunden; once satir kosusu, kaza kosusu, insights ve kaza aday sayfasi calismis olmali):
    python experiments/huseyin_association_row_candidates_explainer.py

Ciktilar:
    outputs/huseyin_association_v2_row_candidates/candidates_<hedef>.csv, funnel.csv, unit_comparison.csv, facts.json
    experiments/results/huseyin_association_v2_row_candidates_explainer.html
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import experiments.huseyin_association_rules as H  # noqa: E402
from experiments.huseyin_association_candidates_explainer import (  # noqa: E402
    EXTRA_CSS, FAT, FILTERS, NV1, SER, assert_claims, fail_badges, item_tr, key_of, label_candidates,
    possible_itemsets, rule_html)
from experiments.huseyin_association_explainer import CSS, esc, n_, num, pct, table  # noqa: E402

ROW_RUN, ACC_RUN, INS_RUN = "huseyin_association_v2", "huseyin_association_v2_accident", "huseyin_association_v2_insights"
ACC_CAND = ROOT / "outputs" / "huseyin_association_v2_candidates"
OUT = ROOT / "outputs" / "huseyin_association_v2_row_candidates"
HTML_OUT = ROOT / "experiments" / "results" / "huseyin_association_v2_row_candidates_explainer.html"
RULE_FILES = {SER: "dev_rules_target_Serious", FAT: "dev_rules_severity_original_Fatal_injury"}
CAND_FILES = {SER: "candidates_target_Serious", FAT: "candidates_severity_original_Fatal_injury"}
DARK_NL = "Light_conditions=Darkness - no lighting"
NIGHT = "Time_period=Night (00-06)"
U18 = "Age_band_of_driver=Under 18"
ACC_LEVEL_COLS = ("Light_conditions", "Weather_conditions", "Road_surface_conditions", "Time_period", "Day_of_week")


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def mine():
    raw_dev, dev_ids, outer, groups, info = H.load_development()
    data = H.prepare_data(raw_dev)
    assoc = H.association_settings()
    feats = H.select_features(data.feature_cols, assoc.get("features"), where="ASSOCIATION")
    mined = H.mine_targets(data.df, feats, assoc, None)          # units=None: satir modu (src/association.py aynen)
    B, names = H.build_items(data.df, feats, H.EXCLUDED_ITEM_VALUES)
    units = H.check_units(groups, len(data.df))
    return dict(info=info, assoc=assoc, feats=feats, mined=mined, names=list(names), data=data, B=B, units=units)


def add_accident_counts(c: pd.DataFrame, M: dict, t: str) -> pd.DataFrame:
    """Her aday: X'i tasiyan satiri olan kaza sayisi (acc_X) ve bunlardan ciddi olanlar (acc_XT; kaza duzeyi tanim:
    kazanin en az bir satiri hedef)."""
    starts = H.unit_starts(M["units"])
    col, value = t.split("=", 1)
    tvec = (M["data"].df[col].astype(str) == value).to_numpy()
    t_unit = H.unit_any(tvec, starts)
    aX, aXT = [], []
    for X in c["items"]:
        xu = H.unit_any(np.logical_and.reduce(M["B"][:, list(X)], axis=1), starts)
        aX.append(int(xu.sum()))
        aXT.append(int((xu & t_unit).sum()))
    return c.assign(acc_X=aX, acc_XT=aXT, rows_per_accident=c["count_X"] / np.asarray(aX))


def load_runs():
    def csv(run, name):
        return pd.read_csv(ROOT / "outputs" / run / f"{name}.csv", encoding="utf-8-sig")
    row = {t: csv(ROW_RUN, f) for t, f in RULE_FILES.items()}
    row["OV"] = csv(ROW_RUN, "crossfit_overall")
    row["CFG"] = json.loads((ROOT / "outputs" / ROW_RUN / "experiment_config.json").read_text(encoding="utf-8"))
    acc = {t: csv(ACC_RUN, f) for t, f in RULE_FILES.items()}
    acc["CFG"] = json.loads((ROOT / "outputs" / ACC_RUN / "experiment_config.json").read_text(encoding="utf-8"))
    acc_cand = {t: pd.read_csv(ACC_CAND / f"{f}.csv", encoding="utf-8-sig") for t, f in CAND_FILES.items()}
    acc_facts = json.loads((ACC_CAND / "facts.json").read_text(encoding="utf-8"))
    ins = {k: csv(INS_RUN, k) for k in ["unit_by_vehicles", "unit_cross_measurement", "stratified_effects",
                                         "light_by_vehicles"]}
    return row, acc, acc_cand, acc_facts, ins


def attach_accident_status(c: pd.DataFrame, ac: pd.DataFrame) -> pd.DataFrame:
    """Kaza duzeyi aday tablosundan: ayni kosul kaza sayilinca aday mi, kaldi mi, ilk hangi filtreye takildi?"""
    a = ac.assign(rule_key=ac["antecedent"].map(key_of)).set_index("rule_key")
    m = c["rule_key"].map(a["first_failed"])
    return c.assign(acc_status=m.fillna("not_candidate"), acc_lift=c["rule_key"].map(a["lift"]),
                    acc_p_adj=c["rule_key"].map(a["p_adj_BH"]),
                    acc_mask=c["rule_key"].map(
                        a[[f"fails_{k}" for k, _, _ in FILTERS]].astype(int).dot([1 << i for i in range(len(FILTERS))])))


def wet_weather_table(M: dict) -> pd.DataFrame:
    """Kesif: ıslak / kuru zemin x hava (Normal / Raining), satir ve kaza duzeyinde ciddi orani."""
    df = M["data"].df
    starts = H.unit_starts(M["units"])
    t = (df["target"].astype(str) == "Serious").to_numpy()
    t_unit = H.unit_any(t, starts)
    rows = []
    for surf in ["Dry", "Wet or damp"]:
        for w in ["Normal", "Raining"]:
            m = ((df["Road_surface_conditions"].astype(str) == surf) & (df["Weather_conditions"].astype(str) == w)).to_numpy()
            xu = H.unit_any(m, starts)
            rows.append({"surface": surf, "weather": w, "rows": int(m.sum()), "rows_serious": int((m & t).sum()),
                         "accidents": int(xu.sum()), "accidents_serious": int((xu & t_unit).sum())})
    r = pd.DataFrame(rows)
    return r.assign(rate_rows=r.rows_serious / r.rows, rate_accidents=r.accidents_serious / r.accidents)


def wet_normal_vs_rain_p(wet: pd.DataFrame) -> float:
    """Islak zeminde normal hava vs yagmur: kaza duzeyinde iki yonlu Fisher p (kesif, coklu test duzeltmesi yok).
    Ayni kaza iki gruba birden girebilir mi? Hava ve zemin kaza anahtarinda, bir kaza tek bir hucrede."""
    from scipy.stats import fisher_exact
    w = wet.set_index(["surface", "weather"])
    a, b = w.loc[("Wet or damp", "Normal")], w.loc[("Wet or damp", "Raining")]
    return float(fisher_exact([[a.accidents_serious, a.accidents - a.accidents_serious],
                               [b.accidents_serious, b.accidents - b.accidents_serious]])[1])


# -----------------------------------------------------------------------------
# HTML parcalari
# -----------------------------------------------------------------------------
ROW_CSS = """
.fb.acc{background:#dfeee6;color:#24553b}.fb.nc{background:#ececec;color:#666}
.cmp td{font-size:13px}
"""

ACC_STATUS_TR = {"kept": "kaldı", "sup": "Destek (MMS)", "nX": "n(X) ≥ 30", "lift": "Lift ≥ 1,2",
                 "imp": "Improvement ≥ 0,02", "sig": "BH anlamlılık", "not_candidate": "aday değil"}


def acc_badge(status: str, mask=None) -> str:
    """Kaza sayimindaki durum. mask verilirse adayin takildigi BUTUN filtreler (ilk takildigi degil)."""
    if status == "kept":
        return "<span class='fb kept'>kaldı</span>"
    if status == "not_candidate":
        return "<span class='fb nc'>aday değil</span>"
    if mask is None or pd.isna(mask):
        return f"<span class='fb {status}'>{esc(ACC_STATUS_TR[status])}</span>"
    return "".join(f"<span class='fb {k}'>{esc(nm)}</span>" for i, (k, nm, _) in enumerate(FILTERS) if int(mask) & (1 << i))


def build_js_data(C_by_target: dict, names: list[str]) -> str:
    idx = {nm: i for i, nm in enumerate(names)}
    out = {"items": [item_tr(n) for n in names], "raw": names, "targets": {}}
    codes = {k: i for i, (k, _, _) in enumerate(FILTERS)}
    for t, c in C_by_target.items():
        rows = []
        for r in c.itertuples(index=False):
            mask = sum(1 << codes[k] for k in codes if getattr(r, f"fails_{k}"))
            amask = -1 if pd.isna(r.acc_mask) else int(r.acc_mask)
            rows.append([[idx[i] for i in r.antecedent.split(" AND ")], int(r.count_X), int(r.count_XT),
                         round(float(r.support), 5), round(float(r.confidence), 4), round(float(r.lift), 3),
                         round(float(r.improvement), 4), float(f"{r.p_adj_BH:.3g}"), round(float(r.mis_threshold), 5),
                         mask, -1 if pd.isna(r.productive) else int(bool(r.productive)), int(r.acc_X), amask])
        out["targets"][t] = rows
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


JS = r"""
const D = JSON.parse(document.getElementById('cdata').textContent);
const FN = ['Destek (MMS)','n(X) ≥ 30','Lift ≥ 1,2','Improvement ≥ 0,02','BH anlamlılık'];
const FC = ['sup','nX','lift','imp','sig'];
// satir: [items, nX satir, nXT satir, destek, conf, lift, imp, BH p, MMS, maske, productive, nX kaza, kaza maskesi]
const COLS = [ // [baslik, satir->deger, sayi mi]
 ['Koşullar (X)', r => r.text, false], ['Koşul sayısı', r => r.k, true], ['n(X) satır', r => r.r[1], true],
 ['n(X) kaza', r => r.r[11], true], ['Satır / kaza', r => r.r[1] / r.r[11], true],
 ['n(X ve hedef) satır', r => r.r[2], true], ['Destek', r => r.r[3], true], ['Confidence', r => r.r[4], true],
 ['Lift', r => r.r[5], true], ['Improvement', r => r.r[6], true], ['BH p', r => r.r[7], true],
 ['MMS eşiği', r => r.r[8], true], ['Satır sayımında', r => r.r[9], true], ['Kaza sayımında', r => r.r[12], true]];
let rows = [], view = [], page = 0, sortCol = 8, sortDir = -1;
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
  const ac = document.getElementById('ac').value;
  const mn = +document.getElementById('mn').value || 0;
  view = rows.filter(o => {
    const m = o.r[9], a = o.r[12];
    if (st === 'kept' && m !== 0) return false;
    if (st === 'near' && !(m !== 0 && (m & (m - 1)) === 0)) return false;
    if (st.startsWith('f') && !(m & (1 << +st.slice(1)))) return false;
    if (st.startsWith('o') && m !== (1 << +st.slice(1))) return false;
    if (ac === 'kept' && a !== 0) return false;
    if (ac === 'lost' && !(a > 0)) return false;
    if (ac === 'nc' && a !== -1) return false;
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
function abadges(a) {
  if (a === -1) return "<span class='fb nc'>aday değil</span>";
  if (a === 0) return "<span class='fb kept'>kaldı</span>";
  let s = ''; for (let i = 0; i < 5; i++) if (a & (1 << i)) s += `<span class='fb ${FC[i]}'>${FN[i]}</span>`; return s;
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
    <td class='n'>${o.k}</td><td class='n'>${r[1].toLocaleString('tr-TR')}</td><td class='n'>${r[11].toLocaleString('tr-TR')}</td>
    <td class='n'>${fmt(r[1] / r[11], 2)}</td><td class='n'>${r[2].toLocaleString('tr-TR')}</td>
    <td class='n'>%${fmt(r[3] * 100, 2)}</td><td class='n'>%${fmt(r[4] * 100, 1)}</td><td class='n'><b>${fmt(r[5], 2)}</b></td>
    <td class='n'>${fmt(r[6], 3)}</td><td class='n'>${pfmt(r[7])}</td><td class='n'>%${fmt(r[8] * 100, 2)}</td>
    <td>${badges(r[9], r[10])}</td><td>${abadges(r[12])}</td></tr>`; }).join('');
  const pages = Math.max(1, Math.ceil(view.length / PER));
  document.getElementById('info').textContent = `${view.length.toLocaleString('tr-TR')} aday (toplam ${rows.length.toLocaleString('tr-TR')}) · sayfa ${page + 1} / ${pages}`;
}
document.getElementById('tg').onchange = e => load(e.target.value);
['q', 'st', 'k', 'mn', 'ac'].forEach(id => document.getElementById(id).addEventListener('input', apply));
document.getElementById('prev').onclick = () => { if (page > 0) { page--; render(); } };
document.getElementById('next').onclick = () => { if ((page + 1) * PER < view.length) { page++; render(); } };
load(document.getElementById('tg').value);
"""


def build_html(M, C, row, acc, ins, funnel, possible, cmp, wet) -> str:
    info = M["info"]
    cs, cf = C[SER], C[FAT]
    meta_s, meta_f = M["mined"][SER]["meta"], M["mined"][FAT]["meta"]
    R = row[SER].assign(rule_key=lambda d: d["antecedent"].map(key_of))
    R = R.assign(strong=R["productive"] & (R["folds_found"] >= 4))
    F = row[FAT]
    AR = acc[SER]
    N, base, nT = meta_s["N"], meta_s["p_target"], meta_s["n_target"]
    n_acc = int(info["n_accident_groups"]) if "n_accident_groups" in info else int(len(H.unit_starts(M["units"])))
    ov = row["OV"]
    ovb = ov[ov.setting == "baseline"].set_index(["scheme", "target"])
    ov_g, ov_r = ovb.loc[("accident-grouped", SER)], ovb.loc[("row-level", SER)]
    ov_gf, ov_rf = ovb.loc[("accident-grouped", FAT)], ovb.loc[("row-level", FAT)]
    ubv = ins["unit_by_vehicles"].set_index("vehicles")
    ucm = ins["unit_cross_measurement"].set_index(["selected_by", "measured_in"])
    strat = ins["stratified_effects"].set_index("condition")
    kept = cs[cs.kept].set_index("rule_key")
    ck = cs.set_index("rule_key")

    def rr(a):  # satir kosusundaki kural
        return R[R.rule_key == key_of(a)].iloc[0]
    nv1 = rr(NV1)
    nojn = rr(f"Types_of_Junction=No junction AND {NV1}")
    dnl_nv1 = rr(f"{DARK_NL} AND {NV1}")
    dnl = rr(DARK_NL)
    night = rr(NIGHT)
    u18 = rr(U18)
    wetn = rr("Road_surface_conditions=Wet or damp AND Weather_conditions=Normal")
    lit = rr(f"Light_conditions=Darkness - lights lit AND {NV1}")
    fat = F.iloc[0]
    u18_nv1 = ck.loc[key_of(f"{U18} AND {NV1}")]
    sat_nv1 = ck.loc[key_of(f"Day_of_week=Saturday AND {NV1}")]

    common, row_only, acc_only = cmp["common"], cmp["row_only"], cmp["acc_only"]
    ro = kept.loc[sorted(row_only)]
    ro_status = ro["acc_status"].value_counts()
    ao = pd.DataFrame({"rule_key": sorted(acc_only)})
    ao["row_status"] = ao.rule_key.map(lambda k: ck.loc[k, "first_failed"] if k in ck.index else "not_candidate")
    ao["row_n_failed"] = ao.rule_key.map(lambda k: int(ck.loc[k, "n_failed"]) if k in ck.index else -1)
    n_dnl_rules = int(R.antecedent.str.contains(DARK_NL, regex=False).sum())
    dnl_R = R[R.antecedent.str.contains(DARK_NL, regex=False)]
    n_nv1_rules = int(R.antecedent.map(lambda a: NV1 in a.split(" AND ")).sum())
    n_nv1_acc = int(AR.antecedent.map(lambda a: NV1 in a.split(" AND ")).sum())

    def has_acc_level(k):
        return any(i.split("=", 1)[0] in ACC_LEVEL_COLS for i in k.split(" AND "))
    ro_rpa = ro["rows_per_accident"]
    common_rpa = kept.loc[sorted(common), "rows_per_accident"]
    ro_acc_level = int(sum(has_acc_level(k) for k in ro.index))
    ao_sup = ao[ao.row_status != "not_candidate"]
    ao_nc = ao[ao.row_status == "not_candidate"]
    ao_nc_dnl = int(ao_nc.rule_key.str.contains(DARK_NL, regex=False).sum())

    # --- iddialar ---------------------------------------------------------------
    assert_claims(len(R) == 21 and len(F) == 1 and int(R.strong.sum()) == 9, "21 + 1 kural, 9 guclu")
    assert_claims(len(common) == 5 and len(row_only) == 16 and len(acc_only) == 17, "5 ortak, 16 sadece satir, 17 sadece kaza")
    assert_claims(all(NV1 in k.split(" AND ") for k in common), "ortak kurallarin hepsinde tek arac")
    ao_sup_only = int((ao_sup.row_n_failed == 1).sum())
    ao_also_imp = ao_sup[ao_sup.row_n_failed > 1]
    assert_claims((ao_sup.row_status == "sup").all() and
                  all(set(f for f, _, _ in FILTERS if ck.loc[k, f"fails_{f}"]) == {"sup", "imp"} and ck.loc[k, "improvement"] > 0.009
                      for k in ao_also_imp.rule_key),
                  "kaza kurallari satirda destege takiliyor; bir kismi ayrica improvement'a (0,010-0,016)")
    assert_claims(all(0.0095 <= ck.loc[k, "improvement"] < 0.0165 for k in ao_also_imp.rule_key), "improvement araligi 0,010-0,016")
    assert_claims(len(ao_nc) == 3 and ao_nc_dnl == 3, "satirda aday olmayan 3 kaza kurali aydinlatmasiz karanlik")
    assert_claims(set(ro_status.index) <= {"sig", "imp", "lift"}, "satir kurallari kazada sig/imp/lift'e takiliyor")
    assert_claims(ro_rpa.median() > 1.4 and common_rpa.median() < 1.2, "satir kurallari kaza basina daha cok satir")
    assert_claims(ro_acc_level >= len(ro) - 4, "satir kurallarinin cogu kaza duzeyi kosul iceriyor")
    assert_claims(n_dnl_rules == 6 and dnl_R.folds_found.max() <= 4 and dnl_R.accidents_X.max() <= 84,
                  "aydinlatmasiz karanlik ailesi: 6 kural, kucuk, en fazla 4/5")
    assert_claims(nv1.folds_found == 5 and nojn.folds_found == 5 and u18.folds_found == 5, "5/5 kurallar")
    assert_claims(u18.productive and ck.loc[key_of(U18), "acc_status"] == "lift", "18 alti: satirda kural, kazada lift'e takiliyor")
    assert_claims(strat.loc["Driver under 18", "folds_adjusted_or_gt1"] == 5, "18 alti duzeltilmis OR 5/5")
    assert_claims(night.folds_found == 3 and night.heldout_lift_median < 1.05 and ck.loc[NIGHT, "acc_status"] == "sig",
                  "gece: zayif tekrar, kazada BH'ye takiliyor")
    assert_claims(wetn.folds_found == 3 and wetn.heldout_lift_median < 1.1, "islak + normal hava zayif")
    assert_claims(u18_nv1.first_failed == "sup" and u18_nv1.n_failed == 1 and sat_nv1.first_failed == "sup", "18 alti + tek arac destege takiliyor")
    assert_claims(ov_r["share_val_lift_gt1"] > ov_g["share_val_lift_gt1"] + 0.1, "satir bazli fold'lar iyimser")
    assert_claims(ov_gf["median_val_lift"] < 1 and ov_rf["median_val_lift"] > 2, "Fatal: kaza fold'larinda tutmuyor")
    assert_claims(ucm.loc[("accident", "accidents"), "share_lift_gt1"] > ucm.loc[("row", "accidents"), "share_lift_gt1"] + 0.15,
                  "kaza secimi gorulmemis kazalarda daha iyi")
    wet_i = wet.set_index(["surface", "weather"])
    assert_claims(wet_i.loc[("Wet or damp", "Normal"), "rate_rows"] > wet_i.loc[("Wet or damp", "Raining"), "rate_rows"],
                  "islak zeminde normal hava > yagmur (satir)")
    assert_claims(wet_i.loc[("Wet or damp", "Normal"), "rate_accidents"] > wet_i.loc[("Wet or damp", "Raining"), "rate_accidents"],
                  "islak zeminde normal hava > yagmur (kaza)")
    assert_claims(wet_i.loc[("Dry", "Raining"), "rows"] < 20, "kuru zemin + yagmur cok az")
    wet_p = wet_normal_vs_rain_p(wet)
    lbv = ins["light_by_vehicles"].set_index(["vehicles", "light"])
    dnl_s, dnl_m = lbv.loc[("single vehicle", "Darkness - no lighting")], lbv.loc[("2+ vehicles", "Darkness - no lighting")]
    dnl_ser_single, dnl_ser_total = int(dnl_s.serious), int(dnl_s.serious + dnl_m.serious)
    dnl_single_rate, dnl_multi_rate = float(dnl_s.serious_rate), float(dnl_m.serious_rate)
    assert_claims(dnl_ser_single >= 0.8 * dnl_ser_total and dnl_single_rate > 2 * dnl_multi_rate,
                  "aydinlatmasiz karanlikta ciddi kazalarin cogu tek arac")
    assert_claims(strat.loc["Driver under 18", "share_single_vehicle"] < ubv.loc["1", "share_of_accidents"] / 2,
                  "18 alti kazalarin cogu cok aracli")
    assert_claims(ck.loc[U18, "acc_XT"] / ck.loc[U18, "acc_X"] < u18.confidence, "18 alti confidence kazada daha dusuk")
    lift_fail = ro[ro.acc_status == "lift"]
    assert_claims(bool(ro.acc_mask.map(lambda m: int(m) & (1 << 4)).astype(bool).all()), "satira ozgu 16 kuralin hepsi kazada BH'ye takiliyor")
    ar_i = AR.assign(rule_key=AR.antecedent.map(key_of)).set_index("rule_key")
    ar_i = ar_i.assign(strong=ar_i["productive"] & (ar_i["folds_found"] >= 4))
    r_i = R.set_index("rule_key")
    both_strong = [k for k in common if bool(r_i.loc[k, "strong"]) and bool(ar_i.loc[k, "strong"])]
    acc_dnl_nv1 = ar_i.loc[dnl_nv1.rule_key]
    assert_claims(sorted(both_strong) == sorted(key_of(x) for x in [NV1, f"Types_of_Junction=No junction AND {NV1}",
                                                                     f"Light_conditions=Darkness - lights lit AND {NV1}"]),
                  "iki sayimda da guclu 3 kural")
    assert_claims(acc_dnl_nv1.folds_found <= 2 and not bool(ar_i.loc[key_of(f"Age_band_of_driver=18-30 AND {NV1}"), "productive"]),
                  "dnl+NV1 kazada az tekrar, 18-30+NV1 kazada productive degil")
    lf_other = lift_fail.drop(index=key_of(U18))
    assert_claims(len(lift_fail) == 3 and key_of(U18) in lift_fail.index and
                  bool((abs(lf_other.confidence - lf_other.acc_XT / lf_other.acc_X) < 0.01).all()),
                  "lift'e takilan diger iki kuralda confidence ayni")
    u18c = ck.loc[key_of(U18)]
    u18_rpa_ser = u18c.count_XT / u18c.acc_XT
    u18_rpa_non = (u18c.count_X - u18c.count_XT) / (u18c.acc_X - u18c.acc_XT)
    assert_claims(u18.confidence / acc['facts']['meta'][SER]['p_target'] >= 1.2 and u18_rpa_ser > u18_rpa_non + 0.1,
                  "18 alti: sadece taban oran yetmez; ciddi kazalarda daha cok satir")
    assert_claims(abs(night.lift - kept.loc[NIGHT, "acc_lift"]) < 0.1, "gece lift'i kazada benzer")
    dnl_ro = ro[ro.index.str.contains(DARK_NL, regex=False)]
    assert_claims(bool((dnl_ro.acc_lift > 1.6).all()) and bool(dnl_ro.acc_status.isin(["sig", "imp"]).all()),
                  "aydinlatmasiz karanlik lift'i kazada da yuksek")
    assert_claims(((lift_fail.lift - lift_fail.acc_lift) > 0).all(), "lift'e takilanlarda kaza lift'i daha dusuk")

    fr = funnel[funnel.target == SER].set_index("step")
    ff = funnel[funnel.target == FAT].set_index("step")

    def funnel_html(fr, total):
        rows = [("Adaylar", total, False)] + [(nm, int(fr.loc[k, "remaining"]), k == "sig") for k, nm, _ in FILTERS]
        out = []
        for lab, v, k in rows:
            w = 100 * np.sqrt(v / total) if v else 0
            out.append(f"<div class='fstep'><div>{'' if lab == 'Adaylar' else 'sonra: '}{esc(lab)}</div>"
                       f"<div class='fbar {'k' if k else ''}'><span style='width:{w:.1f}%'></span></div>"
                       f"<div class='n'>{n_(v)}</div></div>")
        return "<div class='funnel'>" + "".join(out) + "</div>"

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
        ex_rows.append([f"<b>{esc(nm)}</b><br><span class='small'>{esc(why.replace('kazada', 'satırda'))}</span>",
                        rule_html(e.antecedent), n_(e.count_X), n_(e.count_XT), num(e.lift, 2),
                        {"sup": f"destek %{num(e.support * 100, 2)} &lt; eşik %{num(e.mis_threshold * 100, 2)}",
                         "nX": f"sadece {n_(e.count_X)} satır",
                         "lift": f"lift {num(e.lift, 4)} &lt; 1,2",
                         "imp": f"improvement {num(e.improvement, 3)} &lt; 0,02" + (" (kısa haliyle aynı satırlar)" if abs(e.improvement) < 5e-4 else ""),
                         "sig": f"BH p = {num(e.p_adj_BH, 3)}"}[k]])
    only_rows = [[esc(nm), n_(int(cs[f'fails_{k}'].sum())), n_(int((cs[f'fails_{k}'] & (cs.n_failed == 1)).sum())),
                  n_(int(cf[f'fails_{k}'].sum())), n_(int((cf[f'fails_{k}'] & (cf.n_failed == 1)).sum()))]
                 for k, nm, _ in FILTERS]
    n_nx_fail = int(cs.fails_nX.sum())

    def status(r):
        if r.strong:
            return "<span class='badge b-good'>güçlü</span>"
        if r.productive:
            return "<span class='badge b-warn'>tekrarı zayıf</span>"
        return "<span class='badge b-muted'>productive değil</span>"
    surv = []
    for i, r in R.sort_values("lift", ascending=False).reset_index(drop=True).iterrows():
        k = kept.loc[r.rule_key]
        surv.append([str(i + 1), rule_html(r.antecedent), n_(r.count_X), n_(k.acc_X), num(k.rows_per_accident, 2),
                     pct(r.confidence, 1), num(r.lift, 2), "evet" if r.productive else "hayır", f"{int(r.folds_found)}/5",
                     num(r.heldout_lift_median, 2) if pd.notna(r.heldout_lift_median) else "–", status(r),
                     acc_badge(k.acc_status, k.acc_mask)])

    # satir ve kaza karsilastirma tablolari
    ro_rows = [[rule_html(k), n_(r.count_X), n_(r.acc_X), num(r.rows_per_accident, 2), num(r.lift, 2),
                num(r.acc_lift, 2), f"{num(r.p_adj_BH, 4) if r.p_adj_BH >= 1e-4 else f'{r.p_adj_BH:.1e}'.replace('.', ',')}",
                num(r.acc_p_adj, 3), acc_badge(r.acc_status, r.acc_mask)]
               for k, r in ro.sort_values("rows_per_accident", ascending=False).iterrows()]
    arow = AR.assign(rule_key=AR.antecedent.map(key_of)).set_index("rule_key")
    ao_rows = []
    for k in ao.sort_values("rule_key").rule_key:
        a = arow.loc[k]
        if k in ck.index:
            c = ck.loc[k]
            ao_rows.append([rule_html(a.antecedent), n_(a.count_X), n_(c.count_X), n_(c.count_XT), num(c.lift, 2),
                            f"%{num(c.support * 100, 2)} &lt; %{num(c.mis_threshold * 100, 2)}", fail_badges(c)])
        else:
            ao_rows.append([rule_html(a.antecedent), n_(a.count_X), n_(a.rows_X), n_(a.rows_XT), num(a.row_lift, 2),
                            f"{n_(a.rows_XT)} ciddi satır &lt; {meta_s['min_count']}", "<span class='fb nc'>aday değil</span>"])
    ubv_rows = [[esc(v if v != "all" else "hepsi"), n_(r.accidents), n_(r.rows), num(r.rows_per_accident, 2),
                 pct(r.share_of_accidents, 1), pct(r.share_of_rows, 1), pct(r.serious_rate_accidents, 1),
                 pct(r.serious_rate_rows, 1)] for v, r in ubv.iterrows()]

    # elenen ama dikkat cekici
    near = cs[(cs.n_failed == 1) & (cs.count_X >= 30)].sort_values("lift", ascending=False)
    near_counts = near.first_failed.value_counts()
    near_u18 = int(near.head(12).rule_key.map(lambda k: U18 in k.split(" AND ") and NV1 in k.split(" AND ")).sum())
    near_rows = [[rule_html(r.antecedent), n_(r.count_X), n_(r.acc_X), n_(r.count_XT), num(r.lift, 2), fail_badges(r),
                  acc_badge(r.acc_status, r.acc_mask)] for _, r in near.head(12).iterrows()]
    prot = cs[(cs.count_X >= 200)].sort_values("lift").head(10)
    n_multi = int(prot.antecedent.str.contains("Number_of_vehicles_involved=2|Number_of_vehicles_involved=3").sum())
    n_cross = int(prot.antecedent.str.contains("Types_of_Junction=Crossing", regex=False).sum())
    n_either = int(prot.antecedent.str.contains("Number_of_vehicles_involved=2|Number_of_vehicles_involved=3|Types_of_Junction=Crossing").sum())
    assert_claims(n_either >= len(prot) - 2, "koruyucularin cogu cok aracli ya da kavsak")
    prot_rows = [[rule_html(r.antecedent), n_(r.count_X), n_(r.acc_X), pct(r.confidence, 1), num(r.lift, 2)]
                 for _, r in prot.iterrows()]
    wet_rows = [[esc(f"{'Islak/nemli' if r.surface == 'Wet or damp' else 'Kuru'} zemin + {'normal hava' if r.weather == 'Normal' else 'yağmur'}"),
                 n_(r.rows), pct(r.rate_rows, 1), n_(r.accidents), pct(r.rate_accidents, 1)] for _, r in wet.iterrows()]

    h = []
    toc = [("ozet", "Kısa özet"), ("kavram", "Satır sayımı ne demek? Ölçüler"), ("aday", "Adaylar nereden geliyor?"),
           ("eleme", "Eleme: hangi filtre kaç adayı eledi?"), ("kalan", "Kalan 21 + 1 kural"),
           ("fark", "Satır ve kaza sayımı neden farklı kurallar seçiyor?"), ("ilginc", "Satır kurallarında öne çıkanlar"),
           ("yakin", "Elenen ama dikkat çekenler"), ("hangisi", "Hangi sonuçlara güvenmeli?"),
           ("tablo", "Bütün adaylar (aranabilir tablo)"), ("sinir", "Sınırlamalar"), ("dosya", "Dosyalar")]
    h.append(f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Association kuralları: bütün adaylar, eleme ve öne çıkanlar (satır düzeyi)</title>
<style>{CSS}{EXTRA_CSS}{ROW_CSS}</style></head><body><main>
<header class="hero"><p class="eyebrow">DS518 · Hüseyin · association rules · satır düzeyi (split v2)</p>
<h1>Satır sayınca hangi kurallar çıkıyor, kaza sayınca ne değişiyor?</h1>
<p class="lead">Aynı split v2 ve aynı ayarlar; tek fark her <b>satırın</b> (araç/sürücü) ayrı sayılması. Bütün aday kurallar,
hangisinin neden elendiği, kalanlar ve kaza sayımıyla farkları. Development: {n_(N)} satır ({n_(n_acc)} kaza). Holdout kullanılmadı.</p></header>
<nav class="toc"><b>İçindekiler</b><ol>{''.join(f"<li><a href='#{a}'>{t}</a></li>" for a, t in toc)}</ol></nav>""")

    # --- ozet ------------------------------------------------------------------
    h.append(f"""<h2 id="ozet">1. Kısa özet</h2>
<div class="stats">
<div class="stat"><div class="v">{n_(len(cs))}</div><div class="l">Serious için aday kural (kaza sayımında {n_(acc['facts']['candidates'][SER])})</div></div>
<div class="stat"><div class="v">{len(R)}</div><div class="l">bütün filtrelerden geçen Serious kuralı (kazada {len(AR)})</div></div>
<div class="stat"><div class="v">{int(R.strong.sum())}</div><div class="l">güçlü kural (productive + 5 tekrarın en az 4'ünde bulundu)</div></div>
<div class="stat"><div class="v">{len(common)}</div><div class="l">kural iki sayımda da ortak; hepsi "tek araç" içeriyor</div></div></div>
<div class="callout good"><ul>
<li><b>Satır kuralları kaza kurallarından farklı bir resim çiziyor.</b> Kaza sayımında 22 kuralın {n_nv1_acc}'i "tek araç" içeriyordu;
satır sayımında 21 kuralın {n_nv1_rules}'i. Satırda öne çıkanlar <b>aydınlatmasız karanlık</b> ({n_dnl_rules} kural), <b>gece</b>,
<b>genç sürücüler</b> (18 yaş altı, 18–30) ve hava/zemin koşulları.</li>
<li><b>Ortak 5 kuraldan {len(both_strong)}'ü iki sayımda da güçlü</b> (productive, en az 4/5): tek araç; tek araç + kavşak yok; tek araç + lambalı
karanlık. Tek araç + aydınlatmasız karanlık küçük bir gruba dayanıyor ({n_(kept.loc[dnl_nv1.rule_key, 'acc_X'])} kaza; kaza sayımında
{int(acc_dnl_nv1.folds_found)}/5 tekrar); tek araç + 18–30 yaş kaza sayımında productive değil.</li>
<li><b>Satıra özgü 16 kuralın {ro_acc_level} tanesi kazanın tamamını anlatan bir koşul içeriyor</b> (gece, ışık, hava, zemin, gün). Böyle bir koşul
2 araçlı bir kazada 2 kez sayılıyor (kaza başına ortalama {num(ubv.loc['all', 'rows_per_accident'], 2)} satır): örneklem büyük görünüyor, p-değerleri
olduğundan küçük çıkıyor. Kaza sayılınca bu 16 kuralın <b>hepsi</b> anlamlılık (BH) testine takılıyor; bir kısmı ayrıca improvement ya da
lift eşiğine.</li>
<li><b>Görülmemiş kazalarda:</b> 5 denemede satır sayarak seçilen kuralların {pct(ucm.loc[('row', 'accidents'), 'share_lift_gt1'], 0)} kadarı görülmemiş
kazalarda lift &gt; 1 veriyor; kaza sayarak seçilenlerde {pct(ucm.loc[('accident', 'accidents'), 'share_lift_gt1'], 0)} (ikisi de görülmemiş kazalarda
kaza sayılarak ölçüldü; satır sayılarak ölçülünce {pct(ucm.loc[('row', 'rows'), 'share_lift_gt1'], 0)} ve {pct(ucm.loc[('accident', 'rows'), 'share_lift_gt1'], 0)}). Ana sonuçlar kaza sayımı; bu
sayfa karşılaştırma ve öğrenme için.</li>
<li><b>Fatal:</b> iki sayımda da aynı tek kural kalıyor (lambalı karanlık + tek araç). 5 denemede satır sayarak bulunan Fatal kurallarının ise sadece
{pct(ov_gf['share_val_lift_gt1'], 0)} kadarı görülmemiş kazalarda lift &gt; 1 veriyor (medyan lift {num(ov_gf['median_val_lift'], 2)}).</li></ul></div>""")

    # --- kavramlar --------------------------------------------------------------
    h.append(f"""<h2 id="kavram">2. Satır sayımı ne demek? Ölçüler</h2>
<p>Veride bir satır bir kaza değil, kazaya karışan <b>bir araç ve sürücüsü</b>. Satır sayımında her satır ayrı bir "sepet":
2 araçlı bir kaza 2 kez, 3 araçlı bir kaza 3 kez sayılıyor. Bir satır ciddi = o satırın şiddeti Serious ya da Fatal (aynı kazanın
satırlarında şiddet %99,6 aynı). Kural yine şöyle okunuyor: <b>"X koşulları varsa → ciddi."</b> X en fazla 3 koşul ve hepsi
<b>aynı satırda</b> olmalı.</p>
<div class="card ex"><b>Örnek kural: "Kavşak yok + tek araç → ciddi"</b>
<ul><li>Development'ta {n_(N)} satır var, {n_(nT)} tanesi ciddi. <b>Taban oran</b> = {n_(nT)} / {n_(N)} = {pct(base, 1)}
(kaza sayımında {pct(acc['facts']['meta'][SER]['p_target'], 1)}; fark bölüm 6'da).</li>
<li>Kavşak olmayan yerde tek araçlı satır: <b>n(X) = {n_(nojn.count_X)}</b> satır ({n_(kept.loc[nojn.rule_key, 'acc_X'])} farklı kaza). {n_(nojn.count_XT)} tanesi ciddi.</li>
<li><b>Support</b> = {n_(nojn.count_XT)} / {n_(N)} = {pct(nojn.support, 2)}. <b>Confidence</b> = {n_(nojn.count_XT)} / {n_(nojn.count_X)} = {pct(nojn.confidence, 1)}.</li>
<li><b>Lift</b> = {pct(nojn.confidence, 1)} / {pct(base, 1)} = <b>{num(nojn.lift, 2)}</b>: bu koşullarda bir satırın ciddi olma olasılığı
ortalamanın {num(nojn.lift, 2)} katı.</li>
<li><b>Improvement</b> = kuralın confidence'ı − kısa hallerinin en yükseği. "Tek araç" tek başına {pct(nv1.confidence, 1)}; kavşak yok
eklenince {pct(nojn.confidence, 1)}: improvement {num(nojn.improvement, 3)}.</li>
<li><b>p-değeri</b> (Fisher testi) satırları <b>bağımsız</b> sayıyor. Oysa aynı kazanın satırları bağımsız değil: bu, satır sayımının
en büyük zayıflığı (bölüm 6). Binlerce aday test edildiği için <b>BH düzeltmesi</b> uygulanıyor.</li>
<li><b>Productive</b>: kuralın her koşulu ayrı ayrı gerekli mi? <b>Tekrar</b>: development, kazaları bölmeden 5 parçaya ayrıldı; kurallar 4
parçada yeniden arandı, 5. parçada (hiç görülmemiş kazalarda) ölçüldü.</li>
<li><b>Satır / kaza</b>: X'i taşıyan satır sayısı / bu satırların geldiği farklı kaza sayısı. 1'e yakınsa her kaza bir kez sayılmış;
2'ye yakınsa kazaların çoğu 2 kez sayılmış.</li></ul></div>""")

    # --- adaylar ---------------------------------------------------------------
    h.append(f"""<h2 id="aday">3. Adaylar nereden geliyor?</h2>
<div class="steps">
<div class="step"><b>Koşul listesi (item'lar)</b>{len(M['feats'])} özelliğin değerleri: {len(M['names'])} koşul. Kaza sayımıyla aynı liste;
<code>Missing</code> ve <code>Rare</code> değerleri koşul olarak kullanılmıyor.</div>
<div class="step"><b>Bütün olası kombinasyonlar</b>Farklı özelliklerden en fazla 3 koşul: toplam <b>{n_(sum(possible.values()))}</b>
kombinasyon (1'li {n_(possible[1])}, 2'li {n_(possible[2])}, 3'lü {n_(possible[3])}).</div>
<div class="step"><b>Apriori: ciddi satırlarda yeterince görülenler</b>Sadece en az <b>{meta_s['min_count']} ciddi satırda</b>
(%{num(meta_s['LS'] * 100, 1)} × {n_(N)} satır) görülen kombinasyonlar aday oluyor. Kaza sayımında bu eşik
{int(acc['facts']['meta'][SER]['min_count'])} ciddi <b>kaza</b>ydı: oran aynı (%0,3), ama sayılan birim daha az. Sonuç: <b>{n_(len(cs))} Serious adayı</b>
(1'li {n_((cs.n_conditions == 1).sum())}, 2'li {n_((cs.n_conditions == 2).sum())}, 3'lü {n_((cs.n_conditions == 3).sum())}); kaza sayımında
{n_(acc['facts']['candidates'][SER])}.</div>
<div class="step"><b>Fatal için ayrı arama</b>{n_(meta_f['n_target'])} ölümlü satır ({pct(meta_f['p_target'], 1)}). En az {meta_f['min_count']} ölümlü
satır: <b>{n_(len(cf))} Fatal adayı</b>.</div></div>
<div class="callout info"><b>MMS (çoklu minimum destek) burada da aynı:</b> her koşulun eşiği = max(0,1 × o koşulun sıklığı, %0,3);
bir kuralın eşiği içindeki koşulların ve hedefin eşiklerinin en küçüğü. Ama "sıklık" artık <b>satır</b> payı. Bu, tek araçlı
kurallar için önemli: tek araçlı kazalar kazaların {pct(ubv.loc['1', 'share_of_accidents'], 0)} kadarı ama satırların sadece
{pct(ubv.loc['1', 'share_of_rows'], 0)} kadarı (bölüm 6).</div>""")

    # --- eleme -----------------------------------------------------------------
    h.append(f"""<h2 id="eleme">4. Eleme: hangi filtre kaç adayı eledi?</h2>
<p>Filtreler sırayla uygulandı; her satırda o filtreden sonra kalan aday sayısı (karekök ölçekli çubuklar).</p>
<h3>Serious</h3>{funnel_html(fr, len(cs))}
<h3>Fatal</h3>{funnel_html(ff, len(cf))}
<p>Beş filtreden geçen küme sıradan bağımsız. Aşağıda her filtrenin <b>tek başına</b> kaç adayı elediği ve kaç adayın <b>sadece o
filtreye</b> takıldığı var.</p>
{table(["Filtre", "Serious: eleyen", "Serious: sadece bu", "Fatal: eleyen", "Fatal: sadece bu"], only_rows, num_cols=(1, 2, 3, 4))}
<div class="callout warn"><ul>
<li><b>Sırayla</b> en çok adayı <b>destek</b> eliyor ({n_(len(cs) - int(fr.loc['sup', 'remaining']))}), sonra <b>lift</b>
({n_(int(fr.loc['nX', 'remaining']) - int(fr.loc['lift', 'remaining']))}). Adayların {pct((cs.lift < 1).mean(), 0)} kadarının lift'i 1'in altında.</li>
<li><b>n(X) ≥ 30</b> filtresi satır sayımında {'hiçbir adayı elemiyor' if n_nx_fail == 0 else f'{n_(n_nx_fail)} adayı eliyor'}: aday olmak için zaten en az
{meta_s['min_count']} ciddi satır gerekiyor, X de en az o kadar satırda var.</li>
<li><b>Tek tek</b> en çok adaya takılan filtreler improvement ({n_(int(cs.fails_imp.sum()))}) ve BH ({n_(int(cs.fails_sig.sum()))}).</li>
<li><b>Fatal</b>'da destek filtresi hiçbir adayı elemiyor (eşik aday olma eşiğiyle aynı); adayların neredeyse hepsi improvement'a takılıyor.</li></ul></div>
<h3>Her filtreden bir örnek</h3>
<p>Her filtrede ilk kez elenen adaylar arasında lift'i en yüksek olan (en az 30 satırlık):</p>
{table(["Filtre", "Elenen aday", "n(X) satır", "n(X, ciddi)", "Lift", "Neden"], ex_rows, num_cols=(2, 3, 4))}""")

    # --- kalanlar ---------------------------------------------------------------
    fat_k = C[FAT][C[FAT].kept].iloc[0]
    fat_row = [[rule_html(fat.antecedent), n_(fat.count_X), n_(fat_k.acc_X), n_(fat.count_XT), pct(fat.confidence, 1), num(fat.lift, 2),
                "evet" if fat.productive else "hayır", f"{int(fat.folds_found)}/5",
                num(fat.heldout_lift_median, 2) if pd.notna(fat.heldout_lift_median) else "–", acc_badge(fat_k.acc_status)]]
    h.append(f"""<h2 id="kalan">5. Kalan 21 + 1 kural</h2>
<p>Bütün filtrelerden geçen kurallar, lift'e göre. "Tekrar" ve "görülmemiş kazada lift" çapraz doğrulamadan (kazalar bölünmeden).
Son sütun: aynı kural kaza sayılınca ne oluyor? <span class="badge b-good">güçlü</span> = productive ve en az 4/5.</p>
<div class="tbl cmp">{table(["#", "Koşullar (X) → ciddi", "n(X) satır", "n(X) kaza", "Satır / kaza", "Confidence", "Lift", "Productive", "Tekrar", "Görülmemiş kazada lift", "Durum", "Kaza sayımında"], surv, num_cols=(0, 2, 3, 4, 5, 6, 8, 9))}</div>
<h3>Fatal (ölümlü) kuralı</h3>
{table(["Koşullar (X) → ölümlü", "n(X) satır", "n(X) kaza", "n(X, ölümlü)", "Confidence", "Lift", "Productive", "Tekrar", "Görülmemiş kazada lift", "Kaza sayımında"], fat_row, num_cols=(1, 2, 3, 4, 5, 7, 8))}
<div class="callout info"><b>Görülmemiş kazalarda ne oldu?</b>
<ul><li>Kazalar bölünmeden yapılan 5 denemede bulunan bütün Serious kuralların {pct(ov_g['share_val_lift_gt1'], 0)} kadarı görülmemiş kazalarda
da lift &gt; 1 verdi (satır sayılarak ölçüldü) (medyan lift {num(ov_g['median_disc_lift'], 2)} → {num(ov_g['median_val_lift'], 2)}).</li>
<li>Aynı deneme satırları rastgele bölerek yapılınca (aynı kazanın satırları iki tarafa düşüyor) oran {pct(ov_r['share_val_lift_gt1'], 0)}, medyan
lift {num(ov_r['median_val_lift'], 2)}. Bu fark <b>sızıntı</b>: test parçası, eğitimde görülen kazaların öbür satırlarını içeriyor.</li>
<li>Fatal'da fark daha büyük: satır bölünce medyan lift {num(ov_rf['median_val_lift'], 2)}, kaza bölünce {num(ov_gf['median_val_lift'], 2)}
(taban oranın altında).</li></ul></div>""")

    # --- fark ----------------------------------------------------------------------
    h.append(f"""<h2 id="fark">6. Satır ve kaza sayımı neden farklı kurallar seçiyor?</h2>
<p>İki sayımın kalan kuralları: <b>{len(common)} ortak</b>, <b>{len(row_only)} sadece satır</b>, <b>{len(acc_only)} sadece kaza</b>.
Farkın iki kaynağı var.</p>
<h3>6.1 Bir kaza kaç satır?</h3>
{table(["Araç sayısı", "Kaza", "Satır", "Kaza başına satır", "Kazaların payı", "Satırların payı", "Ciddi oranı (kaza)", "Ciddi oranı (satır)"], ubv_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
<ul><li>Çok araçlı kazalar çoğunlukla hafif ve <b>birden fazla satırla</b> geçiyor. Satır sayımında daha çok ağırlık alıyorlar: taban oran
{pct(ubv.loc['all', 'serious_rate_accidents'], 1)}'den {pct(ubv.loc['all', 'serious_rate_rows'], 1)}'e iniyor.</li>
<li>Tek araçlı kazalar neredeyse tek satır: kazaların {pct(ubv.loc['1', 'share_of_accidents'], 0)} kadarı ama satırların {pct(ubv.loc['1', 'share_of_rows'], 0)} kadarı.</li></ul>
<h3>6.2 Sadece satırda kalan {len(row_only)} kural: aynı kaza birden fazla sayılıyor</h3>
<p>Bu kuralların satır / kaza oranı medyan {num(ro_rpa.median(), 2)}; ortak 5 kuralda medyan {num(common_rpa.median(), 2)}.
{ro_acc_level} / {len(ro)} tanesi gece, ışık, hava, zemin ya da gün gibi <b>kazanın tamamını anlatan</b> bir koşul içeriyor: bu koşul
kazanın bütün satırlarında aynı, o yüzden 2 araçlı kaza 2 kez sayılıyor. Örneklem büyük görünüyor, Fisher testi satırları bağımsız
saydığı için p-değeri olduğundan küçük çıkıyor. Kaza sayılınca bu 16 kuralın <b>hepsi</b> BH anlamlılık testine takılıyor. Sırayla ilk takıldıkları filtre: {', '.join(f"{n_(v)} tanesi {ACC_STATUS_TR[k]}" for k, v in ro_status.items())}
(tablonun son sütununda takıldıkları bütün filtreler var). Çoğunda lift kazada da benzer; değişen p-değeri. Lift eşiğine takılan {len(lift_fail)} kuraldan
{len(lift_fail) - 1}'sinde fark sadece taban oran (satırda {pct(base, 1)}, kazada {pct(acc['facts']['meta'][SER]['p_target'], 1)}; confidence iki sayımda neredeyse aynı);
18 yaş altında confidence da düşüyor (bölüm 7.2).</p>
<div class="tbl cmp">{table(["Kural", "n(X) satır", "n(X) kaza", "Satır / kaza", "Lift (satır)", "Lift (kaza)", "BH p (satır)", "BH p (kaza)", "Kaza sayımında"], ro_rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}</div>
<div class="callout warn"><b>Örnek:</b> "Gece (00–06)" tek başına {n_(night.count_X)} satır ama sadece {n_(kept.loc[NIGHT, 'acc_X'])} kaza
(satır / kaza {num(kept.loc[NIGHT, 'rows_per_accident'], 2)}). Satır sayımında BH p = {num(night.p_adj_BH, 4)}; kaza sayımında
{num(kept.loc[NIGHT, 'acc_p_adj'], 3)}. Lift ise kazada da benzer ({num(night.lift, 2)}'ya karşı {num(kept.loc[NIGHT, 'acc_lift'], 2)}): tekrar sayım etkiyi
değil, <b>anlamlılığı</b> şişiriyor. Görülmemiş kazalarda medyan lift {num(night.heldout_lift_median, 2)}: etki yeni kazalarda tekrar etmiyor.</div>
<h3>6.3 Sadece kazada kalan {len(acc_only)} kural: tek araçlı kombinasyonlar satırda destek eşiğine takılıyor</h3>
<p>Kaza sayımının bu kurallarından {len(ao_sup)} tanesi satır sayımında da aday ve <b>hepsi destek eşiğine</b> takılıyor:
{ao_sup_only} tanesi sadece buna, {len(ao_also_imp)} tanesi ayrıca improvement'a (0,010–0,016: 0,02 eşiğinin biraz altında). Lift'leri
satırda da yüksek. Neden: tek araçlı satırlar satırların sadece {pct(ubv.loc['1', 'share_of_rows'], 0)} kadarı, bu yüzden "tek araç + bir koşul + ciddi"
satır payı, eşiği belirleyen koşulun ya da hedefin %10'unun altında kalıyor. Kalan {len(ao_nc)} kural (aydınlatmasız karanlık
+ 3. bir koşul) satırda aday bile değil: {meta_s['min_count']} ciddi satır gerekirken daha az var.</p>
<div class="tbl cmp">{table(["Kaza kuralı", "n(X) kaza", "n(X) satır", "n(X, ciddi) satır", "Lift (satır)", "Destek (satır) &lt; eşik", "Satır sayımında"], ao_rows, num_cols=(1, 2, 3, 4))}</div>
<h3>6.4 Hangi seçim görülmemiş kazalarda daha iyi tutuyor?</h3>
<p>Keşif analizinde (<code>unit_cross_measurement.csv</code>) her deneme için iki sayımla seçilen kurallar görülmemiş kazalarda ölçüldü:</p>
{table(["Kuralları seçen", "Kural–deneme çifti", "Farklı kural", "Tek araç içeren", "Görülmemiş kazada lift &gt; 1", "Medyan lift (keşif → görülmemiş)"],
       [[esc({'row': 'satır sayımı', 'accident': 'kaza sayımı'}[s]) + f" <span class='small'>(görülmemiş kazalarda {esc({'rows': 'satır', 'accidents': 'kaza'}[m])} sayılarak ölçüldü)</span>",
         n_(r.rule_fold_pairs), n_(r.distinct_rules), pct(r.share_with_single_vehicle, 0),
         pct(r.share_lift_gt1, 0), f"{num(r.median_disc_lift, 2)} → {num(r.median_held_out_lift, 2)}"]
        for (s, m), r in ucm.iterrows()], num_cols=(1, 2, 3, 4))}
<p>Kaza sayarak seçilen kurallar daha iyi tutuyor ve bu, görülmemiş kazalarda satır sayılarak da kaza sayılarak da ölçülünce aynı. Yani
kazanç <b>ölçme biriminden</b> değil, kuralları <b>kaza sayarak seçmekten</b> geliyor.</p>""")

    # --- ilginc -----------------------------------------------------------------
    wet_nr = wet_i.loc[("Wet or damp", "Normal")]
    wet_rn = wet_i.loc[("Wet or damp", "Raining")]
    h.append(f"""<h2 id="ilginc">7. Satır kurallarında öne çıkanlar</h2>
<div class="card rulecard"><h3>7.1 Aydınlatmasız karanlık: yüksek lift, küçük grup</h3>
<p>21 kuralın {n_dnl_rules}'i "aydınlatmasız karanlık" içeriyor. En yükseği "aydınlatmasız karanlık + tek araç": {n_(dnl_nv1.count_X)} satır,
lift {num(dnl_nv1.lift, 2)} (iki sayımda da kalıyor). Ama bu ailenin bütün kuralları en fazla {n_(int(dnl_R.accidents_X.max()))} kazaya dayanıyor ve
5 denemenin en fazla {int(dnl_R.folds_found.max())}'ünde bulundu. Tek başına "aydınlatmasız karanlık" {n_(dnl.count_X)} satır ama {n_(kept.loc[DARK_NL, 'acc_X'])}
kaza: satır / kaza {num(kept.loc[DARK_NL, 'rows_per_accident'], 2)}. Keşif analizine göre karanlık sadece tek araçlı kazalarda riski artırıyor: aydınlatmasız
karanlıktaki {dnl_ser_total} ciddi kazanın {dnl_ser_single}'i tek araçlı (tek araçlı olanlarda ciddi oranı {pct(dnl_single_rate, 0)}, çok araçlılarda
{pct(dnl_multi_rate, 0)}). "Aydınlatmasız karanlık + normal hava" gibi tek araç içermeyen kurallar büyük ölçüde bu tek araçlı kazalardan besleniyor.</p></div>
<div class="card rulecard"><h3>7.2 Genç sürücüler: satırda görünüyor, kazada gizleniyor</h3>
<p><b>18 yaş altı</b> sürücü satır sayımında tek başına bir kural: lift {num(u18.lift, 2)}, 5/5 tekrar, görülmemiş kazalarda lift
{num(u18.heldout_lift_median, 2)}. Kaza sayılınca lift {num(ck.loc[U18, 'acc_lift'], 2)} ve 1,2 eşiğinin altında kalıyor. Neden: 18 yaş altı
sürücülü kazaların sadece {pct(strat.loc['Driver under 18', 'share_single_vehicle'], 0)} kadarı tek araçlı (bütün kazalarda {pct(ubv.loc['1', 'share_of_accidents'], 0)}).
Kaza sayımında taban oran, tek araçlı (çok riskli) kazaların tam ağırlığıyla {pct(acc['facts']['meta'][SER]['p_target'], 1)}; satırda {pct(base, 1)}.
Çoğunlukla çok araçlı kazalarda görülen bir koşul, kaza sayımında daha yüksek bir ortalamayla karşılaştırılıyor. Ama bu tek başına
yetmiyor: sadece taban oran değişseydi lift {num(u18.confidence / acc['facts']['meta'][SER]['p_target'], 2)} olurdu. Confidence da düşüyor
({pct(u18.confidence, 1)} → {pct(ck.loc[U18, 'acc_XT'] / ck.loc[U18, 'acc_X'], 1)}): ciddi kazalarda kaza başına daha çok 18 yaş altı satırı var
({num(u18_rpa_ser, 2)}; hafif kazalarda {num(u18_rpa_non, 2)}), satır sayımı bu kazaları fazladan sayıyor. Kaza sayımında BH p da
{num(ck.loc[U18, 'acc_p_adj'], 2)}. Araç sayısı sabit tutulunca ise etki yine görünüyor: keşif analizinde araç sayısına göre düzeltilmiş odds oranı {num(strat.loc['Driver under 18', 'or_adjusted_for_vehicles'], 2)} ve 5 parçanın 5'inde 1'in üstünde:
etki gerçek görünüyor. <b>18–30 yaş + tek araç</b> iki sayımda da kural.</p>
<p>"18 yaş altı + tek araç": {n_(u18_nv1.count_X)} satır, lift {num(u18_nv1.lift, 2)}, sadece destek eşiğine takılıyor (kaza sayımında da aynı).</p></div>
<div class="card rulecard"><h3>7.3 Gece ve hava koşulları: satırda anlamlı, yeni kazalarda tekrar etmiyor</h3>
<ul><li><b>Gece (00–06)</b>: satırda kural, kazada anlamlı değil (bölüm 6.2). Görülmemiş kazalarda medyan lift {num(night.heldout_lift_median, 2)}.</li>
<li><b>Islak zemin + normal hava</b>: lift {num(wetn.lift, 2)}, {int(wetn.folds_found)}/5, görülmemiş kazalarda {num(wetn.heldout_lift_median, 2)}. Zayıf.
İlginç olan, ıslak zeminde <b>yağmur yağarken</b> ciddi oranının daha düşük olması:</li></ul>
{table(["Durum", "Satır", "Ciddi (satır)", "Kaza", "Ciddi (kaza)"], wet_rows, num_cols=(1, 2, 3, 4))}
<p class="small">Kaza düzeyinde fark {pct(wet_nr.rate_accidents, 1)} vs {pct(wet_rn.rate_accidents, 1)} (Fisher p = {num(wet_p, 3)}; çoklu test düzeltmesi yok,
<b>keşif</b>). Yağmur sürerken sürücüler yavaşlıyor olabilir; yağmur dinmiş ama yol hâlâ ıslakken bu dikkat azalıyor olabilir. Veride bunu
ayırt edecek bir değişken yok. "Kuru zemin + yağmur" sadece {n_(wet_i.loc[('Dry', 'Raining'), 'rows'])} satır: kayıt tutarsızlığı.</p></div>
<div class="card rulecard f"><h3>7.4 Ölümlü kaza: aynı tek kural</h3>
<p>"Lambalar yanarken karanlık + tek araç": {n_(fat.count_X)} satırın {n_(fat.count_XT)} tanesi ölümlü ({pct(fat.confidence, 1)}; tabanda
{pct(meta_f['p_target'], 1)}), {int(fat.folds_found)}/5 tekrar. Kaza sayımında da tek kalan Fatal kuralı bu. Aynı koşul Serious için de güçlü
(lift {num(lit.lift, 2)}, {int(lit.folds_found)}/5).</p></div>""")

    # --- yakin -----------------------------------------------------------------
    h.append(f"""<h2 id="yakin">8. Elenen ama dikkat çekenler</h2>
<h3>8.1 Sadece bir filtreye takılanlar</h3>
<p>Dört filtreyi geçip tek bir filtreye takılan ve en az 30 satırda görülen {n_(len(near))} aday var
({', '.join(f"{n_(v)} tanesi {dict((k, nm) for k, nm, _ in FILTERS)[k]}" for k, v in near_counts.items())}).
Lift'i en yüksek 12 tanesi ({near_u18} tanesi "18 yaş altı + tek araç" ailesinden):</p>
{table(["Aday", "n(X) satır", "n(X) kaza", "n(X, ciddi)", "Lift", "Takıldığı filtre", "Kaza sayımında"], near_rows, num_cols=(1, 2, 3, 4))}
<h3>8.2 Riski düşüren koşullar (lift &lt; 1)</h3>
<p>En az 200 satırda görülen ve lift'i en düşük 10 aday. {n_multi} / {len(prot)} tanesi çok araçlı (2 ya da 3 araç), {n_cross} tanesi
kavşakta (crossing) geçiyor: çok araçlı kavşak kazaları genelde hafif.</p>
{table(["Aday", "n(X) satır", "n(X) kaza", "Confidence", "Lift"], prot_rows, num_cols=(1, 2, 3, 4))}""")

    # --- hangisi ----------------------------------------------------------------
    h.append(f"""<h2 id="hangisi">9. Hangi sonuçlara güvenmeli?</h2>
<div class="steps">
<div class="step"><b>Ana sonuç: kaza sayımı</b>Bir kaza bir kez sayılıyor, p-değerleri bağımsız birimlerle hesaplanıyor, seçilen kurallar
görülmemiş kazalarda daha iyi tutuyor. Sunumda kurallar kaza sayımından verilmeli.</div>
<div class="step"><b>En sağlamlar: iki sayımda da güçlü {len(both_strong)} kural</b>Tek araç; tek araç + kavşak yok; tek araç + lambalı karanlık. İki sayımda da
kalıyorlar, productive'ler ve 5 denemenin en az 4'ünde bulunuyorlar. Diğer iki ortak kural (tek araç + aydınlatmasız karanlık, tek araç + 18–30) daha zayıf.</div>
<div class="step"><b>Sadece satırda çıkanlar: dikkatle</b>Gece, hava ve zemin kurallarının satırda anlamlı görünmesi aynı kazanın tekrar sayılmasından
geliyor; görülmemiş kazalarda lift 1'e yakın. Aydınlatmasız karanlık kurallarının lift'i kazada da yüksek, ama en fazla
{n_(int(dnl_R.accidents_X.max()))} kazaya dayanıyorlar ve kaza sayımında anlamlı değiller. 18 yaş altı: araç sayısına göre düzeltilince tutuyor; kural
olarak değil "takip edilecek bulgu" olarak anılabilir.</div>
<div class="step"><b>Satır sayımı neden hâlâ değerli?</b>Karar ağacı satır (araç) başına tahmin yapıyor. Ağaçla karşılaştırma ya da kuralları
ağaca özellik olarak eklemek (3. madde) için satır düzeyindeki ölçüler de gerekecek; ama doğrulama mutlaka kazalar bölünmeden yapılmalı.</div></div>""")

    # --- tablo -----------------------------------------------------------------
    h.append(f"""<h2 id="tablo">10. Bütün adaylar (aranabilir tablo)</h2>
<p>Serious için {n_(len(cs))}, Fatal için {n_(len(cf))} aday. Başlığa tıklayınca sıralanır. Arama Türkçe ve İngilizce değerlerde
(birden fazla kelime: hepsini içerenler). "Satır sayımında" sütununda adayın takıldığı <b>bütün</b> filtreler; "Kaza sayımında" sütununda
aynı kombinasyonun kaza sayılınca durumu (kaza sayımında ilk takıldığı değil, bütün filtreler; "aday değil" = kaza sayımında aday
olacak kadar ciddi kaza yok).</p>
<div class="ctrl">
<label>Hedef <select id="tg"><option value="{SER}">Serious (ciddi + ölümlü)</option><option value="{FAT}">Fatal (ölümlü)</option></select></label>
<label>Satır sayımında <select id="st"><option value="all">hepsi</option><option value="kept">kalanlar</option>
<option value="near">sadece bir filtreye takılanlar</option>
{''.join(f'<option value="f{i}">{esc(nm)} filtresine takılanlar</option>' for i, (_, nm, _) in enumerate(FILTERS))}
{''.join(f'<option value="o{i}">sadece {esc(nm)} filtresine takılanlar</option>' for i, (_, nm, _) in enumerate(FILTERS))}
</select></label>
<label>Kaza sayımında <select id="ac"><option value="all">hepsi</option><option value="kept">kalanlar</option>
<option value="lost">elenenler</option><option value="nc">aday olmayanlar</option></select></label>
<label>Koşul sayısı <select id="k"><option value="0">hepsi</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></label>
<label>En az n(X) satır <input id="mn" type="number" min="0" step="10" value="0" style="width:80px"></label>
<label>Ara <input id="q" type="text" placeholder="ör. Araç sayısı = 1 darkness"></label></div>
<div class="pager"><button id="prev">‹ önceki</button><button id="next">sonraki ›</button><span id="info" class="small"></span></div>
<div class="tbl"><table id="ctable"><thead><tr></tr></thead><tbody></tbody></table></div>
<p class="small">Destek = n(X ve hedef) / {n_(N)} satır. MMS eşiği = bu adayın geçmesi gereken destek. BH p = düzeltilmiş p-değeri (satırlar
bağımsız sayılarak). n(X) kaza = X'i taşıyan satırı olan kaza sayısı. Aynı tablo CSV olarak
<code>outputs/huseyin_association_v2_row_candidates/</code> klasöründe.</p>""")

    # --- sinir / dosya ----------------------------------------------------------
    h.append(f"""<h2 id="sinir">11. Sınırlamalar</h2>
<ul><li><b>Satırlar bağımsız değil.</b> Aynı kazanın satırları gece, ışık, hava gibi bilgileri ve şiddeti paylaşıyor. Satır sayımında sayımlar (etkin
örneklem) şişiyor, bu yüzden p-değerleri iyimser. Support bir oran olduğu için şişmiyor; tek araçlı kurallarda satır support'u kazadakinden
düşük bile (bölüm 6.3). Kaza sayımı ana sonuç.</li>
<li><b>Birliktelik, nedensellik değil.</b> Ayrıca veri kalitesi sorunları var (veri seti sayfası, bölüm 8): çarpışma türü araç sayısından
bağımsız girilmiş, ışık ile saat bazen çelişiyor.</li>
<li><b>Küçük gruplar.</b> Aydınlatmasız karanlık kuralları en fazla {n_(int(dnl_R.accidents_X.max()))} kazaya dayanıyor.</li>
<li><b>Kaza sayısı tanımı.</b> "n(X) kaza" ve bu sayfadaki kaza düzeyi ciddi sayıları kaza sayımıyla aynı tanımı kullanıyor (kazanın en az bir satırı
ciddi). Satır koşusunun CSV'sindeki <code>accidents_XT</code> ise "X'li satırın kendisi ciddi" diye sayıyor; {cmp['n_xt_diff']} kuralda 1–{cmp['max_xt_diff']} kaza fark ediyor.</li>
<li><b>Holdout açılmadı.</b> Bütün sayılar development'tan.</li></ul>
<h2 id="dosya">12. Dosyalar</h2>
<ul><li>Script: <code>experiments/huseyin_association_row_candidates_explainer.py</code> (satır sayımıyla kural madenciliğini koşuyla aynı ayarlarla
yeniden çalıştırır; kalan kuralların <code>outputs/huseyin_association_v2/</code> ile birebir aynı olduğunu kontrol eder)</li>
<li>Adaylar ve karşılaştırma: <code>outputs/huseyin_association_v2_row_candidates/</code> (<code>candidates_*.csv</code>, <code>funnel.csv</code>,
<code>unit_comparison.csv</code>)</li>
<li>Satır koşusu: <code>outputs/huseyin_association_v2/</code>; kaza koşusu: <code>outputs/huseyin_association_v2_accident/</code></li>
<li>Kaza sayımının aday sayfası: <code>experiments/results/huseyin_association_v2_candidates_explainer.html</code>; veri seti rehberi:
<code>experiments/results/huseyin_dataset_explainer.html</code></li></ul>
<footer>Rakamlar script çalışırken hesaplandı; metindeki iddialar assert ile kontrol ediliyor. Development: {n_(N)} satır, {n_(n_acc)} kaza.
Holdout kullanılmadı.</footer>
<script type="application/json" id="cdata">{build_js_data({SER: cs, FAT: cf}, M['names'])}</script>
<script>{JS}</script>
</main></body></html>""")
    return "\n".join(h)


def main() -> None:
    M = mine()
    row, acc, acc_cand, acc_facts, ins = load_runs()
    acc["facts"] = acc_facts
    now = json.loads(json.dumps(M["assoc"]))
    for run, cfg in ((ROW_RUN, row["CFG"]), (ACC_RUN, acc["CFG"])):
        if now != cfg["association_settings"]:
            raise ValueError(f"config.ASSOCIATION changed since {run}; rerun huseyin_association_rules.py first.")
        if cfg["split"]["split_sha256_lf"] != M["info"]["split_sha256_lf"]:
            raise ValueError(f"Different split file than {run}.")
    if acc_facts["split_sha256_lf"] != M["info"]["split_sha256_lf"]:
        raise ValueError("Accident candidate tables were built on a different split; rerun the accident candidates explainer.")
    C, funnel_rows, xt_diff = {}, [], []
    for t in (SER, FAT):
        mt = M["mined"][t]
        c = label_candidates(mt["candidates"], mt["rules"], M["assoc"], mt["min_improvement_used"])
        if set(c.loc[c.kept, "rule_key"]) != set(row[t]["antecedent"].map(key_of)):
            raise AssertionError(f"{t}: kept candidates differ from the row run's dev rules")
        c = add_accident_counts(c, M, t)
        c = attach_accident_status(c, acc_cand[t])
        # satir kosusunun accidents_X'i ile ayni olmali; accidents_XT tanimi farkli (X'li satirin kendisi hedef)
        rr = row[t].assign(rule_key=row[t]["antecedent"].map(key_of)).set_index("rule_key")
        kk = c[c.kept].set_index("rule_key")
        if not (kk["acc_X"] == rr.loc[kk.index, "accidents_X"]).all():
            raise AssertionError(f"{t}: accident counts differ from the row run")
        d = kk["acc_XT"] - rr.loc[kk.index, "accidents_XT"]
        if (d < 0).any():
            raise AssertionError(f"{t}: accident-level target count below the row-level one")
        xt_diff.extend(d.tolist())
        # kaza kosusunun kurallari = kaza aday tablosunun kalanlari
        akept = set(acc_cand[t].loc[acc_cand[t]["kept"], "antecedent"].map(key_of))
        if akept != set(acc[t]["antecedent"].map(key_of)):
            raise AssertionError(f"{t}: accident candidate table does not match the accident run")
        C[t] = c
        alive = pd.Series(True, index=c.index)
        for k, nm, _ in FILTERS:
            alive &= ~c[f"fails_{k}"]
            funnel_rows.append({"target": t, "step": k, "filter": nm, "remaining": int(alive.sum()),
                                "fails_alone": int(c[f"fails_{k}"].sum()),
                                "only_this_filter": int((c[f"fails_{k}"] & (c.n_failed == 1)).sum())})
    funnel = pd.DataFrame(funnel_rows)
    possible = possible_itemsets(M["names"], M["assoc"]["max_antecedent_len"])
    rk = set(C[SER].loc[C[SER].kept, "rule_key"])
    ak = set(acc[SER]["antecedent"].map(key_of))
    xt = np.asarray(xt_diff)
    cmp = {"common": rk & ak, "row_only": rk - ak, "acc_only": ak - rk,
           "n_xt_diff": int((xt > 0).sum()), "max_xt_diff": int(xt.max()) if len(xt) else 0}
    wet = wet_weather_table(M)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["antecedent", "n_conditions", "count_X", "count_XT", "acc_X", "acc_XT", "rows_per_accident", "support",
            "confidence", "lift", "coverage", "improvement", "mis_threshold", "p_value", "p_adj_BH"] + \
           [f"fails_{k}" for k, _, _ in FILTERS] + ["n_failed", "first_failed", "kept", "productive",
                                                    "acc_status", "acc_lift", "acc_p_adj"]
    for t, c in C.items():
        c.sort_values("lift", ascending=False)[cols].rename(columns={
            "count_X": "rows_X", "count_XT": "rows_XT", "acc_X": "accidents_X", "acc_XT": "accidents_XT",
            "acc_status": "accident_count_status", "acc_lift": "accident_count_lift", "acc_p_adj": "accident_count_p_adj_BH"}
        ).to_csv(OUT / f"candidates_{t.replace('=', '_').replace(' ', '_')}.csv", index=False, encoding="utf-8-sig",
                 float_format="%.6g")
    funnel.to_csv(OUT / "funnel.csv", index=False, encoding="utf-8-sig")
    ac_ser = acc_cand[SER].assign(rule_key=acc_cand[SER]["antecedent"].map(key_of)).set_index("rule_key")
    cs_i = C[SER].set_index("rule_key")
    comp = []
    for k in sorted(rk | ak):
        comp.append({"rule": k, "kept_in_rows": k in rk, "kept_in_accidents": k in ak,
                     "row_status": cs_i.loc[k, "first_failed"] if k in cs_i.index else "not_candidate",
                     "accident_status": ac_ser.loc[k, "first_failed"] if k in ac_ser.index else "not_candidate",
                     "rows_X": cs_i.loc[k, "count_X"] if k in cs_i.index else np.nan,
                     "accidents_X": ac_ser.loc[k, "count_X"] if k in ac_ser.index else np.nan,
                     "row_lift": cs_i.loc[k, "lift"] if k in cs_i.index else np.nan,
                     "accident_lift": ac_ser.loc[k, "lift"] if k in ac_ser.index else np.nan})
    pd.DataFrame(comp).to_csv(OUT / "unit_comparison.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    wet.to_csv(OUT / "wet_surface_by_weather.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    facts = {"unit": "row", "possible_itemsets": possible, "items": len(M["names"]), "features": len(M["feats"]),
             "candidates": {t: int(len(c)) for t, c in C.items()}, "kept": {t: int(c.kept.sum()) for t, c in C.items()},
             "kept_in_both_units_serious": len(cmp["common"]), "row_only_serious": len(cmp["row_only"]),
             "accident_only_serious": len(cmp["acc_only"]),
             "meta": {t: {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                          for k, v in M["mined"][t]["meta"].items()} for t in C},
             "split_sha256_lf": M["info"]["split_sha256_lf"], "holdout_used": False}
    (OUT / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    html_text = build_html(M, C, row, acc, ins, funnel, possible, cmp, wet)
    HTML_OUT.write_text(html_text, encoding="utf-8")
    print(f"HTML: {HTML_OUT.relative_to(ROOT)} ({len(html_text) / 1024:.0f} KB); tables: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
