"""huseyin_association_explainer.py - Association rules calismasi icin Turkce anlatim (HTML) + kisa ozet (MD)
==========================================================================================================
huseyin_association_rules.py'nin ciktilarini OKUR, hicbir analiz yapmaz. Tum rakamlar
outputs/<run-name>/ ve split klasorundeki CSV / JSON dosyalarindan gelir (elle rakam yazilmaz), grafikler
HTML'e gomulur; dosya tek basina her tarayicida acilir.

Bu surum kaza bazli split v2 (outputs/ece_shared_split_v2) ile yapilan kosu icindir. v1 sayfasi
(experiments/results/huseyin_association_v1_explainer.html) git gecmisinde duruyor; bu script onu yeniden
uretmez. Metindeki iddialar assert ile veriye karsi kontrol edilir: sonuclar degisirse script durur ve
metnin guncellenmesi gerektigini soyler.

Calistirma (proje klasorunden, once deney calismis olmali):
    python experiments/huseyin_association_explainer.py
    python experiments/huseyin_association_explainer.py --run-name huseyin_association_v2

Ciktilar:
    experiments/results/<run-name>_explainer.html   -> sunum icin detayli anlatim
    experiments/results/<run-name>_summary_tr.md    -> kisa Turkce ozet (rapor icin)
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
DEFAULT_RUN = "huseyin_association_v2"
V1_RUN = "huseyin_association_v1"   # sadece "onceki sunumdan farki" kutusu icin (varsa)
SER, FAT = "target=Serious", "severity_original=Fatal injury"
GROUPED, ROWLEVEL = "accident-grouped", "row-level"
DARK_NL, DARK_LIT = "Light_conditions=Darkness - no lighting", "Light_conditions=Darkness - lights lit"
ONE_VEH, NO_JUNC = "Number_of_vehicles_involved=1", "Types_of_Junction=No junction"
NIGHT, U18 = "Time_period=Night (00-06)", "Age_band_of_driver=Under 18"

# Sunum icin Turkce aciklamalar (veri degerleri Ingilizce kalir, altta kucuk yazilir)
GLOSS = {
    "Sex_of_driver=Male": "Sürücü erkek",
    "Light_conditions=Darkness - no lighting": "Karanlık, aydınlatma yok",
    "Light_conditions=Darkness - lights lit": "Karanlık, lambalar yanıyor",
    "Light_conditions=Darkness": "Karanlık (3 tür birleşik)",
    "Weather_conditions=Normal": "Hava normal",
    "Vehicle_movement=Going straight": "Araç düz gidiyor",
    "Types_of_Junction=No junction": "Kavşak yok",
    "Types_of_Junction=Other": "Kavşak tipi: diğer",
    "Types_of_Junction=Y Shape": "Y kavşak",
    "Number_of_vehicles_involved=1": "Tek araç",
    "Number_of_vehicles_involved=2": "İki araç",
    "Number_of_vehicles_involved=3": "Üç araç",
    "Educational_level=Junior high school": "Sürücü ortaokul mezunu",
    "Time_period=Night (00-06)": "Gece (00–06)",
    "Time_period=Afternoon (12-18)": "Öğleden sonra (12–18)",
    "Time_period=Evening (18-24)": "Akşam (18–24)",
    "Vehicle_driver_relation=Employee": "Sürücü çalışan (işveren aracı)",
    "Type_of_collision=Vehicle with vehicle collision": "Araç–araç çarpışması",
    "Cause_of_accident=Driving to the left": "Neden: sola sürme",
    "Cause_of_accident=Moving Backward": "Neden: geri manevra",
    "Defect_of_vehicle=No defect": "Araçta kusur yok",
    "Age_band_of_driver=Under 18": "Sürücü 18 yaş altı",
    "Age_band_of_driver=18-30": "Sürücü 18–30 yaş",
    "Day_of_week=Saturday": "Cumartesi",
    "Day_of_week=Sunday": "Pazar",
    "Day_of_week=Monday": "Pazartesi",
    "Road_surface_conditions=Wet or damp": "Yol ıslak / nemli",
    "Road_surface_conditions=Dry": "Yol kuru",
}

CSS = """
:root{--bg:#f6f6f3;--surface:#ffffff;--text:#1c1c1a;--muted:#5d5f63;--border:#e2e2dd;--accent:#1d67c4;
--accent-soft:#e7effa;--warm:#b8501a;--warm-soft:#fbeee6;--good:#1d7444;--good-soft:#e5f3eb;--warn:#8a5d00;
--warn-soft:#fdf3dc;--code:#efefea;--shadow:0 1px 2px rgba(0,0,0,.05)}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#141414;--surface:#1d1d1c;--text:#ebebe8;
--muted:#a4a4a0;--border:#33332f;--accent:#72a9f0;--accent-soft:#1b2838;--warm:#f09a62;--warm-soft:#38241a;
--good:#62c58f;--good-soft:#15301f;--warn:#e2bb52;--warn-soft:#342a12;--code:#2a2a27;--shadow:none}}
:root[data-theme="dark"]{--bg:#141414;--surface:#1d1d1c;--text:#ebebe8;--muted:#a4a4a0;--border:#33332f;
--accent:#72a9f0;--accent-soft:#1b2838;--warm:#f09a62;--warm-soft:#38241a;--good:#62c58f;--good-soft:#15301f;
--warn:#e2bb52;--warn-soft:#342a12;--code:#2a2a27;--shadow:none}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,
"Helvetica Neue",Arial,sans-serif;-webkit-text-size-adjust:100%}
main{max-width:940px;margin:0 auto;padding:28px 16px 80px}
header.hero{padding:8px 0 18px;border-bottom:1px solid var(--border);margin-bottom:22px}
.eyebrow{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);margin:0 0 6px}
h1{font-size:clamp(26px,4.4vw,36px);line-height:1.2;margin:0 0 10px}
h2{font-size:clamp(21px,3vw,26px);line-height:1.3;margin:46px 0 12px;padding-top:6px}
h3{font-size:18px;margin:26px 0 8px}
p{margin:0 0 12px}
.lead{font-size:18px;color:var(--muted);margin:0}
a{color:var(--accent)}
code,.mono{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;font-size:.86em}
code{background:var(--code);padding:1px 5px;border-radius:4px}
nav.toc{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 18px;
margin:18px 0 8px;box-shadow:var(--shadow)}
nav.toc ol{margin:6px 0 0;padding-left:22px;columns:2;column-gap:28px}
nav.toc li{margin:2px 0;break-inside:avoid}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px 18px;
margin:14px 0;box-shadow:var(--shadow)}
.callout{border-radius:12px;padding:14px 18px;margin:14px 0;border:1px solid var(--border)}
.callout.info{background:var(--accent-soft);border-color:transparent}
.callout.warn{background:var(--warn-soft);border-color:transparent}
.callout.good{background:var(--good-soft);border-color:transparent}
.callout.warm{background:var(--warm-soft);border-color:transparent}
.callout h3{margin-top:0}
.callout ul,.card ul{margin:6px 0 0;padding-left:22px}
.callout li,.card li{margin:4px 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:16px 0}
.stat{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
.stat .v{font-size:30px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}
.stat .l{font-size:14px;color:var(--muted);margin-top:4px}
.steps{counter-reset:s;display:grid;gap:12px;margin:14px 0}
.step{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px 14px 56px;
position:relative;box-shadow:var(--shadow)}
.step::before{counter-increment:s;content:counter(s);position:absolute;left:16px;top:14px;width:26px;height:26px;
border-radius:50%;background:var(--accent);color:var(--surface);font-weight:700;font-size:14px;display:flex;
align-items:center;justify-content:center}
.step b{display:block;margin-bottom:2px}
.why{color:var(--muted);font-size:15px}
.tbl{overflow-x:auto;margin:12px 0;border:1px solid var(--border);border-radius:12px;background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;text-align:left;vertical-align:top;border-bottom:1px solid var(--border)}
th{font-size:13px;color:var(--muted);font-weight:600;background:var(--bg);position:sticky;top:0}
tr:last-child td{border-bottom:none}
td.n,th.n{text-align:right;white-space:nowrap}
.raw{display:block;color:var(--muted);font-size:12px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:999px;white-space:nowrap}
.b-good{background:var(--good-soft);color:var(--good)}
.b-warn{background:var(--warn-soft);color:var(--warn)}
.b-muted{background:var(--code);color:var(--muted)}
figure{margin:16px 0}
figure .frame{background:#ffffff;border:1px solid var(--border);border-radius:12px;padding:10px;overflow-x:auto}
figure img{display:block;max-width:100%;height:auto;margin:0 auto}
figcaption{font-size:14px;color:var(--muted);margin-top:8px}
.formula{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--code);border-radius:8px;
padding:10px 12px;margin:8px 0;overflow-x:auto;white-space:nowrap;font-size:14px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
details{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:10px 16px;margin:10px 0}
details summary{cursor:pointer;font-weight:600}
footer{margin-top:56px;padding-top:16px;border-top:1px solid var(--border);color:var(--muted);font-size:14px}
@media (max-width:640px){nav.toc ol{columns:1}.grid2{grid-template-columns:1fr}body{font-size:15.5px}
.stat .v{font-size:26px}}
"""


# -----------------------------------------------------------------------------
# Bicimlendirme (Turkce sayi yazimi)
# -----------------------------------------------------------------------------
def num(x, d=2) -> str:
    return f"{float(x):.{d}f}".replace(".", ",")


def pct(x, d=0) -> str:
    return "%" + f"{float(x) * 100:.{d}f}".replace(".", ",")


def n_(x) -> str:
    return f"{int(round(float(x))):,}".replace(",", ".")


def esc(s) -> str:
    return html.escape(str(s))


def items_of(antecedent: str) -> list[str]:
    return antecedent.split(" AND ")


def rule_tr(antecedent: str) -> str:
    """Kurali Turkce yaz (+ altta ham hali)."""
    parts = [GLOSS.get(it, it) for it in items_of(antecedent)]
    return f"{' + '.join(esc(p) for p in parts)}<span class='raw'>{esc(antecedent)}</span>"


def rule_tr_plain(antecedent: str) -> str:
    return " + ".join(GLOSS.get(it, it) for it in items_of(antecedent))


def find_rule(df: pd.DataFrame, *items: str) -> pd.Series:
    want = set(items)
    hit = df[df["antecedent"].map(lambda a: set(items_of(a)) == want)]
    if len(hit) != 1:
        raise KeyError(f"Rule not found exactly once: {items}")
    return hit.iloc[0]


def reason_tr(s: str) -> str:
    """tree_vs_association.csv'deki Ingilizce 'neden' metnini Turkceye cevirir (bilinmeyen kalip aynen kalir)."""
    out = []
    for part in str(s).split("; "):
        m = re.fullmatch(r"support ([\d.]+) < its MMS threshold ([\d.]+)", part)
        if m:
            out.append(f"destek {num(m.group(1), 4)} &lt; MMS eşiği {num(m.group(2), 4)}")
        elif part.startswith("the '=' part alone has lift < 1"):
            out.append("'=' kısmı tek başına lift &lt; 1; yaprağın riski != koşullarından geliyor")
        elif part.startswith("leaf is defined only by exclusions"):
            out.append("yaprak sadece != / not in koşullarından oluşuyor")
        else:
            out.append(html.escape(part))
    return "; ".join(out)


def img(path: Path, alt: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"<img src='data:image/png;base64,{data}' alt='{esc(alt)}' loading='lazy'>"


def table(headers, rows, num_cols=()) -> str:
    th = "".join(f"<th class='{'n' if i in num_cols else ''}'>{h}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td class='{'n' if i in num_cols else ''}'>{c}</td>" for i, c in enumerate(r))
                   + "</tr>" for r in rows)
    return f"<div class='tbl'><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


GLOSS.update({
    "Pedestrian_movement=Not a Pedestrian": "Yaya yok",
    "Driving_experience=5-10yr": "Sürücü deneyimi 5–10 yıl",
    "Type_of_vehicle=Lorry (11?40Q)": "Kamyon (11–40 q)",
})


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def load(run: str) -> dict:
    out = ROOT / "outputs" / run

    def csv(name, base=out):
        return pd.read_csv(base / f"{name}.csv", encoding="utf-8-sig")
    d = {"out": out, "run": run,
         "R": csv("dev_rules_target_Serious"), "F": csv("dev_rules_severity_original_Fatal_injury"),
         "OV": csv("crossfit_overall"), "S": csv("sensitivity_summary"), "P": csv("permutation_null"),
         "X": csv("extra_rule_pairs"), "SR": csv("sensitivity_rules"), "CR": csv("crossfit_rules"),
         "CFG": json.loads((out / "experiment_config.json").read_text(encoding="utf-8"))}
    split_file = ROOT / d["CFG"]["split"]["split_file"]
    split_dir = split_file.parent
    d["split_name"] = split_dir.name
    d["SPLIT_CHECKS"] = json.loads((split_dir / "split_checks.json").read_text(encoding="utf-8"))
    d["SPLIT_DIST"] = csv("split_distribution", split_dir)
    # Sadece development satirlari: Fatal / Serious kaza sayilari (holdout'un hedefine bakilmaz)
    sp = pd.read_csv(split_file, encoding="utf-8-sig", usecols=["accident_id", "severity", "partition"])
    dev = sp[sp["partition"] == "development"]
    d["fatal_acc"] = int(dev.loc[dev["severity"] == "Fatal injury", "accident_id"].nunique())
    d["serious_acc"] = int(dev.loc[dev["severity"] != "Slight Injury", "accident_id"].nunique())
    tc = d["CFG"]["tree_comparison"]
    d["T"] = csv("tree_vs_association") if tc["done"] else None
    v1 = ROOT / "outputs" / V1_RUN
    d["V1"] = None
    if run != V1_RUN and (v1 / "crossfit_overall.csv").exists():
        d["V1"] = {"R": csv("dev_rules_target_Serious", v1), "OV": csv("crossfit_overall", v1)}
    return d


def ov_row(OV: pd.DataFrame, setting: str, scheme: str, target: str) -> pd.Series:
    r = OV[(OV["setting"] == setting) & (OV["scheme"] == scheme) & (OV["target"] == target)]
    if len(r) != 1:
        raise KeyError((setting, scheme, target))
    return r.iloc[0]


def has(antecedent: str, item: str) -> bool:
    return item in items_of(antecedent)


def facts(d: dict) -> dict:
    """Metinde kullanilan tum rakamlar tek yerde (hepsi ciktilardan) + metnin iddialarinin kontrolu."""
    R, F, OV, S, P, X, CFG = (d[k] for k in ("R", "F", "OV", "S", "P", "X", "CFG"))
    a, sp = CFG["association_settings"], CFG["split"]
    f = {"N": sp["n_development"], "N_hold": sp["n_holdout_not_used"], "N_all": sp["n_rows_total"],
         "A": sp["n_accidents_development"], "A_hold": sp["n_accidents_holdout_not_used"],
         "acc": CFG["accidents"], "a": a, "n_items": CFG["n_items"], "n_feats": len(CFG["features_used"]),
         "tree": CFG["final_tree"], "tc": CFG["tree_comparison"], "fatal_acc": d["fatal_acc"],
         "serious_acc": d["serious_acc"]}
    f["pS"] = float(R["confidence"].iloc[0] / R["lift"].iloc[0])
    f["pF"] = float(F["confidence"].iloc[0] / F["lift"].iloc[0])
    f["nS"], f["nF"] = round(f["pS"] * f["N"]), round(f["pF"] * f["N"])
    f["n_rules"], f["n_prod"] = len(R), int(R["productive"].sum())
    f["strong"] = R[R["productive"] & (R["folds_found"] >= 4)]
    f["top"] = R.iloc[0]
    f["nonprod"] = R[~R["productive"]]
    f["cf_g"], f["cf_r"] = ov_row(OV, "baseline", GROUPED, SER), ov_row(OV, "baseline", ROWLEVEL, SER)
    f["cf_fat_g"], f["cf_fat_r"] = ov_row(OV, "baseline", GROUPED, FAT), ov_row(OV, "baseline", ROWLEVEL, FAT)
    # Fatal cross-fit (baseline, kaza bazli): ana kural ile fold'larda cikan diger kurallar ayri
    CR = d["CR"]
    cr = CR[(CR["scheme"] == GROUPED) & (CR["target"] == FAT)]
    main_key = set(items_of(F.iloc[0]["antecedent"]))
    is_main = cr["antecedent"].map(lambda an: set(items_of(an)) == main_key)
    oth = cr[~is_main]
    f["fat_main_pairs"], f["fat_oth_pairs"] = int(is_main.sum()), len(oth)
    f["fat_oth_gt1"] = int((oth["val_lift"] > 1).sum())
    f["fat_oth_zero"] = int((oth["val_count_XT"] == 0).sum())
    f["fat_oth_folds"] = int(oth["fold"].nunique())
    f["cf_fat_scaled_g"] = ov_row(OV, "improvement_scaled", GROUPED, FAT)
    f["cf_fat_scaled_r"] = ov_row(OV, "improvement_scaled", ROWLEVEL, FAT)
    f["SS"] = S[S["target"] == SER].set_index("variant")
    f["SF"] = S[S["target"] == FAT].set_index("variant")
    g = P.groupby("setting", sort=False)["n_rules"]
    f["perm"] = pd.DataFrame({"mean": g.mean(), "max": g.max(), "any": g.apply(lambda v: int((v > 0).sum())),
                              "n": g.size()})
    f["X"] = X.set_index("setting")
    f["imp_lift_S"], f["imp_lift_F"] = a["min_improvement"] / f["pS"], a["min_improvement"] / f["pF"]
    # Temalar kac ayarda var? (sensitivity_rules.csv, Serious)
    SR = d["SR"][d["SR"]["target"] == SER]
    variants = list(f["SS"].index)
    f["theme_counts"] = {k: int(sum(SR[SR["variant"] == v]["antecedent"].map(lambda an: has(an, k)).any()
                                    for v in variants))
                         for k in [ONE_VEH, NIGHT, U18, NO_JUNC, DARK_LIT, DARK_NL]}
    f["n_variants"] = len(variants)
    # Split v2 bilgileri
    dist = d["SPLIT_DIST"].set_index(["split", "part"])
    f["dist_dev"], f["dist_hold"] = dist.loc[("partition", "development")], dist.loc[("partition", "holdout")]
    f["sc"] = d["SPLIT_CHECKS"]
    f["v1cmp"] = f["sc"]["v1_comparison"]
    f["hold_from_v1_dev"] = f["v1cmp"]["v2_holdout_rows"] - f["v1cmp"]["v2_holdout_rows_that_were_v1_holdout"]
    # v1 karsilastirmasi (varsa)
    if d["V1"] is not None:
        R1, OV1 = d["V1"]["R"], d["V1"]["OV"]
        f["v1"] = {"n_rules": len(R1), "strong": int((R1["productive"] & (R1["folds_found"] >= 4)).sum()),
                   "cf_g": ov_row(OV1, "baseline", GROUPED, SER)}

    # --- Metindeki iddialarin veriyle tutarliligi (yanlis bir cumle uretilmesin) ---
    assert f["N"] == round(float((R["count_XT"] / R["support"]).iloc[0])), "N mismatch"
    assert f["nS"] > 0 and f["nF"] > 0 and len(F) == 1, "Fatal text assumes exactly one rule"
    top = f["top"]
    assert set(items_of(top["antecedent"])) == {DARK_NL, ONE_VEH} and top["productive"] and top["folds_found"] < 4, \
        "top rule text ('karanlik-aydinlatma yok + tek arac', productive, az tekrar) outdated"
    assert set(items_of(F.iloc[0]["antecedent"])) == {DARK_LIT, ONE_VEH}, "Fatal rule text outdated"
    for items in [(ONE_VEH,), (NO_JUNC, ONE_VEH)]:
        assert find_rule(R, *items)["folds_found"] == 5, f"'5/5 tekrar' claim outdated for {items}"
    assert f["theme_counts"][ONE_VEH] == f["n_variants"], "'tek arac her ayarda' claim outdated"
    assert f["cf_r"]["share_val_lift_gt1"] > f["cf_g"]["share_val_lift_gt1"], "row-level optimism claim outdated"
    assert f["cf_fat_r"]["median_val_lift"] > 1 > f["cf_fat_g"]["median_val_lift"], "Fatal leakage text outdated"
    assert f["fat_main_pairs"] == F.iloc[0]["folds_found"] and len(cr) == f["cf_fat_g"]["rule_fold_pairs"]
    assert f["fat_oth_pairs"] > 0 and f["fat_oth_gt1"] <= f["fat_oth_pairs"] / 2, "'diger Fatal kurallar tutmuyor' outdated"
    assert f["perm"].loc["baseline", "any"] == 0, "'filtreli ayar hic sahte kural bulmuyor' claim outdated"
    assert not f["nonprod"].empty
    assert all(f["sc"]["accidents_spanning"][k] == 0 for k in ("partition", "inner_fold", "outer_fold"))
    assert f["acc"]["accidents_spanning_grouped_folds"] == 0
    return f


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------
def tree_section(d: dict, f: dict) -> str:
    tc = f["tc"]
    if not tc["done"]:
        m = re.match(r"(\d+) of (\d+) leaves", tc["skip_reason"])
        why = (f"Ağacın {m.group(2)} yaprağının {m.group(1)} tanesi" if m else "Ağacın yaprakları")
        return f"""
<h2 id="agac">10. Karar ağacı ile karşılaştırma</h2>
<div class="callout warn"><b>Bu sürümde yapılmadı.</b> Azra'nın final ağacı (<code>{esc(f['tree'])}</code>) eski split'in (v1)
development setinde eğitildi. {why} v2 development satırlarıyla uyuşmuyor (yaprak satır sayısı / ciddi oranı tutmuyor).
Eski ağacı yeni satırlarla karşılaştırmak yanlış sonuç verirdi, bu yüzden karşılaştırma bilerek atlandı.
<ul>
  <li>Ağaç v2 development setinde yeniden seçilip eğitildiğinde karşılaştırma <b>kendiliğinden</b> yapılır
    (script yaprakların bu satırlara uyduğunu kontrol ediyor).</li>
  <li>v1 sayfasındaki ağaç karşılaştırması eski veriye ait; sunumda v2 sonuçlarıyla birlikte kullanılmamalı.</li>
</ul></div>
"""
    T = d["T"]
    trows = []
    match_tr = {"exact": "birebir", "'=' part only": "sadece '=' kısmı", "not comparable": "karşılaştırılamaz"}
    for r in T.itertuples(index=False):
        status = ("<span class='badge b-good'>kural olarak var</span>" if r.in_association_rules
                  else "<span class='badge b-muted'>yok</span>")
        why = "" if r.in_association_rules else reason_tr(r.reason_if_not)
        trows.append([f"<span class='mono'>{esc(r.leaf_rule)}</span>", n_(r.leaf_n), pct(r.leaf_serious_rate),
                      esc(match_tr.get(r.match_type, r.match_type)), status, why])
    tf = ", ".join(tc.get("tree_features", [])) if isinstance(tc.get("tree_features"), list) else ""
    return f"""
<h2 id="agac">10. Karar ağacı ile karşılaştırma</h2>
<p>Final ağacın ({esc(f['tree'])}) "ciddi" tahmin eden yaprakları aynı development satırlarında association kuralı
olarak arandı. {f"Ağaç özellikleri: {esc(tf)}." if tf else ""}</p>
{table(["Ağaç yaprağı", "Satır", "Ciddi oranı", "Eşleşme", "Kurallarda", "Neden yok"], trows, num_cols=(1, 2))}
<p class="why">Ağaç tüm veriyi en iyi bölen soruları seçer; association rules küçük ama riskli alt grupları tek tek
arar. Yorum için tabloya bakın.</p>
"""


def build_html(d: dict, f: dict) -> str:
    R, F, out = d["R"], d["F"], d["out"]
    a, acc, SS, SF, X, perm = f["a"], f["acc"], f["SS"], f["SF"], f["X"], f["perm"]
    top, g, w = f["top"], f["cf_g"], f["cf_r"]
    one = find_rule(R, ONE_VEH)
    one_nj = find_rule(R, NO_JUNC, ONE_VEH)
    lit_one = find_rule(R, DARK_LIT, ONE_VEH)
    dark = find_rule(R, DARK_NL)
    night = find_rule(R, NIGHT)
    night_nj = find_rule(R, NO_JUNC, NIGHT)
    u18 = find_rule(R, U18)
    wet = find_rule(R, "Road_surface_conditions=Wet or damp", "Weather_conditions=Normal")
    np1 = f["nonprod"].iloc[0]
    fr = F.iloc[0]
    fg, fw = f["cf_fat_g"], f["cf_fat_r"]
    fs, frs_g, frs_r = SF.loc["improvement_scaled"], f["cf_fat_scaled_g"], f["cf_fat_scaled_r"]
    pb, pr, pn = perm.loc["baseline"], perm.loc["raw_p_no_bh"], perm.loc["no_significance_filter"]
    xb, xr, xn = X.loc["baseline rules"], X.loc["raw_p_no_bh"], X.loc["no_significance_filter"]
    shares = SS["cf_share_val_lift_gt1"].dropna()
    dd, dh, sc, v1c = f["dist_dev"], f["dist_hold"], f["sc"], f["v1cmp"]
    tc = f["theme_counts"]
    figs = out / "figures"
    H = []

    # --- Hero + ozet ---
    H.append(f"""
<header class="hero">
  <p class="eyebrow">DS 581 · Road Traffic Accident Severity · Birliktelik kuralları · kaza bazlı split (v2)</p>
  <h1>Hangi koşullar ciddi kaza riskini artırıyor?</h1>
  <p class="lead">Association rules bölümünde ne yaptık, neden yaptık ve ne bulduk: sunum için adım adım anlatım.
  Bu sürüm veri sızıntısını gideren <b>kaza bazlı yeni split</b> ile yapıldı. Tüm rakamlar
  <code>{esc(d['run'])}</code> çıktılarından otomatik alındı.</p>
</header>

<div class="stats">
  <div class="stat"><div class="v">{f['n_rules']}</div><div class="l">Serious kuralı (development seti)</div></div>
  <div class="stat"><div class="v">{len(f['strong'])}</div><div class="l">güçlü kanıtlı kural (her koşulu katkılı + 5 tekrarın ≥4'ünde yeniden bulundu)</div></div>
  <div class="stat"><div class="v">{pct(g['share_val_lift_gt1'])}</div><div class="l">kuralların görülmemiş kazalarda da riski artırma oranı</div></div>
  <div class="stat"><div class="v">{num(pb['mean'], 0)} / {num(pn['mean'], 1)}</div><div class="l">rastgele hedefte sahte kural: filtreli / filtresiz</div></div>
</div>

<div class="callout info">
  <h3>30 saniyelik özet</h3>
  <ul>
    <li>Ciddi kaza riskini tutarlı artıran koşullar: <b>tek araçlı kaza</b>, <b>karanlık</b> (aydınlatmasız ve
      lambalı), <b>kavşak olmayan yer</b>, <b>gece 00–06</b> ve <b>18 yaş altı sürücü</b>.</li>
    <li>En yüksek lift: <b>{esc(rule_tr_plain(top['antecedent']))}</b> → ciddi kaza oranı {pct(top['confidence'], 1)}
      (genel {pct(f['pS'], 1)}), <b>{num(top['lift'])} kat</b>. Ama sadece {n_(top['count_X'])} satır
      (≈{n_(top['accidents_X'])} kaza) ve 5 tekrarın {int(top['folds_found'])}'ünde bulundu.</li>
    <li>En sağlam kurallar: <b>tek araç</b> (lift {num(one['lift'])}, {n_(one['count_X'])} satır) ve
      <b>tek araç + kavşak yok</b> (lift {num(one_nj['lift'])}); ikisi de 5 tekrarın 5'inde yeniden bulundu.</li>
    <li>Kurallar görülmemiş kazalarda zayıflıyor (medyan lift {num(g['median_disc_lift'])} → {num(g['median_val_lift'])});
      yönünü koruyan kural oranı {pct(g['share_val_lift_gt1'])}. Kazaları bölen satır bazlı fold'lar aynı oranı
      {pct(w['share_val_lift_gt1'])} gösteriyor: sızıntının yarattığı iyimserlik.</li>
    <li>İstatistiksel filtre (Fisher + BH) şart: hedef rastgele karıştırılınca filtresiz yöntem ortalama
      {num(pn['mean'], 1)} sahte kural buluyor, bizim ayarımız {num(pb['mean'], 0)}.</li>
    <li>Ölümlü kazalar: {f['nF']} satır ≈ {f['fatal_acc']} kaza. Tek kural (<b>{esc(rule_tr_plain(fr['antecedent']))}</b>,
      lift {num(fr['lift'])}) tekrarlarda tutuyor; ama fold'larda çıkan diğer Fatal kurallar tutmuyor.</li>
  </ul>
</div>

<nav class="toc"><b>İçindekiler</b><ol>
  <li><a href="#soru">Soru ve veri</a></li><li><a href="#olculer">Ölçüler: support, confidence, lift</a></li>
  <li><a href="#yontem">Yöntem adım adım</a></li><li><a href="#ekledik">Bu çalışmada eklediklerimiz</a></li>
  <li><a href="#serious">Sonuç: ciddi kaza kuralları</a></li><li><a href="#tekrar">Kurallar tekrar ediyor mu?</a></li>
  <li><a href="#coklu">Çoklu test: sahte kural deneyi</a></li><li><a href="#fatal">Ölümlü kazalar</a></li>
  <li><a href="#duyarlilik">Parametre duyarlılığı</a></li><li><a href="#agac">Karar ağacı ile karşılaştırma</a></li>
  <li><a href="#split">Kaza bazlı split (v2)</a></li><li><a href="#sinir">Sınırlamalar ve sıradaki adım</a></li>
  <li><a href="#sunum">Sunum akışı ve olası sorular</a></li><li><a href="#dosyalar">Dosyalar ve çalıştırma</a></li>
</ol></nav>
""")

    # --- 1. Soru ve veri ---
    H.append(f"""
<h2 id="soru">1. Soru ve veri</h2>
<p><b>Soru:</b> Hangi koşul <i>kombinasyonları</i> bir kazanın ciddi (ciddi yaralanma veya ölüm) olma olasılığını
artırıyor? Aynı soruyu sadece ölümlü kazalar için de soruyoruz.</p>
<p><b>Sepet benzetmesi:</b> Market analizindeki gibi her kaza satırı bir "sepet", her <code>Özellik=Değer</code>
çifti bir "ürün" (<i>item</i>). Örneğin bir sepet: {{Karanlık–aydınlatma yok, Tek araç, Gece, …}}.
Aradığımız kurallar <code>X → Serious</code> biçiminde: "X koşulları birlikte görüldüğünde ciddi kaza ne kadar sık?"</p>
<div class="grid2">
  <div class="card"><b>Veri (split v2, kaza bazlı)</b><ul>
    <li>Addis Ababa trafik kazaları, {n_(f['N_all'])} satır</li>
    <li><b>Development {n_(f['N'])} satır ≈ {n_(f['A'])} kaza</b>; holdout {n_(f['N_hold'])} satır ≈ {n_(f['A_hold'])} kaza</li>
    <li>Bir kazanın tüm satırları aynı tarafta (bölüm 11)</li>
    <li>{f['n_feats']} özellik → {f['n_items']} item (Missing / Rare değerler kurala girmez)</li></ul></div>
  <div class="card"><b>Hedefler (development)</b><ul>
    <li>Serious (ciddi + ölümlü): {n_(f['nS'])} satır ({pct(f['pS'], 1)}) ≈ {n_(f['serious_acc'])} kaza</li>
    <li>Fatal (sadece ölümlü): {n_(f['nF'])} satır ({pct(f['pF'], 1)}) ≈ {f['fatal_acc']} kaza</li>
    <li>İkisi de nadir; bu yüzden özel eşik (MMS) gerekiyor</li></ul></div>
</div>
<div class="callout warn"><b>Neden sadece development seti?</b> Holdout, ekibin final testi için ayrıldı.
Kural ararken holdout'a bakarsak "test verisini görmüş" oluruz. Holdout satırları sadece split dosyasının doğru
yüklendiğini kontrol etmek için okundu, sonra atıldı: işlenmedi, kural aranmadı, skorlanmadı.</div>
""")

    # --- 2. Olculer ---
    H.append(f"""
<h2 id="olculer">2. Ölçüler: support, confidence, lift</h2>
<p>En yüksek lift'li kuralımız üzerinden: <b>{esc(rule_tr_plain(top['antecedent']))}</b>.
Bu koşullar development setinde <b>{n_(top['count_X'])} satırda</b> (≈{n_(top['accidents_X'])} kaza) görülüyor; bunların
<b>{n_(top['count_XT'])}</b> tanesi ciddi.</p>
<div class="formula">support    = {n_(top['count_XT'])} / {n_(f['N'])} = {pct(top['support'], 2)}   → kural verinin ne kadarında görülüyor</div>
<div class="formula">confidence = {n_(top['count_XT'])} / {n_(top['count_X'])} = {pct(top['confidence'], 1)}   → X varken ciddi kaza oranı</div>
<div class="formula">lift       = {pct(top['confidence'], 1)} / {pct(f['pS'], 1)} = {num(top['lift'])}   → genel orana göre kaç kat</div>
<p><b>Lift en önemli ölçü:</b> 1 ise ilişki yok, {num(top['lift'])} ise bu koşullarda ciddi kaza olasılığı ortalamanın
{num(top['lift'])} katı. Hedef nadir olduğu için confidence çoğu kuralda düşük kalır; bu yüzden asıl filtre lift.</p>
<p><b>Fisher exact testi:</b> "Bu kadar yüksek oran tesadüfen çıkabilir mi?" sorusunun p-değeri. Binlerce kural test
edildiği için <b>Benjamini–Hochberg (BH)</b> düzeltmesi uygulanır.</p>
""")

    # --- 3. Yontem ---
    H.append(f"""
<h2 id="yontem">3. Yöntem adım adım</h2>
<div class="steps">
  <div class="step"><b>Apriori ile sık kombinasyonları bul</b> Seviye seviye ilerler (1'li, 2'li, 3'lü koşul).
    Nadir bir kombinasyonun üst kümeleri hiç denenmez.
    <div class="why">Neden: {f['n_items']} item'dan binlerce kombinasyon çıkar; Apriori bunları hızlı ve eksiksiz tarar.
    Kendi yazdığımız Apriori, kaba kuvvet sayımla birebir aynı sonucu veriyor (otomatik kontrol).</div></div>
  <div class="step"><b>Multiple Minimum Support (MMS)</b> Her item'a kendi eşiği:
    <code>MIS(item) = max({a['mis_beta']} × support, {a['mis_floor']})</code>; bir kombinasyonun eşiği içindeki en küçük eşik.
    <div class="why">Neden: Tek bir eşik (örn. %1) nadir hedefleri öldürür. Ölümlü kaza oranı yalnızca {pct(f['pF'], 1)};
    tek eşik %1 ile hiç Fatal kuralı çıkmıyor.</div></div>
  <div class="step"><b>Filtreler</b> lift ≥ {num(a['min_lift'], 1)} · koşul en az {a['min_antecedent_count']} satırda ·
    improvement ≥ {num(a['min_improvement'])} · Fisher + BH ile anlamlı.
    <div class="why">Neden: lift zayıf ilişkileri, n ≥ {a['min_antecedent_count']} küçük örneklemdeki "şans" kurallarını,
    improvement gereksiz uzun kuralları, BH tesadüfen iyi görünen kuralları eler.</div></div>
  <div class="step"><b>Productive testi</b> Kuraldaki <i>her</i> koşul, o koşul çıkarılınca kalan kurala göre
    riski gerçekten artırıyor mu? (Webb, 2007)
    <div class="why">Neden: Bir kural filtreleri geçse de içindeki bir koşul "bedavaya binen" olabilir. Örnek:
    "{esc(rule_tr_plain(np1['antecedent']))}" (lift {num(np1['lift'])}) productive değil: koşullarından en az biri
    çıkarıldığında risk anlamlı biçimde düşmüyor (p = {num(np1['productive_p_max'])}). {f['n_rules']} kuraldan
    {f['n_rules'] - f['n_prod']} tanesi böyle.</div></div>
  <div class="step"><b>Kaza bazlı çapraz tekrar</b> Development seti split v2'nin 5 parçasına (fold) bölünmüş durumda;
    kural 4 parçada aranıp 5. parçada ölçülüyor.
    <div class="why">Neden: Kurallar gerçek mi, bu veriye özgü tesadüf mü? Görülmemiş <i>kazalarda</i> ölçmek gerekiyor
    (bölüm 6).</div></div>
</div>
""")

    # --- 4. Ekledik ---
    H.append(f"""
<h2 id="ekledik">4. Bu çalışmada eklediklerimiz ve nedenleri</h2>
<p>Temel Apriori kodu projede zaten vardı. Bu çalışma onu <b>güvenilirlik açısından sınadı</b>:</p>
{table(["Ne yaptık", "Neden"], [
        ["Kaza bazlı split (v2)", f"Satırlar kaza değil (≈{num(acc['rows_per_accident'], 1)} satır/kaza); aynı kaza hem kuralı bulan hem test eden tarafta olmasın"],
        ["Sadece development seti", "Holdout'u final testi için temiz tutmak"],
        ["Çapraz tekrar (5 fold, kaza bazlı)", "Kurallar gerçek mi, tesadüf mü? Görülmemiş kazalarda ölçmek"],
        ["Satır bazlı fold'larla kıyas", "Sızıntının sonuçları ne kadar iyimser gösterdiğini ölçmek (sadece kıyas)"],
        ["Productive testi", "Gereksiz koşul içeren kuralları işaretlemek"],
        [f"Duyarlılık ({len(SS)} ayar)", "Sonuçlar seçtiğimiz eşiklere ne kadar bağlı?"],
        ["Sahte kural deneyi (permütasyon)", "Çoklu test filtresinin gerçekten işe yaradığını göstermek"],
        ["Karar ağacı ile karşılaştırma", "İki yöntem aynı riskli grupları buluyor mu? (ağaç v2'de yeniden seçilince)"],
        ["10 otomatik kontrol", "Apriori, istatistikler, split / holdout koruması ve veri işleme doğru mu?"],
    ])}
""")

    # --- 5. Serious ---
    rows = []
    for i, r in enumerate(R.itertuples(index=False), 1):
        strong = r.productive and r.folds_found >= 4
        badge = ("<span class='badge b-good'>güçlü</span>" if strong else
                 "<span class='badge b-warn'>koşul fazlası</span>" if not r.productive else
                 "<span class='badge b-muted'>az tekrar</span>")
        rng = "" if pd.isna(r.heldout_lift_min) else (
            num(r.heldout_lift_min) if abs(r.heldout_lift_min - r.heldout_lift_max) < 5e-3
            else f"{num(r.heldout_lift_min)}–{num(r.heldout_lift_max)}")
        rows.append([str(i), rule_tr(r.antecedent), f"{n_(r.count_X)} ({n_(r.accidents_X)})", pct(r.confidence, 1),
                     num(r.lift), f"{int(r.folds_found)}/5", rng, badge])
    H.append(f"""
<h2 id="serious">5. Sonuç: ciddi kaza kuralları</h2>
<p>{f['n_rules']} kural bulundu. Productive olan: {f['n_prod']}. Hem productive hem de en az 4/5 tekrarda yeniden
bulunan: {len(f['strong'])} (<span class="badge b-good">güçlü</span>). Genel ciddi kaza oranı {pct(f['pS'], 1)}.</p>
{table(["#", "Koşullar (X)", "Satır (kaza)", "Ciddi oranı", "Lift", "Tekrar", "Görülmemiş veride lift", "Değerlendirme"],
       rows, num_cols=(2, 3, 4, 5, 6))}
<p class="why"><span class="badge b-warn">koşul fazlası</span> = en az bir koşul anlamlı katkı yapmıyor ·
<span class="badge b-muted">az tekrar</span> = productive ama en fazla 3/5 tekrarda bulundu.
"Tekrar" ve "görülmemiş veride lift" bölüm 6'daki çapraz tekrardan geliyor (lift aralığı, kuralın bulunduğu
tekrarlardaki test parçalarından).</p>
<figure><div class="frame">{img(figs / 'top_rules_target_Serious.png', 'En yüksek lift değerli kurallar')}</div>
<figcaption>En yüksek lift'li kurallar. Kesikli çizgi lift = 1 (ilişki yok).</figcaption></figure>

<h3>Ana temalar</h3>
<div class="card"><ul>
  <li><b>Tek araçlı kaza (en sağlam bulgu):</b> tek başına lift {num(one['lift'])}, {n_(one['count_X'])} satırla en geniş
    kapsamlı kural, 5/5 tekrar; kavşak olmayan yerde {num(one_nj['lift'])} (5/5). {f['n_variants']} duyarlılık ayarının
    hepsinde listede.</li>
  <li><b>Aydınlatmasız karanlık:</b> tek başına lift {num(dark['lift'])} ({n_(dark['count_X'])} satır); tek araçla
    birlikte {num(top['lift'])}: ciddi kaza oranı {pct(top['confidence'])}. Bu en çarpıcı kural, ama
    {n_(top['accidents_X'])} kazaya dayanıyor ve {int(top['folds_found'])}/5 tekrarda bulundu (küçük olduğu için bazı
    tekrarlarda eşiğin altında kalıyor). Bulunduğu tekrarlarda görülmemiş veride lift
    {num(top['heldout_lift_min'])}–{num(top['heldout_lift_max'])}: yönü sağlam, büyüklüğü belirsiz.</li>
  <li><b>Lambaların yandığı karanlık + tek araç:</b> lift {num(lit_one['lift'])}, {n_(lit_one['count_X'])} satır,
    {int(lit_one['folds_found'])}/5 tekrar. Aynı kombinasyon ölümlü kazaların tek kuralı (bölüm 8).</li>
  <li><b>Gece 00–06:</b> lift {num(night['lift'])} ({int(night['folds_found'])}/5); kavşak olmayan yerde
    {num(night_nj['lift'])} ({int(night_nj['folds_found'])}/5).</li>
  <li><b>18 yaş altı sürücü:</b> lift {num(u18['lift'])}, tekrar {int(u18['folds_found'])}/5.</li>
  <li><b>Zayıf olanlar:</b> ıslak yol + normal hava (lift {num(wet['lift'])}) görülmemiş veride
    {num(wet['heldout_lift_min'])}–{num(wet['heldout_lift_max'])}, yani sınırda. Productive olmayan ve 1–3/5 tekrarlı
    kurallar muhtemelen tesadüf.</li>
</ul></div>
""")

    # --- 6. Tekrar ---
    H.append(f"""
<h2 id="tekrar">6. Kurallar tekrar ediyor mu? (çapraz tekrar)</h2>
<p><b>Nasıl:</b> Development seti split v2'nin 5 parçasına (outer fold) bölünmüş. Her seferinde kurallar 4 parçada arandı,
5. parçada ölçüldü; bu parça kural aranırken hiç kullanılmadı. Bir kazanın bütün satırları tek bir parçada.</p>
<p><b>Neden:</b> Kuralları lift'i yüksek olanlardan seçiyoruz. Bu seçim, şans eseri yüksek çıkanları da içerir
("winner's curse"). Görülmemiş kazalarda ölçmek bunu ortaya çıkarır.</p>
<div class="stats">
  <div class="stat"><div class="v">{pct(g['share_val_lift_gt1'])}</div><div class="l">görülmemiş parçada da lift &gt; 1 ({int(g['rule_fold_pairs'])} kural×parça)</div></div>
  <div class="stat"><div class="v">{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}</div><div class="l">medyan lift: bulunduğu veri → görülmemiş veri</div></div>
  <div class="stat"><div class="v">{pct(g['share_val_raw_p05'])}</div><div class="l">görülmemiş parçada tek başına anlamlı (p &lt; 0,05)</div></div>
</div>
<p>Yorum: Kuralların çoğu yönünü koruyor ama medyan lift yaklaşık {pct(1 - g['median_val_lift'] / g['median_disc_lift'])}
düşüyor. Görülmemiş parça ~{n_(g['validation_target_rows_per_fold'])} ciddi satır içerdiği için küçük kurallar orada tek
başına anlamlı çıkamıyor; bu yüzden "lift &gt; 1" yön kontrolü, "p &lt; 0,05" katı kontrol olarak okunmalı.</p>
<h3>Sızıntı ne kadar fark ettiriyor?</h3>
<p>Aynı development verisinde, kazaları gözetmeyen (satır bazlı) fold'larla aynı analiz yapıldı. Bu fold'lar sadece kıyas
içindir; sonuç olarak kullanılmaz.</p>
{table(["Fold türü", "Kural×parça", "Görülmemiş parçada lift &gt; 1", "p &lt; 0,05", "Medyan lift (bulunan → görülmemiş)"], [
        ["<b>Kaza bazlı (asıl sonuç)</b>", str(int(g['rule_fold_pairs'])), pct(g['share_val_lift_gt1']), pct(g['share_val_raw_p05']),
         f"{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}"],
        ["Satır bazlı (sadece kıyas)", str(int(w['rule_fold_pairs'])), pct(w['share_val_lift_gt1']), pct(w['share_val_raw_p05']),
         f"{num(w['median_disc_lift'])} → {num(w['median_val_lift'])}"],
    ], num_cols=(1, 2, 3, 4))}
<div class="callout warm">Satır bazlı fold'larda {n_(acc['accidents_spanning_row_level_folds'])} kaza birden fazla parçaya
bölünüyor ({n_(acc['same_accident_pairs_across_row_level_folds'])} aynı-kaza satır çifti ayrı parçalarda). Aynı kazanın
satırları neredeyse hep aynı şiddete sahip ({pct(acc['severity_agreement_same_accident_pairs'], 1)}), yani test parçası kuralı
bulan tarafın "kopyasını" görüyor. Sonuç: kurallar olduğundan {pct(w['share_val_lift_gt1'] - g['share_val_lift_gt1'])} puan daha
iyi tutuyor görünüyor. Kaza bazlı split bu iyimserliği ortadan kaldırıyor.</div>
<figure><div class="frame">{img(figs / 'crossfit_lift.png', 'Bulunan ve görülmemiş veride lift karşılaştırması')}</div>
<figcaption>Her nokta bir kural×parça. Kesikli çizginin altındaki noktalar görülmemiş veride zayıflayan kurallar;
noktalı çizginin (lift = 1) altındakiler yön değiştirenler.</figcaption></figure>
""")

    # --- 7. Coklu test ---
    H.append(f"""
<h2 id="coklu">7. Çoklu test: sahte kural deneyi</h2>
<p><b>Nasıl:</b> "Ciddi" etiketi satırlar arasında rastgele karıştırıldı ({int(pb['n'])} kez). Artık hiçbir koşul gerçekten
ciddi kazayla ilişkili değil; bulunan her kural sahte.</p>
{table(["Ayar", "Gerçek veride kural", "Karışık hedefte ortalama", "En çok", "En az 1 sahte kural çıkan deneme"], [
        ["Bizim ayar (Fisher + BH)", str(int(SS.loc['baseline', 'dev_rules'])), num(pb['mean'], 1), str(int(pb['max'])), f"{int(pb['any'])}/{int(pb['n'])}"],
        ["Fisher, düzeltmesiz (p &lt; 0,05)", str(int(SS.loc['raw_p_no_bh', 'dev_rules'])), num(pr['mean'], 1), str(int(pr['max'])), f"{int(pr['any'])}/{int(pr['n'])}"],
        ["Hiç anlamlılık testi yok", str(int(SS.loc['no_significance_filter', 'dev_rules'])), num(pn['mean'], 1), str(int(pn['max'])), f"{int(pn['any'])}/{int(pn['n'])}"],
    ], num_cols=(1, 2, 3, 4))}
<div class="callout good"><b>Sonuç:</b> Filtresiz yöntem tamamen rastgele veride bile ortalama {num(pn['mean'], 1)} kural
buluyor; gerçek veride bulduğu {int(SS.loc['no_significance_filter', 'dev_rules'])} kuralın önemli bir kısmı bu yüzden şüpheli.
Bizim ayarımız {int(pb['n'])} denemenin hiçbirinde sahte kural bulmadı. Gevşek ayarların <i>fazladan</i> bulduğu kurallar
görülmemiş veride de kötü: lift &gt; 1 oranı düzeltmesizde {pct(xr['share_val_lift_gt1'])}, filtresizde
{pct(xn['share_val_lift_gt1'])} (bizim kurallar {pct(xb['share_val_lift_gt1'])}); anlamlı olma oranı
{pct(xr['share_val_raw_p05'])} ve {pct(xn['share_val_raw_p05'])} (bizim kurallar {pct(xb['share_val_raw_p05'])}).</div>
<p class="why">Not: Karıştırma şu an satır bazlı. Aynı kazanın satırları birlikte karıştırılırsa test daha gerçekçi olur;
bu, kaza düzeyinde sayım adımında yapılacak (bölüm 12).</p>
""")

    # --- 8. Fatal ---
    H.append(f"""
<h2 id="fatal">8. Ölümlü (Fatal) kazalar</h2>
<p>Development setinde sadece <b>{f['nF']} ölümlü satır</b> var (≈{f['fatal_acc']} kaza). Bulunan tek kural:</p>
{table(["Koşullar", "Satır (kaza)", "Ölümlü oranı", "Lift", "Tekrar", "Görülmemiş veride lift"], [[
        rule_tr(fr['antecedent']), f"{n_(fr['count_X'])} ({n_(fr['accidents_X'])})", pct(fr['confidence'], 1),
        num(fr['lift']), f"{int(fr['folds_found'])}/5", f"{num(fr['heldout_lift_min'])}–{num(fr['heldout_lift_max'])}"]],
       num_cols=(1, 2, 3, 4, 5))}
<p>Bu koşullarda ölümlü kaza oranı genel oranın {num(fr['lift'])} katı; {int(fr['folds_found'])}/5 tekrarda yeniden bulundu ve
bulunduğu her tekrarda görülmemiş kazalarda da lift &gt; 1. Ama mutlak oran hâlâ düşük ({pct(fr['confidence'], 1)}) ve
{n_(fr['accidents_XT'])} ölümlü kazaya dayanıyor.</p>
<div class="callout warm"><b>Fold'larda çıkan diğer Fatal kurallar tutmuyor.</b> Çapraz tekrarda toplam
{int(fg['rule_fold_pairs'])} kural×parça çıktı: {f['fat_main_pairs']} tanesi bu kural (hepsinde lift &gt; 1), kalan
{f['fat_oth_pairs']} tanesi {f['fat_oth_folds']} farklı parçada bulunan başka kurallar. Bu {f['fat_oth_pairs']} kuralın sadece
{f['fat_oth_gt1']} tanesi görülmemiş kazalarda lift &gt; 1 verdi; {f['fat_oth_zero']} tanesinde koşullara uyan test
satırlarında hiç ölümlü kaza yok. Hepsi birlikte medyan lift {num(fg['median_disc_lift'])} → <b>{num(fg['median_val_lift'])}</b>. Satır bazlı fold'lar
{pct(fw['share_val_lift_gt1'])} lift &gt; 1 ve {num(fw['median_disc_lift'])} → {num(fw['median_val_lift'])} gösteriyordu: az sayıda
ölümlü kazada sızıntının etkisi çok büyük.</div>
<div class="card"><b>Neden sadece bir kural? İki bulgu:</b><ul>
  <li><b>MMS burada tek eşik gibi çalışıyor:</b> config'te Fatal için elle {num(a['mis_overrides'].get(FAT), 3)} eşiği verilmiş;
    bu yüzden her Fatal kombinasyonunun eşiği {num(a['mis_overrides'].get(FAT), 3)}. Tek eşik {num(a['mis_overrides'].get(FAT), 3)} ile
    sonuç aynı ({int(SF.loc['single_minsup_0.002', 'dev_rules'])} kural), elle eşik olmadan {int(SF.loc['no_manual_mis', 'dev_rules'])},
    tek eşik %1 ile {int(SF.loc['single_minsup_0.01', 'dev_rules'])}.</li>
  <li><b>Asıl kısıt improvement filtresi:</b> "uzun kural kısasından en az {num(a['min_improvement'])} daha yüksek
    confidence'a sahip olmalı" kuralı mutlak bir fark. Serious için bu {num(f['imp_lift_S'])} lift birimi, ama
    taban oranı {pct(f['pF'], 1)} olan Fatal için {num(f['imp_lift_F'])} lift birimi: çok katı.</li>
</ul></div>
<div class="callout warn"><b>Filtreyi Fatal'ın oranına göre ölçekleyince</b> {int(fs['dev_rules'])} kural çıkıyor. Görülmemiş
kazalarda lift &gt; 1 olanların oranı {pct(frs_g['share_val_lift_gt1'])}, ama tek başına anlamlı olanlar sadece
{pct(frs_g['share_val_raw_p05'])} (Serious kurallarında {pct(g['share_val_raw_p05'])}). Her görülmemiş parçada
~{n_(frs_g['validation_target_rows_per_fold'])} ölümlü satır var; bu kadar az veriyle tek tek güvenilir çok kural çıkarmak
mümkün değil. Satır bazlı fold'lar bu ayarda {pct(frs_r['share_val_lift_gt1'])} gösteriyordu.</div>
""")

    # --- 9. Duyarlilik ---
    def sc_(v, col="dev_rules"):
        return int(SS.loc[v, col])
    H.append(f"""
<h2 id="duyarlilik">9. Parametre duyarlılığı ({len(SS)} ayar)</h2>
<p>Her satırda tek bir ayar değiştirildi; hem kural sayısı hem de görülmemiş veride tutma oranı ölçüldü.</p>
<div class="card"><ul>
  <li><b>MMS beta kural sayısını çok etkiliyor:</b> beta 0,05 → {sc_('mis_beta_0.05')} kural, 0,1 (bizim) → {sc_('baseline')},
    0,2 → {sc_('mis_beta_0.2')}. Tek eşik %1 → {sc_('single_minsup_0.01')}, tek eşik %0,3 → {sc_('single_minsup_0.003')} kural.</li>
  <li><b>Kural uzunluğu:</b> en fazla 2 koşul → {sc_('max_len_2')}, 3 (bizim) → {sc_('baseline')}, 4 → {sc_('max_len_4')}:
    4. koşula izin vermek sadece {sc_('max_len_4') - sc_('baseline')} kural ekliyor.</li>
  <li><b>Karanlık türlerini birleştirmek</b> {sc_('darkness_merged')} kural veriyor ve "aydınlatma yok" / "lambalar yanıyor"
    ayrımını kaybettiriyor; oysa en yüksek lift'li kurallar tam bu ayrıma dayanıyor.</li>
  <li><b>Sadece productive kurallar</b> istenirse {sc_('productive_only')} kural kalıyor.</li>
  <li><b>Ana mesaj sağlam:</b> ayarlar değişse de görülmemiş veride lift &gt; 1 oranı {pct(shares.min())}–{pct(shares.max())}
    aralığında. Temalar {f['n_variants']} ayarın kaçında listede: tek araç {tc[ONE_VEH]}, gece 00–06 {tc[NIGHT]},
    18 yaş altı {tc[U18]}, kavşak yok {tc[NO_JUNC]}, lambalı karanlık {tc[DARK_LIT]}, aydınlatmasız karanlık {tc[DARK_NL]}.</li>
</ul></div>
<figure><div class="frame">{img(figs / 'sensitivity_target_Serious.png', 'Serious için parametre duyarlılığı')}</div>
<figcaption>Sol: development setinde kural sayısı. Orta ve sağ: görülmemiş veride tutma oranları (n = kural×parça sayısı).</figcaption></figure>
<details><summary>Fatal için duyarlılık grafiği</summary>
<figure><div class="frame">{img(figs / 'sensitivity_severity_original_Fatal_injury.png', 'Fatal için parametre duyarlılığı')}</div>
<figcaption>Fatal'da beta ve floor ayarları sonucu değiştirmiyor (eşik her zaman elle verilen değer).</figcaption></figure></details>
""")

    # --- 10. Agac ---
    H.append(tree_section(d, f))

    # --- 11. Split v2 ---
    H.append(f"""
<h2 id="split">11. Kaza bazlı split (v2): ne değişti?</h2>
<div class="callout warm">
<p><b>Sorun:</b> Veri setinde bir satır bir kaza değil, kazaya karışan bir kişi / araç. Ardışık satırlar aynı saat, gün,
araç sayısı, kazazede sayısı, ışık, hava ve yol durumunu paylaşıyorsa aynı kaza. Bu satırların şiddeti de
{pct(acc['severity_agreement_same_accident_pairs'], 1)} oranında aynı (diğer komşu satırlarda
{pct(acc['severity_agreement_other_adjacent_pairs'], 1)}). Eski split (v1) satırları rastgele böldüğü için v1 holdout'unun
{n_(v1c['v1_holdout_rows'])} satırından {n_(v1c['v1_holdout_rows_with_same_accident_in_v1_dev'])} tanesinin aynı kazadan bir
"ikizi" development'taydı: test, eğitimde görülen kazaları da ölçüyordu.</p></div>
<div class="steps">
  <div class="step"><b>Kaza kimliği (accident_id)</b> Ham dosyada ardışık satırlar yukarıdaki 7 sütunda aynıysa aynı kaza
    numarasını alıyor. Tüm dosyada {n_(sc['n_accidents'])} kaza, kaza başına ortalama {num(sc['rows_per_accident_mean'])} satır.</div>
  <div class="step"><b>Gruplu ve katmanlı bölme</b> <code>StratifiedGroupKFold</code>: bir kazanın bütün satırları aynı
    tarafa düşüyor, ve kaza şiddeti oranları (Slight / Serious / Fatal) her parçada aynı tutuluyor.</div>
  <div class="step"><b>Development içinde fold'lar</b> 5 outer fold (çapraz tekrar için) ve 10 inner fold; hepsi kaza bazlı.</div>
  <div class="step"><b>Kontroller</b> Hiçbir kaza iki tarafta değil (development/holdout: {sc['accidents_spanning']['partition']},
    fold'lar arası: {sc['accidents_spanning']['outer_fold']}). Dosya hash'i sabitlendi; değiştirilmiş bir split dosyası reddediliyor.</div>
</div>
{table(["Parça", "Satır", "Kaza", "Serious oranı", "Fatal oranı"], [
        ["Development", n_(dd['rows']), n_(f['A']), pct(dd['serious_rate'], 2), pct(dd['fatal_rate'], 2)],
        ["Holdout", n_(dh['rows']), n_(f['A_hold']), pct(dh['serious_rate'], 2), pct(dh['fatal_rate'], 2)],
    ], num_cols=(1, 2, 3, 4))}
<p class="why">Oranlar arasındaki en büyük fark (tüm parçalar ve fold'lar): {num(sc['max_serious_rate_gap'] * 100)} puan.
{sc['mixed_label_accidents']} kazanın satırlarında farklı şiddet etiketleri var; bunlar da tek parça olarak taşınıyor.</p>
""")

    # --- 12. Sinirlamalar ---
    H.append(f"""
<h2 id="sinir">12. Sınırlamalar ve sıradaki adım</h2>
<div class="card"><ul>
  <li><b>Nedensellik değil:</b> Kurallar birlikte görülmeyi gösterir. "Aydınlatmasız karanlık ciddi kazaya neden olur"
    diyemeyiz; olası açıklama (hız, görüş) ayrı bir soru.</li>
  <li><b>Sayım hâlâ satır bazlı:</b> Split ve çapraz tekrar artık kaza bazlı, ama support, Fisher testi ve sahte kural
    deneyi hâlâ satırları sayıyor. Aynı kazanın satırları bağımsız olmadığı için p-değerleri biraz iyimser; tablolarda
    bu yüzden tahmini kaza sayısı da var. <b>Sıradaki adım: kaza düzeyinde sayım ve testler.</b></li>
  <li><b>Fatal için veri az:</b> {f['nF']} satır ≈ {f['fatal_acc']} kaza; tek kural bile dikkatle yorumlanmalı.</li>
  <li><b>Kaza gruplaması bir tahmin:</b> veri setinde kaza kimliği yok; ardışık satırların ortak alanlarından çıkarıldı.</li>
  <li><b>Ayarlar v2'den önce seçildi:</b> MMS ve filtre eşikleri config'teki değerler; v2'de değiştirilmedi, sadece
    duyarlılık analiziyle sınandı.</li>
  <li><b>Holdout henüz açılmadı:</b> v2 holdout'unun {n_(f['hold_from_v1_dev'])} / {n_(v1c['v2_holdout_rows'])} satırı v1'de
    development'taydı. Bu yüzden v1'de verilen bütün kararlar (model, eşik, kural ayarları) holdout açılmadan önce v2
    development'ında yeniden verilip dondurulmalı; holdout sonra bir kez açılır.</li>
</ul></div>
""")

    # --- 13. Sunum ---
    v1box = ""
    if "v1" in f:
        v1, g1 = f["v1"], f["v1"]["cf_g"]
        v1box = f"""
<div class="callout info"><b>Önceki sunumdan (v1) farkı:</b>
{table(["", "v1 (eski split)", "v2 (kaza bazlı split)"], [
        ["Serious kuralı", str(v1['n_rules']), str(f['n_rules'])],
        ["Güçlü kanıtlı kural", str(v1['strong']), str(len(f['strong']))],
        ["Görülmemiş veride lift &gt; 1", pct(g1['share_val_lift_gt1']), pct(g['share_val_lift_gt1'])],
        ["Medyan lift (bulunan → görülmemiş)", f"{num(g1['median_disc_lift'])} → {num(g1['median_val_lift'])}",
         f"{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}"],
    ], num_cols=(1, 2))}
<p class="why">Dikkat: v1 ve v2'nin development satırları farklı, bu yüzden bu fark tek başına sızıntının etkisi değil.
Sızıntının etkisini aynı veride gösteren karşılaştırma bölüm 6'daki tablo ({pct(w['share_val_lift_gt1'])} yerine
{pct(g['share_val_lift_gt1'])}). Ana temalar (tek araç, karanlık, gece, kavşak yok, 18 yaş altı) iki sürümde de var.</p></div>
"""
    H.append(f"""
<h2 id="sunum">13. Sunum akışı ve olası sorular</h2>
<h3>Önerilen akış (6 slayt)</h3>
<div class="steps">
  <div class="step"><b>Soru ve yaklaşım</b> Sepet benzetmesi, X → Serious, sadece development seti.</div>
  <div class="step"><b>Veri sızıntısı ve kaza bazlı split</b> Satır ≠ kaza; v2 split'i (bölüm 11).</div>
  <div class="step"><b>Ölçüler ve yöntem</b> Tek örnek kural üzerinden support / confidence / lift; Apriori + MMS + filtreler + productive testi.</div>
  <div class="step"><b>Bulgular</b> Ana temalar ve lift grafiği; en sağlam bulgu tek araçlı kaza, en yüksek lift {num(top['lift'])}.</div>
  <div class="step"><b>Güvenilirlik</b> Çapraz tekrar ({pct(g['share_val_lift_gt1'])}; satır bazlı {pct(w['share_val_lift_gt1'])}) ve sahte kural deneyi ({num(pb['mean'], 0)} vs {num(pn['mean'], 1)}).</div>
  <div class="step"><b>Fatal ve sınırlamalar</b> Az veri; kaza düzeyinde sayım sıradaki adım.</div>
</div>
{v1box}
<h3>Olası sorular</h3>
<details><summary>Önceki sunumdaki rakamlar neden değişti?</summary>
<p>Eski split aynı kazanın satırlarını development ve holdout'a dağıtıyordu (v1 holdout'unun
{n_(v1c['v1_holdout_rows_with_same_accident_in_v1_dev'])} / {n_(v1c['v1_holdout_rows'])} satırı). Yeni split kazaları bölmüyor,
bu yüzden bütün analiz yeni development setinde baştan yapıldı. Aynı veride satır bazlı fold'lar
{pct(w['share_val_lift_gt1'])}, kaza bazlı fold'lar {pct(g['share_val_lift_gt1'])} gösteriyor: fark sızıntının etkisi.</p></details>
<details><summary>Neden tek bir minimum support yerine MMS kullandınız?</summary>
<p>Ciddi kaza {pct(f['pS'], 1)}, ölümlü kaza {pct(f['pF'], 1)}. Tek bir %1 eşiği ile Fatal için hiç kural çıkmıyor
({int(SF.loc['single_minsup_0.01', 'dev_rules'])}). MMS her item'a kendi sıklığına göre eşik verir. Not: Fatal'da elle verilen
eşik yüzünden MMS pratikte tek eşik {num(a['mis_overrides'].get(FAT), 3)} ile aynı çalışıyor.</p></details>
<details><summary>Lift {num(top['lift'])} tam olarak ne demek? Bu kurala güvenebilir miyiz?</summary>
<p>Bu koşullarda ciddi kaza oranı {pct(top['confidence'], 1)}, genel oran {pct(f['pS'], 1)}; oran {num(top['lift'])} kat.
Ama kural {n_(top['accidents_X'])} kazaya dayanıyor ve 5 tekrarın {int(top['folds_found'])}'ünde bulundu; bulunduğu tekrarlarda
görülmemiş veride lift {num(top['heldout_lift_min'])}–{num(top['heldout_lift_max'])}. Yön güvenilir, kesin büyüklük değil.
Daha sağlam bulgu tek araçlı kaza (lift {num(one['lift'])}, 5/5).</p></details>
<details><summary>Neden holdout kullanmadınız?</summary>
<p>Holdout ekibin final testi için ayrıldı. Kuralları development içinde 5 parçalı, kaza bazlı çapraz tekrarla test ettik;
holdout'u görmeden "görülmemiş kaza" ölçümü yaptık. Holdout, bütün kararlar v2'de verilip dondurulduktan sonra bir kez açılacak.</p></details>
<details><summary>Kurallar tesadüf olabilir mi?</summary>
<p>Üç önlem: Fisher + BH düzeltmesi, kaza bazlı çapraz tekrar ({pct(g['share_val_lift_gt1'])} yönünü koruyor), sahte kural
deneyi (rastgele hedefte bizim ayar {num(pb['mean'], 0)}, filtresiz {num(pn['mean'], 1)} kural).</p></details>
<details><summary>Karar ağacı ile karşılaştırma nerede?</summary>
<p>Final ağaç eski split'te eğitildi; yeni development satırlarına uymuyor. Ağaç v2'de yeniden seçildiğinde karşılaştırma
otomatik yapılacak.</p></details>
<details><summary>Ölümlü kazalar için neden bu kadar az kural?</summary>
<p>{f['nF']} satır (≈{f['fatal_acc']} kaza) çok az. Tek kural tekrarlarda tutuyor, ama fold'larda çıkan diğer
{f['fat_oth_pairs']} Fatal kuralından sadece {f['fat_oth_gt1']} tanesi görülmemiş kazalarda lift &gt; 1 veriyor. Filtre gevşetilince {int(fs['dev_rules'])} kural
çıkıyor; tek başına anlamlı olanların oranı {pct(frs_g['share_val_raw_p05'])}.</p></details>
""")

    # --- 14. Dosyalar ---
    H.append(f"""
<h2 id="dosyalar">14. Dosyalar ve çalıştırma</h2>
{table(["Dosya", "İçerik"], [
        ["<code>experiments/accident_split_v2.py</code>", "Kaza kimliği ve kaza bazlı split (v2)"],
        [f"<code>outputs/{esc(d['split_name'])}/</code>", "Split dosyası, dağılım ve kontroller"],
        ["<code>experiments/huseyin_association_rules.py</code>", "Deneyin kendisi (~4 dk)"],
        ["<code>experiments/huseyin_association_checks.py</code>", "10 otomatik doğrulama kontrolü"],
        ["<code>experiments/huseyin_association_explainer.py</code>", "Bu sayfayı ve kısa özeti üretir"],
        [f"<code>experiments/results/{esc(d['run'])}.md</code>", "Ayrıntılı İngilizce sonuç raporu (tüm tablolar)"],
        [f"<code>experiments/results/{esc(d['run'])}_summary_tr.md</code>", "Kısa Türkçe özet"],
        [f"<code>outputs/{esc(d['run'])}/</code>", "Tüm CSV'ler, grafikler ve ayarlar"],
    ])}
<div class="formula">python experiments/accident_split_v2.py &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# split (bir kez)<br>
python experiments/huseyin_association_rules.py &nbsp;&nbsp;# deney<br>
python experiments/huseyin_association_checks.py &nbsp;# kontroller<br>
python experiments/huseyin_association_explainer.py # bu sayfa</div>
<footer>Kaynaklar: Liu, Hsu &amp; Ma (1999) Multiple minimum supports · Webb (2007) Discovering significant patterns ·
Benjamini &amp; Hochberg (1995) · Bedane (2020) RTA Dataset, Mendeley Data. Sayfa
<code>huseyin_association_explainer.py</code> tarafından üretildi; rakamları elle değiştirmeyin.</footer>
""")
    body = "\n".join(H)
    return (f"<!doctype html>\n<html lang='tr'>\n<head>\n<meta charset='utf-8'>\n"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
            f"<title>Birliktelik Kuralları Özeti (split v2)</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n{body}\n"
            f"</main>\n</body>\n</html>\n")


# -----------------------------------------------------------------------------
# Kisa Turkce ozet
# -----------------------------------------------------------------------------
def build_summary(d: dict, f: dict) -> str:
    top, g, w = f["top"], f["cf_g"], f["cf_r"]
    a, SS, SF, perm = f["a"], f["SS"], f["SF"], f["perm"]
    pb, pn = perm.loc["baseline"], perm.loc["no_significance_filter"]
    fr = d["F"].iloc[0]
    one = find_rule(d["R"], ONE_VEH)
    one_nj = find_rule(d["R"], NO_JUNC, ONE_VEH)
    L = [f"# Birliktelik kuralları: kısa özet ({d['run']}, kaza bazlı split v2)", "",
         f"Ayrıntılı anlatım: `experiments/results/{d['run']}_explainer.html` · Tüm tablolar: "
         f"`experiments/results/{d['run']}.md`. Bu dosya `huseyin_association_explainer.py` ile üretildi.", "",
         "## Ne yaptık?", "",
         f"- Kaza bazlı split v2'nin **sadece development setinde** ({n_(f['N'])} satır ≈ {n_(f['A'])} kaza) "
         "`X → Serious` ve `X → Fatal` kuralları arandı; holdout kullanılmadı. Bir kazanın bütün satırları aynı tarafta.",
         f"- Yöntem: kendi yazdığımız Apriori + multiple minimum support (MIS = max({a['mis_beta']} × support, "
         f"{a['mis_floor']})), lift ≥ {num(a['min_lift'], 1)}, koşul ≥ {a['min_antecedent_count']} satır, improvement ≥ "
         f"{num(a['min_improvement'])}, Fisher exact + Benjamini–Hochberg.",
         "- Eklenenler: productive testi, kaza bazlı 5 parçalı çapraz tekrar (satır bazlı fold'larla kıyaslı), "
         f"{len(SS)} ayarlı duyarlılık analizi, sahte kural (permütasyon) deneyi, 10 otomatik kontrol.", "",
         "## Ne bulduk?", "",
         f"- Serious için **{f['n_rules']} kural**. Productive: {f['n_prod']}; hem productive hem en az 4/5 tekrarda "
         f"yeniden bulunan: {len(f['strong'])}.",
         f"- En sağlam bulgu tek araçlı kaza: lift {num(one['lift'])} ({n_(one['count_X'])} satır, 5/5 tekrar); kavşak "
         f"olmayan yerde {num(one_nj['lift'])}.",
         f"- En yüksek lift: **{rule_tr_plain(top['antecedent'])}** → ciddi kaza oranı {pct(top['confidence'], 1)} "
         f"(genel {pct(f['pS'], 1)}), lift {num(top['lift'])}; ama {n_(top['count_X'])} satır ≈ {n_(top['accidents_X'])} kaza "
         f"ve {int(top['folds_found'])}/5 tekrar.",
         "- Tutarlı risk faktörleri: tek araçlı kaza, karanlık (aydınlatmasız ve lambalı), kavşak olmayan yer, "
         "gece 00–06, 18 yaş altı sürücü.",
         f"- Görülmemiş kazalarda riski artırmaya devam eden kural oranı {pct(g['share_val_lift_gt1'])}; medyan lift "
         f"{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}. Kazaları bölen satır bazlı fold'lar "
         f"{pct(w['share_val_lift_gt1'])} gösteriyor (sızıntının iyimserliği).",
         f"- Çoklu test: hedef rastgele karıştırılınca filtresiz yöntem ortalama {num(pn['mean'], 1)} sahte kural buluyor, "
         f"bizim ayarımız {num(pb['mean'], 0)}.",
         f"- Fatal ({f['nF']} satır ≈ {f['fatal_acc']} kaza): tek kural (**{rule_tr_plain(fr['antecedent'])}**, lift "
         f"{num(fr['lift'])}, {int(fr['folds_found'])}/5 tekrar). Fold'larda çıkan diğer {f['fat_oth_pairs']} Fatal kuralından "
         f"sadece {f['fat_oth_gt1']} tanesi görülmemiş kazalarda lift > 1 veriyor.",
         "- Karar ağacı karşılaştırması bu sürümde yok: final ağaç eski split'te eğitildi; v2'de yeniden seçilince otomatik yapılacak.",
         "", "## Dikkat", "",
         "- Support, Fisher testi ve permütasyon hâlâ satır sayıyor; sıradaki adım kaza düzeyinde sayım.",
         f"- v2 holdout'unun {n_(f['hold_from_v1_dev'])} / {n_(f['v1cmp']['v2_holdout_rows'])} satırı v1'de development'taydı: "
         "v1'de verilen kararlar holdout açılmadan önce v2'de yeniden verilmeli.",
         "- Kurallar birlikte görülmeyi gösterir, nedensellik değil.", ""]
    return "\n".join(L)


def main(run: str) -> None:
    d = load(run)
    f = facts(d)
    html_path = RESULTS_DIR / f"{run}_explainer.html"
    md_path = RESULTS_DIR / f"{run}_summary_tr.md"
    html_path.write_text(build_html(d, f), encoding="utf-8")
    md_path.write_text(build_summary(d, f), encoding="utf-8")
    print(f"Wrote {html_path.relative_to(ROOT)} ({html_path.stat().st_size / 1024:.0f} KB)")
    print(f"Wrote {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Turkish explainer (HTML) and short summary for the association rules run")
    ap.add_argument("--run-name", default=DEFAULT_RUN)
    main(ap.parse_args().run_name)
