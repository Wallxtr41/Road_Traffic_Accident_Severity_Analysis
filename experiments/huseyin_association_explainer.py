"""huseyin_association_explainer.py - Association rules calismasi icin Turkce anlatim (HTML) + kisa ozet (MD)
==========================================================================================================
huseyin_association_rules.py'nin ciktilarini OKUR, hicbir analiz yapmaz. Tum rakamlar
outputs/<run-name>/ altindaki CSV / JSON dosyalarindan gelir (elle rakam yazilmaz), grafikler
HTML'e gomulur; dosya tek basina her tarayicida acilir.

Calistirma (proje klasorunden, once deney calismis olmali):
    python experiments/huseyin_association_explainer.py
    python experiments/huseyin_association_explainer.py --run-name huseyin_association_v1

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
DEFAULT_RUN = "huseyin_association_v1"
SER, FAT = "target=Serious", "severity_original=Fatal injury"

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


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def load(run: str) -> dict:
    out = ROOT / "outputs" / run

    def csv(name):
        return pd.read_csv(out / f"{name}.csv", encoding="utf-8-sig")
    d = {"out": out, "run": run,
         "R": csv("dev_rules_target_Serious"), "F": csv("dev_rules_severity_original_Fatal_injury"),
         "OV": csv("crossfit_overall"), "S": csv("sensitivity_summary"), "P": csv("permutation_null"),
         "T": csv("tree_vs_association"), "X": csv("extra_rule_pairs"), "SR": csv("sensitivity_rules"),
         "CFG": json.loads((out / "experiment_config.json").read_text(encoding="utf-8")),
         "MD": (RESULTS_DIR / f"{run}.md").read_text(encoding="utf-8")}
    tree = d["CFG"]["final_tree"]
    d["tree_leaves"] = pd.read_csv(ROOT / "outputs" / "azra_selection" / f"rules_{tree}.csv", encoding="utf-8-sig")
    return d


def facts(d: dict) -> dict:
    """Metinde kullanilan tum rakamlar tek yerde (hepsi ciktilardan)."""
    R, F, OV, S, P, T, X, CFG = (d[k] for k in ("R", "F", "OV", "S", "P", "T", "X", "CFG"))
    a = CFG["association_settings"]
    f = {"N": CFG["split"]["n_development"], "N_hold": CFG["split"]["n_holdout_not_used"],
         "N_all": CFG["split"]["n_rows_total"], "acc": CFG["accidents"], "a": a,
         "n_items": CFG["n_items"], "n_feats": len(CFG["features_used"]), "tree": CFG["final_tree"]}
    f["pS"] = float(R["confidence"].iloc[0] / R["lift"].iloc[0])
    f["pF"] = float(F["confidence"].iloc[0] / F["lift"].iloc[0])
    f["nS"], f["nF"] = round(f["pS"] * f["N"]), round(f["pF"] * f["N"])
    m = re.search(r"\(about (\d+) accidents\)", d["MD"])
    if not m:
        raise ValueError("Fatal accident count not found in the results markdown")
    f["fatal_acc"] = int(m.group(1))
    f["n_rules"], f["n_prod"] = len(R), int(R["productive"].sum())
    f["strong"] = R[R["productive"] & (R["folds_found"] >= 4)]
    f["top"], f["topprod"] = R.iloc[0], R[R["productive"]].iloc[0]

    def ov(setting, scheme, target):
        r = OV[(OV["setting"] == setting) & (OV["scheme"] == scheme) & (OV["target"] == target)]
        if len(r) != 1:
            raise KeyError((setting, scheme, target))
        return r.iloc[0]
    f["cf_g"], f["cf_r"] = ov("baseline", "accident-grouped", SER), ov("baseline", "shared row-level", SER)
    f["cf_fat_scaled_g"] = ov("improvement_scaled", "accident-grouped", FAT)
    f["cf_fat_scaled_r"] = ov("improvement_scaled", "shared row-level", FAT)
    f["cf_fat_g"] = ov("baseline", "accident-grouped", FAT)
    f["SS"] = S[S["target"] == SER].set_index("variant")
    f["SF"] = S[S["target"] == FAT].set_index("variant")
    g = P.groupby("setting", sort=False)["n_rules"]
    f["perm"] = pd.DataFrame({"mean": g.mean(), "max": g.max(), "any": g.apply(lambda v: int((v > 0).sum())),
                              "n": g.size()})
    f["X"] = X.set_index("setting")
    f["imp_lift_S"], f["imp_lift_F"] = a["min_improvement"] / f["pS"], a["min_improvement"] / f["pF"]
    f["tree_feats"] = sorted({m.group(1) for r in d["tree_leaves"]["rule"]
                              for m in re.finditer(r"([A-Za-z_]+) (?:!=|=|not in|in) ", r)})
    f["rule_feats"] = sorted({it.split("=", 1)[0] for an in R["antecedent"] for it in items_of(an)})
    # Temalar kac ayarda var? (sensitivity_rules.csv, Serious)
    SR = d["SR"][d["SR"]["target"] == SER]
    variants = list(f["SS"].index)

    def in_variants(item):
        return sum(SR[SR["variant"] == v]["antecedent"].map(lambda a: item in items_of(a)).any() for v in variants)
    f["theme_counts"] = {k: in_variants(k) for k in ["Light_conditions=Darkness - no lighting",
                                                      "Number_of_vehicles_involved=1", "Time_period=Night (00-06)"]}
    f["n_variants"] = len(variants)
    # Metindeki iddialarin veriyle tutarliligi (yanlis bir cumle uretilmesin)
    assert f["N"] == round(float((R["count_XT"] / R["support"]).iloc[0])), "N mismatch"
    assert f["nS"] > 0 and f["nF"] > 0
    assert set(items_of(f["top"]["antecedent"])) == set(items_of(f["topprod"]["antecedent"])) | {"Sex_of_driver=Male"}, \
        "top rule is no longer 'top productive rule + Male'; update the text"
    assert not f["top"]["productive"]
    assert "Light_conditions" not in f["tree_feats"] and "Types_of_Junction" not in f["tree_feats"], "tree text outdated"
    assert all(r.startswith("Number_of_vehicles_involved") for r in d["tree_leaves"]["rule"]), "root split changed"
    assert not R["antecedent"].str.contains("Darkness - lights lit", regex=False).any()
    assert not d["F"].empty
    return f


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------
def build_html(d: dict, f: dict) -> str:
    R, F, T, out = d["R"], d["F"], d["T"], d["out"]
    a, acc, SS, SF, X, perm = f["a"], f["acc"], f["SS"], f["SF"], f["X"], f["perm"]
    tp, top, g, w = f["topprod"], f["top"], f["cf_g"], f["cf_r"]
    dark = find_rule(R, "Light_conditions=Darkness - no lighting")
    one = find_rule(R, "Number_of_vehicles_involved=1")
    one_nj = find_rule(R, "Types_of_Junction=No junction", "Number_of_vehicles_involved=1")
    night = find_rule(R, "Time_period=Night (00-06)")
    night_nj = find_rule(R, "Types_of_Junction=No junction", "Time_period=Night (00-06)")
    u18 = find_rule(R, "Age_band_of_driver=Under 18")
    wet = find_rule(R, "Road_surface_conditions=Wet or damp", "Weather_conditions=Normal")
    fr = F.iloc[0]
    fs, fr_g, fr_r = SF.loc["improvement_scaled"], f["cf_fat_scaled_g"], f["cf_fat_scaled_r"]
    pb, pr, pn = perm.loc["baseline"], perm.loc["raw_p_no_bh"], perm.loc["no_significance_filter"]
    xb, xn = X.loc["baseline rules"], X.loc["no_significance_filter"]
    shares = SS["cf_share_val_lift_gt1"].dropna()
    figs = out / "figures"
    H = []

    # --- Hero + ozet ---
    H.append(f"""
<header class="hero">
  <p class="eyebrow">DS 581 · Road Traffic Accident Severity · Birliktelik kuralları</p>
  <h1>Hangi koşullar ciddi kaza riskini artırıyor?</h1>
  <p class="lead">Association rules bölümünde ne yaptık, neden yaptık ve ne bulduk: sunum için adım adım anlatım.
  Tüm rakamlar <code>{esc(d['run'])}</code> çıktılarından otomatik alındı.</p>
</header>

<div class="stats">
  <div class="stat"><div class="v">{f['n_rules']}</div><div class="l">Serious kuralı (development seti)</div></div>
  <div class="stat"><div class="v">{len(f['strong'])}</div><div class="l">güçlü kanıtlı kural (her koşulu katkılı + 5 tekrarın ≥4'ünde yeniden bulundu)</div></div>
  <div class="stat"><div class="v">{pct(g['share_val_lift_gt1'])}</div><div class="l">kuralların görülmemiş veride de riski artırma oranı</div></div>
  <div class="stat"><div class="v">{num(pb['mean'], 0)} / {num(pn['mean'], 0)}</div><div class="l">rastgele hedefte sahte kural: filtreli / filtresiz</div></div>
</div>

<div class="callout info">
  <h3>30 saniyelik özet</h3>
  <ul>
    <li>Ciddi kaza riskini en tutarlı artıran koşullar: <b>aydınlatmasız karanlık</b>, <b>tek araçlı kaza</b>,
      <b>kavşak olmayan yer</b>, <b>gece 00–06</b> ve <b>18 yaş altı sürücü</b>.</li>
    <li>En güçlü güvenilir kural: <b>{esc(rule_tr_plain(tp['antecedent']))}</b> → ciddi kaza oranı {pct(tp['confidence'], 1)}
      (genel ortalama {pct(f['pS'], 1)}), yani <b>{num(tp['lift'])} kat</b>. Tekrar: {int(tp['folds_found'])}/5.</li>
    <li>Kurallar görülmemiş veride biraz zayıflıyor (medyan lift {num(g['median_disc_lift'])} → {num(g['median_val_lift'])}) ama
      yönünü koruyan kural oranı {pct(g['share_val_lift_gt1'])}.</li>
    <li>İstatistiksel filtre (Fisher + BH) şart: hedef rastgele karıştırılınca filtresiz yöntem ortalama
      {num(pn['mean'], 1)} sahte kural buluyor, bizim ayarımız {num(pb['mean'], 1)}.</li>
    <li>Ölümlü (Fatal) kazalar için veri çok az ({f['nF']} satır ≈ {f['fatal_acc']} kaza): tek kural var; filtre
      gevşetilince çıkan {int(fs['dev_rules'])} kuraldan görülmemiş veride riski artıranların oranı sadece {pct(fr_g['share_val_lift_gt1'])}.</li>
    <li>Veri notu: bir satır bir kaza değil (kaza başına ≈{num(acc['rows_per_accident'], 1)} satır); testleri bunu hesaba
      katarak yaptık, ekibin de bilmesi gerekiyor.</li>
  </ul>
</div>

<nav class="toc"><b>İçindekiler</b><ol>
  <li><a href="#soru">Soru ve veri</a></li><li><a href="#olculer">Ölçüler: support, confidence, lift</a></li>
  <li><a href="#yontem">Yöntem adım adım</a></li><li><a href="#ekledik">Bu çalışmada eklediklerimiz</a></li>
  <li><a href="#serious">Sonuç: ciddi kaza kuralları</a></li><li><a href="#tekrar">Kurallar tekrar ediyor mu?</a></li>
  <li><a href="#coklu">Çoklu test: sahte kural deneyi</a></li><li><a href="#fatal">Ölümlü kazalar</a></li>
  <li><a href="#duyarlilik">Parametre duyarlılığı</a></li><li><a href="#agac">Karar ağacı ile karşılaştırma</a></li>
  <li><a href="#veri">Veri seti notu (ekip için)</a></li><li><a href="#sinir">Sınırlamalar</a></li>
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
  <div class="card"><b>Veri</b><ul>
    <li>Addis Ababa trafik kazaları, {n_(f['N_all'])} satır</li>
    <li>Ekip 80/20 ayırdı: <b>development {n_(f['N'])}</b>, holdout {n_(f['N_hold'])}</li>
    <li>{f['n_feats']} özellik → {f['n_items']} item (Missing / Rare değerler kurala girmez)</li></ul></div>
  <div class="card"><b>Hedefler (development)</b><ul>
    <li>Serious (ciddi + ölümlü): {n_(f['nS'])} satır, {pct(f['pS'], 1)}</li>
    <li>Fatal (sadece ölümlü): {n_(f['nF'])} satır, {pct(f['pF'], 1)}</li>
    <li>İkisi de nadir; bu yüzden özel eşik (MMS) gerekiyor</li></ul></div>
</div>
<div class="callout warn"><b>Neden sadece development seti?</b> Holdout, ekibin final model testi için ayrıldı.
Kural ararken holdout'a bakarsak "test verisini görmüş" oluruz. Holdout satırları sadece split'in doğru
yüklendiğini kontrol etmek için okundu, sonra atıldı.</div>
""")

    # --- 2. Olculer ---
    H.append(f"""
<h2 id="olculer">2. Ölçüler: support, confidence, lift</h2>
<p>En güçlü güvenilir kuralımız üzerinden: <b>{esc(rule_tr_plain(tp['antecedent']))}</b>.
Bu koşullar development setinde <b>{n_(tp['count_X'])} satırda</b> (≈{n_(tp['accidents_X'])} kaza) görülüyor; bunların
<b>{n_(tp['count_XT'])}</b> tanesi ciddi.</p>
<div class="formula">support    = {n_(tp['count_XT'])} / {n_(f['N'])} = {pct(tp['support'], 2)}   → kural verinin ne kadarında görülüyor</div>
<div class="formula">confidence = {n_(tp['count_XT'])} / {n_(tp['count_X'])} = {pct(tp['confidence'], 1)}   → X varken ciddi kaza oranı</div>
<div class="formula">lift       = {pct(tp['confidence'], 1)} / {pct(f['pS'], 1)} = {num(tp['lift'])}   → genel orana göre kaç kat</div>
<p><b>Lift en önemli ölçü:</b> 1 ise ilişki yok, {num(tp['lift'])} ise bu koşullarda ciddi kaza olasılığı ortalamanın
{num(tp['lift'])} katı. Hedef nadir olduğu için confidence hep düşük kalır; bu yüzden asıl filtre lift.</p>
<p><b>Fisher exact testi:</b> "Bu kadar yüksek oran tesadüfen çıkabilir mi?" sorusunun p-değeri. Binlerce kural test
edildiği için <b>Benjamini–Hochberg (BH)</b> düzeltmesi uygulanır.</p>
""")

    # --- 3. Yontem ---
    H.append(f"""
<h2 id="yontem">3. Yöntem adım adım</h2>
<div class="steps">
  <div class="step"><b>Apriori ile sık kombinasyonları bul</b> Seviye seviye ilerler (1'li, 2'li, 3'lü koşul).
    Nadir bir kombinasyonun üst kümeleri hiç denenmez.
    <div class="why">Neden: 151 item'dan binlerce kombinasyon çıkar; Apriori bunları hızlı ve eksiksiz tarar. Kendi
    yazdığımız Apriori, kaba kuvvet sayımla birebir aynı sonucu veriyor (otomatik kontrol).</div></div>
  <div class="step"><b>Multiple Minimum Support (MMS)</b> Her item'a kendi eşiği:
    <code>MIS(item) = max({a['mis_beta']} × support, {a['mis_floor']})</code>; bir kombinasyonun eşiği içindeki en küçük eşik.
    <div class="why">Neden: Tek bir eşik (örn. %1) nadir hedefleri öldürür. Ölümlü kaza oranı yalnızca {pct(f['pF'], 1)};
    tek eşik %1 ile hiç Fatal kuralı çıkmıyor.</div></div>
  <div class="step"><b>Filtreler</b> lift ≥ {num(a['min_lift'], 1)} · koşul en az {a['min_antecedent_count']} satırda ·
    improvement ≥ {num(a['min_improvement'])} · Fisher + BH ile anlamlı.
    <div class="why">Neden: lift zayıf ilişkileri, n ≥ 30 küçük örneklemdeki %100'lük "şans" kuralları, improvement
    gereksiz uzun kuralları, BH tesadüfen iyi görünen kuralları eler.</div></div>
  <div class="step"><b>Productive testi (yeni)</b> Kuraldaki <i>her</i> koşul, o koşul çıkarılınca kalan kurala göre
    riski gerçekten artırıyor mu? (Webb, 2007)
    <div class="why">Neden: Listenin 1 numarası "{esc(rule_tr_plain(top['antecedent']))}" kuralı; ama "sürücü erkek"
    eklemek anlamlı bir şey katmıyor (p = {num(top['productive_p_max'])}): bu gruptaki {n_(tp['count_X'])} satırdan
    {n_(top['count_X'])} tanesinde sürücü zaten erkek. Bu test böyle "bedavaya binen" koşulları işaretler.</div></div>
</div>
""")

    # --- 4. Ekledik ---
    H.append(f"""
<h2 id="ekledik">4. Bu çalışmada eklediklerimiz ve nedenleri</h2>
<p>Temel Apriori kodu projede zaten vardı. Bu çalışma onu <b>güvenilirlik açısından sınadı</b>:</p>
{table(["Ne yaptık", "Neden"], [
        ["Sadece development seti", "Holdout'u final testi için temiz tutmak"],
        ["Kaza gruplaması", f"Satırlar kaza değil (≈{num(acc['rows_per_accident'], 1)} satır/kaza); aynı kaza hem kuralı bulan hem test eden tarafta olmasın"],
        ["Çapraz tekrar (5 fold)", "Kurallar gerçek mi, bu veriye özgü tesadüf mü? Görülmemiş veride ölçmek"],
        ["Productive testi", "Gereksiz koşul içeren kuralları işaretlemek"],
        [f"Duyarlılık ({len(SS)} ayar)", "Sonuçlar seçtiğimiz eşiklere ne kadar bağlı?"],
        ["Sahte kural deneyi (permütasyon)", "Çoklu test filtresinin gerçekten işe yaradığını göstermek"],
        ["Karar ağacı ile karşılaştırma", "İki yöntem aynı riskli grupları buluyor mu?"],
        ["10 otomatik kontrol", "Apriori, istatistikler, holdout koruması ve veri işleme doğru mu?"],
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
"Tekrar" ve "görülmemiş veride lift" bölüm 6'daki çapraz tekrardan geliyor.</p>
<figure><div class="frame">{img(figs / 'top_rules_target_Serious.png', 'En yüksek lift değerli kurallar')}</div>
<figcaption>En yüksek lift'li 15 kural. Kesikli çizgi lift = 1 (ilişki yok).</figcaption></figure>

<h3>Ana temalar</h3>
<div class="card"><ul>
  <li><b>Aydınlatmasız karanlık:</b> tek başına lift {num(dark['lift'])} ({n_(dark['count_X'])} satır), hava normal iken
    {num(tp['lift'])}. Lambaların yandığı karanlık ise Serious kuralları arasında yok (ama Fatal kuralında var, bölüm 8).</li>
  <li><b>Tek araçlı kaza:</b> lift {num(one['lift'])}, {n_(one['count_X'])} satırla en geniş kapsamlı kural; kavşak
    olmayan yerde {num(one_nj['lift'])}.</li>
  <li><b>Gece 00–06:</b> lift {num(night['lift'])}; kavşak olmayan yerde {num(night_nj['lift'])}.</li>
  <li><b>18 yaş altı sürücü:</b> lift {num(u18['lift'])}, tekrar {int(u18['folds_found'])}/5.</li>
  <li><b>Zayıf olanlar:</b> ıslak yol + normal hava (lift {num(wet['lift'])}) görülmemiş veride
    {num(wet['heldout_lift_min'])}–{num(wet['heldout_lift_max'])} arasında, sınırda. "Sola sürme" içeren kurallar
    productive değil ve az tekrarlıyor: muhtemelen tesadüf.</li>
</ul></div>
""")

    # --- 6. Tekrar ---
    H.append(f"""
<h2 id="tekrar">6. Kurallar tekrar ediyor mu? (çapraz tekrar)</h2>
<p><b>Nasıl:</b> Development seti 5 parçaya (fold) bölündü. Her seferinde kurallar 4 parçada arandı, 5. parçada
ölçüldü; bu parça kural aranırken hiç kullanılmadı. Aynı kazanın tüm satırları hep aynı parçada tutuldu.</p>
<p><b>Neden:</b> Kuralları lift'i yüksek olanlardan seçiyoruz. Bu seçim, şans eseri yüksek çıkanları da içerir
("winner's curse"). Görülmemiş veride ölçmek bunu ortaya çıkarır.</p>
<div class="stats">
  <div class="stat"><div class="v">{pct(g['share_val_lift_gt1'])}</div><div class="l">görülmemiş parçada da lift &gt; 1 ({int(g['rule_fold_pairs'])} kural×parça)</div></div>
  <div class="stat"><div class="v">{num(g['median_disc_lift'])} → {num(g['median_val_lift'])}</div><div class="l">medyan lift: bulunduğu veri → görülmemiş veri</div></div>
  <div class="stat"><div class="v">{pct(g['share_val_raw_p05'])}</div><div class="l">görülmemiş parçada tek başına anlamlı (p &lt; 0,05)</div></div>
</div>
<p>Yorum: Kuralların büyük çoğunluğu yönünü koruyor ama medyan lift yaklaşık {pct(1 - g['median_val_lift'] / g['median_disc_lift'])}
düşüyor. Görülmemiş parça ~{n_(g['validation_target_rows_per_fold'])}
ciddi kaza içerdiği için küçük kurallar orada tek başına anlamlı çıkamıyor; bu yüzden "lift &gt; 1" yön kontrolü,
"p &lt; 0,05" katı kontrol olarak okunmalı. Ekibin satır bazlı fold'larıyla sonuç benzer: {pct(w['share_val_lift_gt1'])} ve
{num(w['median_disc_lift'])} → {num(w['median_val_lift'])}.</p>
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
Bizim ayarımız rastgele veride ortalama {num(pb['mean'], 1)} kural buluyor. Filtresiz yöntemin <i>fazladan</i> bulduğu kurallar görülmemiş veride de kötü: lift &gt; 1 oranı
{pct(xn['share_val_lift_gt1'])} (bizim kurallar {pct(xb['share_val_lift_gt1'])}), anlamlı olma oranı
{pct(xn['share_val_raw_p05'])} (bizim kurallar {pct(xb['share_val_raw_p05'])}).</div>
""")

    # --- 8. Fatal ---
    H.append(f"""
<h2 id="fatal">8. Ölümlü (Fatal) kazalar</h2>
<p>Development setinde sadece <b>{f['nF']} ölümlü satır</b> var (≈{f['fatal_acc']} kaza). Bulunan tek kural:</p>
{table(["Koşullar", "Satır (kaza)", "Ölümlü oranı", "Lift", "Tekrar"], [[
        rule_tr(fr['antecedent']), f"{n_(fr['count_X'])} ({n_(fr['accidents_X'])})", pct(fr['confidence'], 1),
        num(fr['lift']), f"{int(fr['folds_found'])}/5"]], num_cols=(1, 2, 3, 4))}
<p>Bu koşullarda ölümlü kaza oranı genel oranın {num(fr['lift'])} katı. Ama mutlak oran hâlâ düşük ({pct(fr['confidence'], 1)}).</p>
<div class="card"><b>Neden sadece bir kural? İki bulgu:</b><ul>
  <li><b>MMS burada tek eşik gibi çalışıyor:</b> config'te Fatal için elle {num(a['mis_overrides'].get(FAT), 3)} eşiği verilmiş;
    bu yüzden her Fatal kombinasyonunun eşiği {num(a['mis_overrides'].get(FAT), 3)}. Tek eşik {num(a['mis_overrides'].get(FAT), 3)} ile
    sonuç aynı ({int(SF.loc['single_minsup_0.002', 'dev_rules'])} kural), elle eşik olmadan {int(SF.loc['no_manual_mis', 'dev_rules'])},
    tek eşik %1 ile {int(SF.loc['single_minsup_0.01', 'dev_rules'])}.</li>
  <li><b>Asıl kısıt improvement filtresi:</b> "uzun kural kısasından en az {num(a['min_improvement'])} daha yüksek
    confidence'a sahip olmalı" kuralı mutlak bir fark. Serious için bu {num(f['imp_lift_S'])} lift birimi, ama
    taban oranı {pct(f['pF'], 1)} olan Fatal için {num(f['imp_lift_F'])} lift birimi: çok katı.</li>
</ul></div>
<div class="callout warn"><b>Filtreyi Fatal'ın oranına göre ölçekleyince</b> {int(fs['dev_rules'])} kural çıkıyor. Ama görülmemiş
veride riski artıranların oranı sadece {pct(fr_g['share_val_lift_gt1'])}, anlamlı olanların {pct(fr_g['share_val_raw_p05'])}
(Serious kurallarında bu oranlar {pct(g['share_val_lift_gt1'])} ve {pct(g['share_val_raw_p05'])}). Her görülmemiş parçada ~{n_(fr_g['validation_target_rows_per_fold'])} ölümlü
satır var; bu kadar az veriyle güvenilir çok kural çıkarmak mümkün değil. Not: satır bazlı fold'larla aynı oran
{pct(fr_r['share_val_lift_gt1'])} çıkıyordu: ölümlü kaza sayısı çok az olduğu için, aynı kazanın satırları hem kuralı
bulan hem test eden tarafa düşünce sonuç belirgin biçimde iyimser görünüyor.</div>
""")

    # --- 9. Duyarlilik ---
    def sc(v, col="dev_rules"):
        return int(SS.loc[v, col])
    H.append(f"""
<h2 id="duyarlilik">9. Parametre duyarlılığı ({len(SS)} ayar)</h2>
<p>Her satırda tek bir ayar değiştirildi; hem kural sayısı hem de görülmemiş veride tutma oranı ölçüldü.</p>
<div class="card"><ul>
  <li><b>MMS beta kural sayısını çok etkiliyor:</b> beta 0,05 → {sc('mis_beta_0.05')} kural, 0,1 (bizim) → {sc('baseline')},
    0,2 → {sc('mis_beta_0.2')}. Tek eşik %1 → {sc('single_minsup_0.01')}, tek eşik %0,3 → {sc('single_minsup_0.003')} kural.</li>
  <li><b>Kural uzunluğu:</b> en fazla 2 koşul → {sc('max_len_2')}, 3 (bizim) → {sc('baseline')}, 4 → {sc('max_len_4')}:
    4. koşula izin vermek sadece {sc('max_len_4') - sc('baseline')} kural ekliyor.</li>
  <li><b>Karanlık türlerini birleştirmek</b> {sc('darkness_merged')} kural veriyor ve "aydınlatma yok" ayrımını kaybettiriyor;
    oysa en güçlü kurallar tam bu ayrıma dayanıyor.</li>
  <li><b>Sadece productive kurallar</b> istenirse {sc('productive_only')} kural kalıyor.</li>
  <li><b>Ana mesaj sağlam:</b> ayarlar değişse de görülmemiş veride lift &gt; 1 oranı {pct(shares.min())}–{pct(shares.max())}
    aralığında. Temalar {f['n_variants']} ayarın kaçında listede: aydınlatmasız karanlık
    {f['theme_counts']['Light_conditions=Darkness - no lighting']}, tek araç {f['theme_counts']['Number_of_vehicles_involved=1']},
    gece 00–06 {f['theme_counts']['Time_period=Night (00-06)']}.</li>
</ul></div>
<figure><div class="frame">{img(figs / 'sensitivity_target_Serious.png', 'Serious için parametre duyarlılığı')}</div>
<figcaption>Sol: development setinde kural sayısı. Orta ve sağ: görülmemiş veride tutma oranları (n = kural×parça sayısı).</figcaption></figure>
<details><summary>Fatal için duyarlılık grafiği</summary>
<figure><div class="frame">{img(figs / 'sensitivity_severity_original_Fatal_injury.png', 'Fatal için parametre duyarlılığı')}</div>
<figcaption>Fatal'da beta ve floor ayarları sonucu değiştirmiyor (eşik her zaman elle verilen değer).</figcaption></figure></details>
""")

    # --- 10. Agac ---
    trows = []
    match_tr = {"exact": "birebir", "'=' part only": "sadece '=' kısmı", "not comparable": "karşılaştırılamaz"}
    for r in T.itertuples(index=False):
        status = ("<span class='badge b-good'>kural olarak var</span>" if r.in_association_rules
                  else "<span class='badge b-muted'>yok</span>")
        why = "" if r.in_association_rules else reason_tr(r.reason_if_not)   # reason_tr zaten HTML-guvenli
        trows.append([f"<span class='mono'>{esc(r.leaf_rule)}</span>", n_(r.leaf_n), pct(r.leaf_serious_rate),
                      esc(match_tr.get(r.match_type, r.match_type)), status, why])
    u18one = T.sort_values("leaf_serious_rate", ascending=False).iloc[0]
    H.append(f"""
<h2 id="agac">10. Karar ağacı ile karşılaştırma</h2>
<p>Azra'nın final ağacının ({esc(f['tree'])}) "ciddi" tahmin eden yaprakları aynı development satırlarında
association kuralı olarak arandı.</p>
{table(["Ağaç yaprağı", "Satır", "Ciddi oranı", "Eşleşme", "Kurallarda", "Neden yok"], trows, num_cols=(1, 2))}
<div class="card"><ul>
  <li>Ağacın ilk bölmesi olan <b>tek araç</b> association kurallarında da var: iki yöntem aynı ana faktörü buluyor.</li>
  <li>Ağacın en riskli yaprağı (<b>tek araç + 18 yaş altı</b>, {n_(u18one['leaf_n'])} satır, {pct(u18one['leaf_serious_rate'])} ciddi)
    kurallarda yok: MMS destek eşiğine takılıyor. Daha gevşek ayarlarda ({esc(u18one['found_in_variants'])}) bulunuyor.</li>
  <li>Kurallardaki <b>ışık (karanlık)</b> ve <b>kavşak</b> koşulları ağaçta hiç kullanılmıyor. Ağaç özellikleri:
    {esc(', '.join(f['tree_feats']))}.</li>
  <li><b>Neden farklı?</b> Ağaç tüm veriyi en iyi bölen soruları seçer (budanmış, {len(d['tree_leaves'])} yaprak);
    association rules ise küçük ama riskli alt grupları tek tek arar. İkisi birbirini tamamlıyor.</li>
</ul></div>
""")

    # --- 11. Veri notu ---
    H.append(f"""
<h2 id="veri">11. Veri seti notu (ekip için önemli)</h2>
<div class="callout warm">
<p><b>Bir satır bir kaza değil.</b> Ardışık satırlar aynı saat, gün, araç sayısı, kazazede sayısı, ışık, hava ve yol
durumunu paylaşıyorsa aynı kaza sayılabilir. Bu tür satır çiftlerinde kaza şiddeti de {pct(acc['severity_agreement_same_accident_pairs'], 1)} oranında aynı
(diğer komşu satırlarda {pct(acc['severity_agreement_other_adjacent_pairs'], 1)}).</p>
<ul>
  <li>Development setinde {n_(f['N'])} satır ≈ <b>{n_(acc['n_accident_groups'])} kaza</b> (kaza başına {num(acc['rows_per_accident'])} satır).</li>
  <li>Ekibin ortak split'i satır bazlı: development içindeki {n_(acc['same_accident_adjacent_pairs'])} aynı-kaza satır çiftinden
    {n_(acc['same_accident_pairs_across_shared_outer_folds'])} tanesi farklı fold'lara düşmüş.
    Aynı durum development / holdout ayrımı için de geçerli.</li>
  <li><b>Etkisi:</b> test sonuçları iyimser görünebilir. Association tarafında bunu kaza bazlı fold'larla çözdük
    (Fatal'da, ölçekli improvement ayarında fark büyüktü: {pct(fr_r['share_val_lift_gt1'])} yerine {pct(fr_g['share_val_lift_gt1'])}).</li>
  <li><b>Öneri:</b> İleride ortak split kaza bazlı yeniden yapılabilir; bu ekip kararı.</li>
</ul></div>
""")

    # --- 12. Sinirlamalar ---
    H.append(f"""
<h2 id="sinir">12. Sınırlamalar</h2>
<div class="card"><ul>
  <li><b>Nedensellik değil:</b> Kurallar birlikte görülmeyi gösterir. "Aydınlatmasız karanlık ciddi kazaya neden olur"
    diyemeyiz; olası açıklama (hız, görüş) ayrı bir soru.</li>
  <li><b>p-değerleri iyimser:</b> Fisher testi satırları bağımsız sayar; aynı kazanın satırları bağımsız değil. Bu
    yüzden tablolarda tahmini kaza sayısını da verdik.</li>
  <li><b>Fatal için veri az:</b> {f['nF']} satır; tek kural bile dikkatle yorumlanmalı.</li>
  <li><b>Kaza gruplaması bir tahmin:</b> veri setinde kaza kimliği yok; ardışık satırların ortak alanlarından çıkarıldı.</li>
  <li><b>Holdout'ta son kontrol yapılmadı:</b> ekip kararı bekleniyor (split sorunu çözüldükten sonra yapılması daha doğru).</li>
</ul></div>
""")

    # --- 13. Sunum ---
    H.append(f"""
<h2 id="sunum">13. Sunum akışı ve olası sorular</h2>
<h3>Önerilen akış (5–6 slayt)</h3>
<div class="steps">
  <div class="step"><b>Soru ve yaklaşım</b> Sepet benzetmesi, X → Serious, sadece development seti.</div>
  <div class="step"><b>Ölçüler</b> Tek örnek kural üzerinden support / confidence / lift (bölüm 2).</div>
  <div class="step"><b>Yöntem</b> Apriori + MMS + filtreler + productive testi; her birinin nedeni.</div>
  <div class="step"><b>Bulgular</b> Ana temalar ve lift grafiği; en güçlü kural {num(tp['lift'])} kat.</div>
  <div class="step"><b>Güvenilirlik</b> Çapraz tekrar ({pct(g['share_val_lift_gt1'])}) ve sahte kural deneyi ({num(pb['mean'], 0)} vs {num(pn['mean'], 0)}).</div>
  <div class="step"><b>Fatal, ağaç karşılaştırması ve veri notu</b> Az veri, iki yöntemin tamamlayıcılığı, satır ≠ kaza.</div>
</div>
<h3>Olası sorular</h3>
<details><summary>Neden tek bir minimum support yerine MMS kullandınız?</summary>
<p>Ciddi kaza {pct(f['pS'], 1)}, ölümlü kaza {pct(f['pF'], 1)}. Tek bir %1 eşiği ile Fatal için hiç kural çıkmıyor
({int(SF.loc['single_minsup_0.01', 'dev_rules'])}). MMS her item'a kendi sıklığına göre eşik verir. Not: Fatal'da elle verilen
eşik yüzünden MMS pratikte tek eşik {num(a['mis_overrides'].get(FAT), 3)} ile aynı çalışıyor.</p></details>
<details><summary>Lift {num(tp['lift'])} tam olarak ne demek?</summary>
<p>Bu koşullarda ciddi kaza oranı {pct(tp['confidence'], 1)}, genel oran {pct(f['pS'], 1)}; oran {num(tp['lift'])} kat.
Mutlak risk hâlâ {pct(tp['confidence'])} civarı; "bu koşullarda kazaların çoğu ciddi" demek değil.</p></details>
<details><summary>Neden holdout kullanmadınız?</summary>
<p>Holdout ekibin final model testi için ayrıldı. Kuralları development içinde 5 parçalı çapraz tekrarla test ettik;
holdout'u görmeden "görülmemiş veri" ölçümü yaptık.</p></details>
<details><summary>Kurallar tesadüf olabilir mi?</summary>
<p>Üç önlem: Fisher + BH düzeltmesi, çapraz tekrar ({pct(g['share_val_lift_gt1'])} yönünü koruyor), sahte kural deneyi
(rastgele hedefte bizim ayar {num(pb['mean'], 1)}, filtresiz {num(pn['mean'], 1)} kural).</p></details>
<details><summary>En yüksek lift'li kural neden "güçlü" değil?</summary>
<p>"{esc(rule_tr_plain(top['antecedent']))}" kuralındaki "sürücü erkek" koşulu anlamlı katkı yapmıyor (p = {num(top['productive_p_max'])}).
Asıl etki karanlık + normal hava'dan geliyor (lift {num(tp['lift'])}).</p></details>
<details><summary>Karar ağacı ile neden farklı sonuçlar?</summary>
<p>Ağaç bütün veriyi en iyi bölen birkaç soruyu seçiyor; association rules küçük riskli grupları tek tek arıyor.
Ortak nokta: tek araçlı kaza (ağacın ilk bölmesi). Kuralların bulduğu karanlık ve kavşak etkisi ağaçta yok.</p></details>
<details><summary>Ölümlü kazalar için neden bu kadar az kural?</summary>
<p>{f['nF']} satır (≈{f['fatal_acc']} kaza) çok az. Filtre gevşetilince {int(fs['dev_rules'])} kural çıkıyor ama görülmemiş veride
riski artıranların oranı sadece {pct(fr_g['share_val_lift_gt1'])}, anlamlı olanların {pct(fr_g['share_val_raw_p05'])}.</p></details>
""")

    # --- 14. Dosyalar ---
    H.append(f"""
<h2 id="dosyalar">14. Dosyalar ve çalıştırma</h2>
{table(["Dosya", "İçerik"], [
        ["<code>experiments/huseyin_association_rules.py</code>", "Deneyin kendisi (~4 dk)"],
        ["<code>experiments/huseyin_association_checks.py</code>", "10 otomatik doğrulama kontrolü"],
        ["<code>experiments/huseyin_association_explainer.py</code>", "Bu sayfayı ve kısa özeti üretir"],
        [f"<code>experiments/results/{esc(d['run'])}.md</code>", "Ayrıntılı İngilizce sonuç raporu (tüm tablolar)"],
        [f"<code>experiments/results/{esc(d['run'])}_summary_tr.md</code>", "Kısa Türkçe özet"],
        [f"<code>outputs/{esc(d['run'])}/</code>", "Tüm CSV'ler, grafikler ve ayarlar"],
    ])}
<div class="formula">python experiments/huseyin_association_rules.py &nbsp;&nbsp;# deney<br>
python experiments/huseyin_association_checks.py &nbsp;# kontroller<br>
python experiments/huseyin_association_explainer.py # bu sayfa</div>
<footer>Kaynaklar: Liu, Hsu &amp; Ma (1999) Multiple minimum supports · Webb (2007) Discovering significant patterns ·
Benjamini &amp; Hochberg (1995) · Bedane (2020) RTA Dataset, Mendeley Data. Sayfa
<code>huseyin_association_explainer.py</code> tarafından üretildi; rakamları elle değiştirmeyin.</footer>
""")
    body = "\n".join(H)
    return (f"<!doctype html>\n<html lang='tr'>\n<head>\n<meta charset='utf-8'>\n"
            f"<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
            f"<title>Birliktelik Kuralları Özeti</title>\n<style>{CSS}</style>\n</head>\n<body>\n<main>\n{body}\n"
            f"</main>\n</body>\n</html>\n")


# -----------------------------------------------------------------------------
# Kisa Turkce ozet
# -----------------------------------------------------------------------------
def build_summary(d: dict, f: dict) -> str:
    tp, g, w = f["topprod"], f["cf_g"], f["cf_r"]
    a, SS, SF, perm = f["a"], f["SS"], f["SF"], f["perm"]
    pb, pn = perm.loc["baseline"], perm.loc["no_significance_filter"]
    fs, fr_g = SF.loc["improvement_scaled"], f["cf_fat_scaled_g"]
    fr = d["F"].iloc[0]
    strong = f["strong"]
    L = [f"# Birliktelik kuralları: kısa özet ({d['run']})", "",
         f"Ayrıntılı anlatım: `experiments/results/{d['run']}_explainer.html` · Tüm tablolar: "
         f"`experiments/results/{d['run']}.md`. Bu dosya `huseyin_association_explainer.py` ile üretildi.", "",
         "## Ne yaptık?", "",
         f"- Ekibin ortak split'inin **sadece development setinde** ({n_(f['N'])} satır) `X → Serious` ve `X → Fatal` "
         "kuralları arandı; holdout kullanılmadı.",
         f"- Yöntem: kendi yazdığımız Apriori + multiple minimum support (MIS = max({a['mis_beta']} × support, "
         f"{a['mis_floor']})), lift ≥ {num(a['min_lift'], 1)}, koşul ≥ {a['min_antecedent_count']} satır, improvement ≥ "
         f"{num(a['min_improvement'])}, Fisher exact + Benjamini–Hochberg.",
         "- Eklenenler: productive testi (her koşul katkı yapıyor mu), kaza bazlı 5 parçalı çapraz tekrar, "
         f"{len(SS)} ayarlı duyarlılık analizi, sahte kural (permütasyon) deneyi, karar ağacı ile karşılaştırma, "
         "10 otomatik kontrol.", "",
         "## Ne bulduk?", "",
         f"- Serious için **{f['n_rules']} kural**. Productive: {f['n_prod']}; hem productive hem en az 4/5 tekrarda "
         f"yeniden bulunan: {len(strong)}.",
         f"- En güçlü güvenilir kural: **{rule_tr_plain(tp['antecedent'])}** → ciddi kaza oranı {pct(tp['confidence'], 1)} "
         f"(genel {pct(f['pS'], 1)}), lift {num(tp['lift'])}, {n_(tp['count_X'])} satır ≈ {n_(tp['accidents_X'])} kaza.",
         "- Tutarlı risk faktörleri: aydınlatmasız karanlık, tek araçlı kaza, kavşak olmayan yer, gece 00–06, "
         "18 yaş altı sürücü.",
         f"- Görülmemiş veride riski artırmaya devam eden kural oranı {pct(g['share_val_lift_gt1'])}; medyan lift "
         f"{num(g['median_disc_lift'])} → {num(g['median_val_lift'])} (seçim etkisi).",
         f"- Çoklu test: hedef rastgele karıştırılınca filtresiz yöntem ortalama {num(pn['mean'], 1)} sahte kural buluyor, "
         f"bizim ayarımız {num(pb['mean'], 1)}.",
         f"- Fatal: tek kural (**{rule_tr_plain(fr['antecedent'])}**, lift {num(fr['lift'])}). Filtre gevşetilince "
         f"{int(fs['dev_rules'])} kural çıkıyor ama görülmemiş veride riski artıranların oranı sadece "
         f"{pct(fr_g['share_val_lift_gt1'])}, anlamlı olanların {pct(fr_g['share_val_raw_p05'])}; veri çok az ({f['nF']} satır ≈ {f['fatal_acc']} kaza).",
         "- Karar ağacı ile ortak nokta tek araçlı kaza; ağacın en riskli yaprağı (tek araç + 18 yaş altı) MMS eşiğine "
         "takılıyor, kuralların bulduğu karanlık / kavşak etkisi ağaçta yok. İki yöntem birbirini tamamlıyor.", "",
         "## Dikkat", "",
         f"- Bir satır bir kaza değil (kaza başına ≈{num(f['acc']['rows_per_accident'], 1)} satır). Çapraz tekrar bunu "
         "hesaba katıyor; ekibin ortak split'i ise satır bazlı. Bu, ileride ekipçe ele alınmalı.",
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
