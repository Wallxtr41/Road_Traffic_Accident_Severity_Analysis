"""huseyin_tree_v2.py - Karar agaci model secimi split v2'de: satir bazli ve kaza bazli
=====================================================================================
Azra'nin secim yontemi (experiments/azra_final_selection.py: ayni aday izgarasi, ROC-AUC, 1-SE kurali) ve Ece'nin
fold ici onislemesi (experiments/ece_evaluation.py: FoldPreprocessor) DEGISTIRILMEDEN kullanilir. Farklar:
  * Split v2 (outputs/ece_shared_split_v2/splits.csv, experiments/accident_split_v2.load_plan ile dogrulanir):
    kaza bazli; bir kazanin butun satirlari ayni partition'da ve ayni fold'da. SADECE development kullanilir.
    Holdout satirlari sadece split dogrulamasi icin okunur, hicbir egitime / olcume girmez.
  * Uc kol:
      - row      : her satir (arac/surucu) bir ornek; hedef = satirin siddeti (Serious+Fatal vs Slight).
      - accident : her kaza bir ornek; hedef = kazanin en az bir satiri Serious/Fatal.
        Ozellikler: kaza anahtarindan gelen sutunlar (Time_period, Day_of_week, Number_of_vehicles_involved,
        Light_conditions, Weather_conditions, Road_surface_conditions) kazanin butun satirlarinda ayni oldugu icin
        oldugu gibi; diger sutunlar her deger icin "kazanin en az bir satirinda bu deger var mi" 0/1 sutunu
        (association rules'taki kaza tanimiyla ayni). Deger listesi sadece egitim satirlarindan ogrenilir.
      - accident_nomiss : accident ile ayni, "Missing" degerlerinin 0/1 sutunlari olmadan (duyarlilik kolu).
  * Her kol HER IKI birimde de olculur, boylece karsilastirilabilir:
      - row kolu kaza duzeyinde: kazanin skoru = satirlarinin en yuksek P(Serious)'u ("bir satir bile riskli").
      - accident kolu satir duzeyinde: kazanin skoru butun satirlarina verilir.
    Secim her kolun kendi biriminde (row: satir ROC-AUC, accident: kaza ROC-AUC) yapilir.
  * CV: split v2'nin 10 inner fold'u (kaza bazli, siddete gore katmanli). Onisleme her fold'da sadece egitim
    satirlarindan ogrenilir.
  * Ek metrik ("ayni yanlis alarmda"): yanlis alarm orani (FPR) %10 / %20 / %30 iken yakalanan ciddi oran (TPR).

Calistirma (proje klasorunden):
    python experiments/huseyin_tree_v2.py                 # uc kol (row, accident, accident_nomiss)
    python experiments/huseyin_tree_v2.py --arms row      # tek kol
Ciktilar:
    outputs/huseyin_tree_v2/<kol>/   -> cv_scores.csv, cv_summary.csv, selection.json, oof_predictions.csv,
                                        rules_<aday>.csv, importance_<aday>.csv
    outputs/huseyin_tree_v2/comparison.csv, paired_comparison.csv, experiment_config.json
    experiments/results/huseyin_tree_v2.md
    experiments/huseyin_tree_v2_candidates.json   (her kolun secilen adayi; Azra'nin dosyasina dokunulmaz)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import accident_split_v2 as S  # noqa: E402
import ece_evaluation as E  # noqa: E402
from azra_final_selection import candidate_grid, one_se_choice  # noqa: E402
from src.classification import _rules_on_original, compute_metrics, model_features, resample  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.trees import make_model  # noqa: E402

SPLIT = ROOT / "outputs" / "ece_shared_split_v2" / "splits.csv"
SPLIT_SHA256_LF = "8b10d20287de6290da1db8e672bbee4e7c09b150a32b571523f080fe60773c33"   # huseyin_association_rules ile ayni
OUT = ROOT / "outputs" / "huseyin_tree_v2"
RESULTS = ROOT / "experiments" / "results"
CAND_JSON = ROOT / "experiments" / "huseyin_tree_v2_candidates.json"
CLASSES = np.array(["Slight", "Serious"])
# Onislenmis veride kaza anahtarindan gelen sutunlar (Time -> Time_period). Number_of_casualties anahtarda ama
# "outcome-like" oldugu icin onislemede atiliyor.
ACCIDENT_LEVEL = ["Time_period", "Day_of_week", "Number_of_vehicles_involved", "Light_conditions",
                  "Weather_conditions", "Road_surface_conditions"]
FPR_POINTS = (0.10, 0.20, 0.30)
# accident_nomiss: accident kolunun duyarlilik hali; "kazada bir surucunun yasi Missing" gibi gostergeler olmadan
ARMS = ("row", "accident", "accident_nomiss")
UNIT_TR = {"row": "satır", "accident": "kaza", "accident_nomiss": "kaza"}
ARM_TR = {"row": "satır bazlı", "accident": "kaza bazlı", "accident_nomiss": "kaza bazlı, Missing göstergeleri olmadan"}


def unit_of(arm: str) -> str:
    return "row" if arm == "row" else "accident"


def sha256_lf(path) -> str:
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def load_development(settings):
    raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"]).reset_index(drop=True)
    if sha256_lf(SPLIT) != SPLIT_SHA256_LF:
        raise ValueError("Split v2 dosyasi degismis (SHA-256 tutmuyor).")
    plan = S.load_plan(SPLIT, raw, settings)
    dev = plan[plan.partition == "development"].reset_index(drop=True)
    if not (np.diff(dev.row_id) > 0).all():
        raise ValueError("Development satirlari ham sirada degil.")
    # bir kazanin satirlari ardisik ve tek fold'da
    if (dev.groupby("accident_id").inner_fold.nunique() > 1).any():
        raise ValueError("Bir kaza iki inner fold'a yayilmis.")
    if not (np.diff(dev.accident_id) >= 0).all():
        raise ValueError("Kaza satirlari ardisik degil.")
    return raw, dev


def accident_target(y_rows: np.ndarray, acc: np.ndarray) -> pd.Series:
    """Satir hedefi -> kaza hedefi: en az bir satir Serious ise Serious."""
    s = pd.Series(y_rows == "Serious").groupby(acc, sort=True).any()
    return s.map({True: "Serious", False: "Slight"})


class AccidentFeatures:
    """Onislenmis satirlar -> kaza basina bir satir. Kaza duzeyi sutunlar oldugu gibi; digerleri
    "kazanin en az bir satirinda deger v var mi" ("1"/"0"). Deger listesi fit'te (egitim satirlari) ogrenilir.
    drop_missing=True: "Missing" gostergeleri (or. "Age_band_of_driver=Missing") uretilmez (duyarlilik kolu)."""

    def __init__(self, drop_missing: bool = False, missing_label: str = "Missing"):
        self.drop_missing, self.missing_label = drop_missing, missing_label

    def fit(self, X: pd.DataFrame):
        self.level_ = [c for c in ACCIDENT_LEVEL if c in X]
        self.vary_ = [c for c in X if c not in self.level_]
        self.values_ = {c: [v for v in sorted(X[c].unique()) if not (self.drop_missing and v == self.missing_label)]
                        for c in self.vary_}
        return self

    def transform(self, X: pd.DataFrame, acc: np.ndarray) -> pd.DataFrame:
        acc = np.asarray(acc)
        first = pd.Series(acc).duplicated().to_numpy() == False  # noqa: E712  (her kazanin ilk satiri)
        const = X[self.level_].groupby(acc, sort=True).nunique()
        if (const > 1).any().any():
            bad = const.columns[(const > 1).any()].tolist()
            raise ValueError(f"Kaza duzeyi sutun bir kazanin icinde degisiyor: {bad}")
        out = {c: X.loc[first, c].to_numpy() for c in self.level_}
        for c in self.vary_:
            col = X[c].to_numpy()
            for v in self.values_[c]:
                hit = pd.Series(col == v).groupby(acc, sort=True).any().to_numpy()
                out[f"{c}={v}"] = np.where(hit, "1", "0")
        return pd.DataFrame(out, index=np.unique(acc))


def fit_predict(Xtr, ytr, Xte, spec, settings):
    cfg = settings["CLASSIFICATION"]
    cols = model_features(spec, cfg, list(Xtr)) if spec.get("features") is not None else list(Xtr)
    method = cfg["imbalance_method"]
    Xfit, yfit = resample(Xtr[cols].reset_index(drop=True), pd.Series(np.asarray(ytr)), method,
                          cfg.get("sampling_ratio", 1.0), np.random.default_rng(settings["RANDOM_STATE"]))
    cw = cfg.get("class_weight", "balanced") if method == "class_weight" else None
    model = make_model(spec, class_weight=cw, random_state=settings["RANDOM_STATE"]).fit(Xfit, yfit)
    p = model.predict_proba(Xte[cols])
    return model, p[:, list(model.classes_).index("Serious")], cols


def recall_at_fpr(y_bin: np.ndarray, score: np.ndarray, fpr_target: float) -> float:
    """Yanlis alarm orani tam fpr_target iken yakalanan ciddi orani: ROC noktalari arasinda dogrusal ara deger.
    Agaclarin az sayida farkli skoru (yapragi) oldugu icin bu nokta, sinirdaki yapragin orneklerinin bir kismini
    rastgele isaretleyerek elde edilir (ROC'un konveks birlesimi). Esik bu fold'un etiketleriyle secildigi icin
    iyimser bir "ulasilabilir" degerdir; modelleri ayni yanlis alarm duzeyinde karsilastirmak icindir."""
    fpr, tpr, _ = roc_curve(y_bin, score)
    return float(np.interp(fpr_target, fpr, tpr))


def unit_metrics(y, score, settings, prefix):
    m = compute_metrics(np.asarray(y), np.column_stack([1 - score, score]), CLASSES, "Serious",
                        settings["CLASSIFICATION"]["decision_threshold"], True)
    yb = (np.asarray(y) == "Serious").astype(int)
    for f in FPR_POINTS:
        m[f"recall_at_fpr{int(f * 100)}"] = recall_at_fpr(yb, score, f)
    # en yuksek skorlu grup (en riskli yaprak): ROC'un (0,0)'dan sonraki ilk gercek noktasi
    fpr, tpr, _ = roc_curve(yb, score, drop_intermediate=False)
    m["top_group_fpr"], m["top_group_tpr"] = float(fpr[1]), float(tpr[1])
    m["n_distinct_scores"] = int(len(np.unique(score)))
    return {f"{prefix}_{k}": v for k, v in m.items()}


def both_units(arm, y_rows, acc_rows, score, settings):
    """score: row kolunda satir skorlari, accident kolunda kaza skorlari (kaza id sirasinda).
    Doner: satir ve kaza duzeyi metrikler."""
    acc_rows = np.asarray(acc_rows)
    y_acc = accident_target(np.asarray(y_rows), acc_rows)
    if unit_of(arm) == "row":
        s_rows = np.asarray(score)
        s_acc = pd.Series(s_rows).groupby(acc_rows, sort=True).max().to_numpy()
    else:
        s_acc = np.asarray(score)
        pos = np.searchsorted(y_acc.index.to_numpy(), acc_rows)
        s_rows = s_acc[pos]
    return {**unit_metrics(y_rows, s_rows, settings, "row"), **unit_metrics(y_acc.to_numpy(), s_acc, settings, "acc")}


# -----------------------------------------------------------------------------
# Capraz dogrulama ve secim
# -----------------------------------------------------------------------------
def cross_validate(arm, raw, dev, specs, settings):
    rows, oof = [], []
    folds = sorted(dev.inner_fold.unique())
    for fold in folds:
        t0 = time.time()
        tr, va = dev[dev.inner_fold != fold], dev[dev.inner_fold == fold]
        rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
        prep = E.FoldPreprocessor(settings).fit(rtr)            # sadece egitim satirlari
        Xtr, Xva = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
        ytr, yva = tr.target.to_numpy(), va.target.to_numpy()
        if unit_of(arm) == "accident":
            feat = AccidentFeatures(drop_missing=arm == "accident_nomiss").fit(Xtr)
            Xtr, Xva = feat.transform(Xtr, tr.accident_id), feat.transform(Xva, va.accident_id)
            ytr_fit = accident_target(ytr, tr.accident_id.to_numpy()).to_numpy()
        else:
            ytr_fit = ytr
        for name, spec in specs.items():
            model, score, _ = fit_predict(Xtr, ytr_fit, Xva, spec, settings)
            rows.append({"candidate": name, "fold": int(fold), "n_leaves": model.n_leaves, "depth": model.depth,
                         **both_units(arm, yva, va.accident_id.to_numpy(), score, settings)})
            ids = va.row_id.to_numpy() if unit_of(arm) == "row" else np.unique(va.accident_id)
            oof.append(pd.DataFrame({"candidate": name, "fold": int(fold), "id": ids, "p_serious": score}))
        print(f"[{arm}] fold {int(fold) + 1}/{len(folds)}: {len(specs)} aday, {time.time() - t0:.0f} s", flush=True)
    scores = pd.DataFrame(rows)
    metric_cols = [c for c in scores if c not in ("candidate", "fold")]
    summary = scores.groupby("candidate")[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return scores, summary, pd.concat(oof, ignore_index=True)


def full_dev_data(arm, raw, dev, settings):
    rdev = raw.iloc[dev.row_id]
    prep = E.FoldPreprocessor(settings).fit(rdev)
    X = prep.transform(rdev).reset_index(drop=True)
    y = dev.target.to_numpy()
    if unit_of(arm) == "accident":
        feat = AccidentFeatures(drop_missing=arm == "accident_nomiss").fit(X)
        X = feat.transform(X, dev.accident_id)
        y = accident_target(y, dev.accident_id.to_numpy()).to_numpy()
    return X, y


def readable_rule(rule: str) -> str:
    """Kaza kolunun 0/1 kosullarini okunur yapar: "A=v = 1" / "A=v != 0" -> "en az bir satirda A = v";
    "A=v = 0" / "A=v != 1" -> "hicbir satirda A = v degil"."""
    out = []
    for part in rule.split(" AND "):
        m = re.fullmatch(r"(.+?=.+?) (=|!=) ([01])", part)
        if m and "=" in m.group(1):
            has = (m.group(2) == "=") == (m.group(3) == "1")
            out.append(f"[en az bir satırda {m.group(1)}]" if has else f"[hiçbir satırda {m.group(1)} değil]")
        else:
            out.append(part)
    return " AND ".join(out)


def run_arm(arm, raw, dev, specs, meta, settings):
    out = OUT / arm
    out.mkdir(parents=True, exist_ok=True)
    scores, summary, oof = cross_validate(arm, raw, dev, specs, settings)
    k = dev.inner_fold.nunique()
    own = "row" if unit_of(arm) == "row" else "acc"
    key = f"{own}_roc_auc"
    # Karmasiklik, Azra'daki gibi: her aday development'in tamaminda bir kez egitilir -> yaprak sayisi
    X, y = full_dev_data(arm, raw, dev, settings)
    models = {}
    for name, spec in specs.items():
        models[name] = fit_predict(X, y, X, spec, settings)
    summary["n_leaves"] = [models[c][0].n_leaves for c in summary.index]
    summary["depth"] = [models[c][0].depth for c in summary.index]
    summary["family"] = [meta[c][0] for c in summary.index]
    best, final = one_se_choice(summary, key, k)
    threshold = summary.loc[best, f"{key}_mean"] - summary.loc[best, f"{key}_std"] / np.sqrt(k)
    families = {}
    for fam, g in summary.groupby("family", sort=False):
        inside = g[g[f"{key}_mean"] >= threshold]
        if len(inside):   # genel 1-SE bandi icinde, ailenin en az yaprakli adayi
            families[fam] = {"pick": inside["n_leaves"].idxmin(), "inside_global_band": True}
        else:             # bant disinda: ailenin en iyisi (bilgi icin)
            families[fam] = {"pick": g[f"{key}_mean"].idxmax(), "inside_global_band": False}
    model, _, cols = models[final]
    rules = _rules_on_original(model, X[cols].reset_index(drop=True), pd.Series(y), "Serious")
    rules["lift_vs_overall"] = rules["Serious_rate"] / (y == "Serious").mean()
    rules = rules.sort_values(["Serious_rate", "support_n"], ascending=False)
    if unit_of(arm) == "accident":
        rules["rule_readable"] = rules["rule"].map(readable_rule)
    imp = model.feature_importance().rename("importance")
    summary.sort_values(f"{key}_mean", ascending=False).round(5).to_csv(out / "cv_summary.csv")
    scores.round(5).to_csv(out / "cv_scores.csv", index=False)
    oof[oof.candidate == final].to_csv(out / "oof_predictions.csv", index=False)
    rules.round(4).to_csv(out / f"rules_{final}.csv", index=False)
    imp.round(4).to_csv(out / f"importance_{final}.csv")
    selection = {"arm": arm, "unit": UNIT_TR[arm], "selection_metric": key,
                 "rule": "1-SE: fewest leaves (tree fitted once on the full development set, as in Azra's selection) "
                         "among candidates whose mean CV metric is within one standard error (std/sqrt(k)) of the best",
                 "cv_folds": int(k), "best_by_metric": best, "one_se_threshold": float(threshold), "final": final,
                 "final_spec": specs[final], "families": families,
                 "full_dev": {"n_samples": len(y), "serious_rate": float((y == "Serious").mean()),
                              "n_leaves": model.n_leaves, "depth": model.depth}}
    (out / "selection.json").write_text(json.dumps(selection, indent=2, default=str), encoding="utf-8")
    return {"scores": scores, "summary": summary, "selection": selection, "rules": rules, "importance": imp}


PAIR_METRICS = ["acc_roc_auc", "row_roc_auc", "acc_recall_at_fpr30"]


def paired(res, a, b):
    """Ayni fold'larda b - a (secilen modeller): ortalama fark, standart hata, b'nin kazandigi fold sayisi."""
    def final_scores(arm):
        sc = res[arm]["scores"]
        return sc[sc.candidate == res[arm]["selection"]["final"]].set_index("fold").sort_index()
    sa, sb = final_scores(a), final_scores(b)
    out = []
    for m in PAIR_METRICS:
        d = (sb[m] - sa[m]).to_numpy()
        out.append({"a": a, "b": b, "metric": m, "mean_diff_b_minus_a": d.mean(),
                    "se": d.std(ddof=1) / np.sqrt(len(d)), "b_wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                    "folds": len(d)})
    return out


# -----------------------------------------------------------------------------
# Rapor
# -----------------------------------------------------------------------------
def fmt(s, m):
    return f"{s[f'{m}_mean']:.3f} ± {s[f'{m}_std']:.3f}"


def mh_risk_difference(ser, exp, strata) -> float:
    """Mantel-Haenszel risk farki: P(ciddi | exp) - P(ciddi | ~exp), tabakalar icinde."""
    num_, den = 0.0, 0.0
    for _, g in pd.DataFrame({"s": ser, "e": exp, "k": strata}).groupby("k"):
        n1, n0 = int(g.e.sum()), int((~g.e).sum())
        if n1 and n0:
            N = n1 + n0
            num_ += (g.s[g.e].sum() * n0 - g.s[~g.e].sum() * n1) / N
            den += n1 * n0 / N
    return num_ / den


def age_missing_facts(raw, dev):
    """Yas = Unknown satirlarinin kayit yapisi: kadin surucu payi, dosya sirasindaki yogunlasma, blok / cinsiyet ici etki."""
    r = raw.iloc[dev.row_id].reset_index(drop=True)
    unk = r["Age_band_of_driver"].eq("Unknown").to_numpy()
    fem = r["Sex_of_driver"].eq("Female").to_numpy()
    ser = dev["target"].eq("Serious").to_numpy()
    block = pd.qcut(dev.row_id.to_numpy(), 10, labels=False)
    share = pd.Series(unk).groupby(block).mean()
    return {"unknown_share": unk.mean(), "female_unknown": unk[fem].mean(), "male_unknown": unk[~fem].mean(),
            "block_share_min": share.min(), "block_share_max": share.max(),
            "rate_unknown": ser[unk].mean(), "rate_known": ser[~unk].mean(),
            "diff_raw": ser[unk].mean() - ser[~unk].mean(),
            "diff_mh_block": mh_risk_difference(ser, unk, block),
            "diff_mh_block_sex": mh_risk_difference(ser, unk, pd.Series(block).astype(str) + "_" + pd.Series(fem).astype(str)),
            "rate_female": ser[fem].mean(), "rate_other": ser[~fem].mean(),
            "female_rate_unknown": ser[fem & unk].mean(), "female_rate_known": ser[fem & ~unk].mean(),
            "other_rate_unknown": ser[~fem & unk].mean(), "other_rate_known": ser[~fem & ~unk].mean()}


def write_report(res, dev, raw, settings, cfg):
    arms = list(res)
    n_acc = dev.accident_id.nunique()
    k = dev.inner_fold.nunique()
    L = ["# Karar ağacı seçimi, split v2 (satır bazlı ve kaza bazlı)", "",
         f"Split v2 development: {len(dev):,} satır, {n_acc:,} kaza. Holdout kullanılmadı. "
         f"CV: split v2'nin {k} inner fold'u, kazalar bölünmeden. Önişleme her fold'da sadece eğitim satırlarından.", "",
         f"Aday ızgarası Azra'nınki ({len(cfg['candidates'])} aday, `azra_final_selection.candidate_grid`). 1-SE kuralı da "
         "aynı: en iyi ortalamanın bir standart hatası (std/√k) içindeki adaylardan, development'ın tamamında eğitilince "
         "en az yaprağı olan seçilir.", "",
         "- **row**: her satır bir örnek, hedef satırın şiddeti.",
         "- **accident**: her kaza bir örnek, hedef = en az bir satırı ciddi. Kaza düzeyi sütunlar olduğu gibi, diğerleri "
         "\"kazanın en az bir satırında bu değer var mı\" 0/1 sütunları.",
         "- **accident_nomiss**: accident ile aynı, ama \"Missing\" (kayıtsız) değerlerinin 0/1 sütunları yok. "
         "Duyarlılık kolu; nedeni aşağıdaki yaş notunda.", "",
         "Her kol iki birimde de ölçüldü: row kolunun kaza skoru = kazanın satırlarının en yüksek P(ciddi)'si; "
         "kaza kollarının satır skoru = kazanın skoru. Seçim her kolun kendi biriminde ROC-AUC ile.", "",
         "## Seçilen modeller", "",
         "| Kol | Seçilen (1-SE) | Yaprak | ROC-AUC satır | ROC-AUC kaza | Ciddi yakalama @ %30 yanlış alarm (kaza) | "
         "En riskli grup (kaza): yanlış alarm / yakalama |",
         "|---|---|---|---|---|---|---|"]
    for a in arms:
        sel = res[a]["selection"]
        s = res[a]["summary"].loc[sel["final"]]
        L.append(f"| {a} | `{sel['final']}` | {int(s['n_leaves'])} | {fmt(s, 'row_roc_auc')} | {fmt(s, 'acc_roc_auc')} | "
                 f"{fmt(s, 'acc_recall_at_fpr30')} | {s['acc_top_group_fpr_mean']:.0%} / {s['acc_top_group_tpr_mean']:.0%} |")
    L += ["", f"Ortalama ± std, {k} fold. Yaprak: development'ın tamamında eğitilen ağaç.", "",
          "- **@ %30 yanlış alarm:** yanlış alarm oranı tam %30 iken yakalanan ciddi kaza oranı. Ağaçların az yaprağı "
          "olduğu için ROC noktaları arasında doğrusal ara değer alındı (sınırdaki yaprağın kazalarının bir kısmını "
          "işaretlemek demek).",
          "- **En riskli grup:** ağacın en yüksek skorlu yaprağı (ya da yaprakları) tek başına işaretlenince yanlış alarm "
          "ve yakalama oranı. Bu grubun yanlış alarm oranı zaten %10–%20 civarında ya da üstünde olduğu için %10 ve "
          "%20'deki değerler sadece bu noktanın doğrusal ara değeri; kolları ayırt etmiyor, bu yüzden tabloda yok.",
          "- **PR-AUC** de tabloda yok: az yapraklı ağaçlarda skorlar çok sayıda eşitlik içeriyor ve PR-AUC'nin "
          "hesaplanma biçimi eşitliklere duyarlı. Değerler `comparison.csv` içinde duruyor.", ""]
    pair_rows = []
    pairs = [(a, b) for a, b in [("row", "accident"), ("accident", "accident_nomiss")] if a in res and b in res]
    if pairs:
        names = {"acc_roc_auc": "ROC-AUC (kaza)", "row_roc_auc": "ROC-AUC (satır)",
                 "acc_recall_at_fpr30": "yakalama @ %30 yanlış alarm (kaza)"}
        L += ["## Kollar aynı fold'larda (eşleştirilmiş karşılaştırma)", "",
              "Seçilen modeller, aynı 10 test fold'unda. Fark = ikinci kol − birinci kol.", "",
              "| Karşılaştırma | Metrik | Ortalama fark ± standart hata | İkinci kolun daha iyi olduğu fold |",
              "|---|---|---|---|"]
        for a, b in pairs:
            for p in paired(res, a, b):
                pair_rows.append(p)
                L.append(f"| {b} − {a} | {names[p['metric']]} | {p['mean_diff_b_minus_a']:+.4f} ± {p['se']:.4f} | "
                         f"{p['b_wins']}/{p['folds']} |")
        L += ["", "Fark iki standart hatadan küçükse kollar bu veriyle ayırt edilemiyor demektir.", ""]
        pd.DataFrame(pair_rows).round(5).to_csv(OUT / "paired_comparison.csv", index=False)
    for a in arms:
        sel = res[a]["selection"]
        summ = res[a]["summary"]
        own = "row" if unit_of(a) == "row" else "acc"
        key = f"{own}_roc_auc"
        L += [f"## {a}: aileler ({UNIT_TR[a]} ROC-AUC ile)", "",
              f"Genel 1-SE eşiği: {sel['one_se_threshold']:.3f} (en iyi: `{sel['best_by_metric']}`, "
              f"{summ.loc[sel['best_by_metric'], f'{key}_mean']:.3f}, {int(summ.loc[sel['best_by_metric'], 'n_leaves'])} yaprak). "
              "Her ailede eşiği geçen adaylardan en az yapraklısı; eşiği geçen yoksa ailenin en iyisi (✗ ile). "
              "Seçilen model kalın.", "",
              "| Aile | Aday | Eşik | Yaprak | ROC-AUC (satır) | ROC-AUC (kaza) | Recall@0,5 (kendi birimi) |",
              "|---|---|---|---|---|---|---|"]
        for fam, f in sel["families"].items():
            s = summ.loc[f["pick"]]
            nm = f"**{f['pick']}**" if f["pick"] == sel["final"] else f["pick"]
            L.append(f"| {fam} | {nm} | {'✓' if f['inside_global_band'] else '✗'} | {int(s['n_leaves'])} | "
                     f"{fmt(s, 'row_roc_auc')} | {fmt(s, 'acc_roc_auc')} | {fmt(s, f'{own}_recall_Serious')} |")
        fd = sel["full_dev"]
        L += ["", f"Development'ın tamamında eğitilen `{sel['final']}`: {fd['n_leaves']} yaprak, derinlik {fd['depth']}, "
              f"{fd['n_samples']:,} örnek ({UNIT_TR[a]}), ciddi oranı {fd['serious_rate']:.1%}.", "",
              "En riskli yapraklar (destek ≥ 30):", "", "```"]
        r = res[a]["rules"]
        col = "rule_readable" if "rule_readable" in r else "rule"
        for i, x in enumerate(r[r.support_n >= 30].head(6).to_dict("records"), 1):
            L.append(f"{i}. IF {x[col]}\n   THEN ciddi oranı = {x['Serious_rate']:.1%} (n = {x['support_n']}, "
                     f"lift = {x['lift_vs_overall']:.2f})")
        imp = res[a]["importance"]
        L += ["```", "", "Değişken önemi (sıfırdan büyük): " +
              ", ".join(f"{i} {v:.3f}" for i, v in imp[imp > 0].head(12).items()), ""]
    f = age_missing_facts(raw, dev)
    L += ["## Not: sürücü yaşı \"Missing\" bölünmesi bir kayıt izi olabilir", "",
          f"Kaza kolunun ağacında \"yaşı kayıtsız sürücü\" bölünmesi var. Development satırlarında:",
          f"- Yaş kayıtsız oranı {f['unknown_share']:.0%}; kadın sürücülerde {f['female_unknown']:.0%}, diğerlerinde "
          f"{f['male_unknown']:.0%}.",
          f"- Ham dosya sırasıyla 10 bloğa bölününce kayıtsız oranı bloktan bloğa {f['block_share_min']:.0%} ile "
          f"{f['block_share_max']:.0%} arasında değişiyor: kayıtsızlık dosyanın belirli kısımlarında yoğun.",
          f"- Ciddi oranı yaş kayıtsızsa {f['rate_unknown']:.1%}, kayıtlıysa {f['rate_known']:.1%} "
          f"(fark {f['diff_raw'] * 100:+.1f} puan). Aynı blok içinde (Mantel-Haenszel) {f['diff_mh_block'] * 100:+.1f} puan, "
          f"aynı blok ve cinsiyet içinde {f['diff_mh_block_sex'] * 100:+.1f} puan.", "",
          "Yani kayıtsızlık rastgele değil (cinsiyete ve dosya konumuna bağlı), ama şiddetle ilişkisini dosya konumu ya da "
          "cinsiyet tek başına açıklamıyor. Bölünme gerçek bir sinyal de olabilir, kayıt düzeninin bir izi de. Bu yüzden "
          "**accident_nomiss** kolu \"Missing\" göstergeleri olmadan aynı seçimi yapıyor; eşleştirilmiş tabloda iki "
          "kaza kolu arasındaki fark bu bölünmenin performansa katkısını gösteriyor.", ""]
    nm = [p for p in pair_rows if p["b"] == "accident_nomiss" and p["metric"] == "acc_roc_auc"]
    if nm and "accident_nomiss" in res:
        p, sel = nm[0], res["accident_nomiss"]["selection"]
        L += [f"Sonuç: göstergeler çıkarılınca kaza ROC-AUC {p['mean_diff_b_minus_a']:+.3f} değişiyor ve ikinci kol "
              f"{p['b_wins']}/{p['folds']} fold'da daha iyi. Yani \"Missing\" bu veride tahmine katkı sağlıyor; katkının "
              "kayıt düzeninden gelmesi mümkün ve başka biçimde kaydedilmiş bir veride tutmayabilir. "
              f"Göstergeler olmadan seçilen ağaç (`{sel['final']}`, {sel['full_dev']['n_leaves']} yaprak) "
              "sadece \"tek araç mı\" sorusundan oluşuyor; temkinli bir karşılaştırma temeli olarak kullanılabilir.", ""]
    v1 = v1_reference()
    L += ["## Notlar", ""]
    if v1:
        L.append(f"- Azra'nın v1 seçimi (`{v1['final']}`): satır ROC-AUC {v1['roc_auc_mean']:.3f} ± {v1['roc_auc_std']:.3f}, "
                 f"{v1['n_leaves']} yaprak. O seçim satırları rastgele bölen fold'larla yapıldı (aynı kaza eğitimde ve "
                 "testte) ve v1'in development satırlarıyla; bu yüzden fark tek başına sızıntının etkisi değil.")
    L += ["- Eşik 0,5 (class_weight=balanced). Recall@0,5 bu eşikte; ROC-AUC ve yanlış alarm sütunları eşikten bağımsız.",
          "- Holdout açılmadı. Sonraki adım: association kurallarını fold içinde eğitim kazalarından çıkarıp ağaca "
          "0/1 değişken olarak eklemek ve aynı fold'larda karşılaştırmak.", ""]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "huseyin_tree_v2.md").write_text("\n".join(L), encoding="utf-8")


def v1_reference():
    """Azra'nin v1 secimi (sadece rapordaki karsilastirma notu icin; dosya yoksa None)."""
    try:
        sel = json.loads((ROOT / "outputs" / "azra_selection" / "selection.json").read_text(encoding="utf-8"))
        summ = pd.read_csv(ROOT / "outputs" / "azra_selection" / "dev_cv_summary.csv", index_col=0)
        r = summ.loc[sel["final"]]
        return {"final": sel["final"], "roc_auc_mean": float(r.roc_auc_mean), "roc_auc_std": float(r.roc_auc_std),
                "n_leaves": int(r.n_leaves)}
    except (OSError, KeyError):
        return None


def main(arms):
    settings = E.load_settings()
    raw, dev = load_development(settings)
    specs, meta = candidate_grid()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for arm in arms:
        res[arm] = run_arm(arm, raw, dev, specs, meta, settings)
    rows = []
    for a, r in res.items():
        s = r["summary"].loc[r["selection"]["final"]]
        rows.append({"arm": a, "final": r["selection"]["final"], **{c: s[c] for c in s.index if c != "family"}})
    pd.DataFrame(rows).round(5).to_csv(OUT / "comparison.csv", index=False)
    cfg = {"created_at": datetime.now(timezone.utc).isoformat(), "split_file": str(SPLIT.relative_to(ROOT)),
           "split_sha256_lf": SPLIT_SHA256_LF, "n_development_rows": len(dev),
           "n_development_accidents": int(dev.accident_id.nunique()), "holdout_used": False,
           "cv": "split v2 inner_fold (accident-grouped, stratified by 3-class severity)",
           "accident_level_columns": ACCIDENT_LEVEL, "arms": list(arms), "candidates": specs,
           "classification_settings": settings["CLASSIFICATION"],
           "versions": {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scikit-learn"]},
           "source_hashes": {n: sha256_lf(ROOT / n) for n in ["config.py", "src/trees.py", "src/preprocessing.py",
                             "src/classification.py", "experiments/ece_evaluation.py",
                             "experiments/azra_final_selection.py", "experiments/accident_split_v2.py"]}}
    (OUT / "experiment_config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    CAND_JSON.write_text(json.dumps({a: {r["selection"]["final"]: r["selection"]["final_spec"]} for a, r in res.items()},
                                    indent=2), encoding="utf-8")
    write_report(res, dev, raw, settings, cfg)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    main(ap.parse_args().arms)
