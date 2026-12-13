"""
azra_final_holdout_v2.py - Final karar agaci: split v2 (kaza bazli) gelistirme kontrolleri + TEK SEFERLIK holdout
================================================================================================================
Final model ve esik holdout'tan ONCE sabitlenir (FINAL_SPEC, THRESHOLD):
  * CART Gini, tam agac + ccp_alpha = 0.0015, class_weight = "balanced" (config.CLASSIFICATION)
    -> split v2 satir kolunda Azra'nin yontemiyle (28 aday, ROC-AUC, 1-SE) secilen model (huseyin_tree_v2).
  * Esik 0.5: ayar degil, balanced agirliklarla dogal karar kurali; holdout'a bakilarak degistirilmez.

A. Gelistirme (holdout KULLANILMAZ), split v2'nin 10 inner fold'u, fold ici onisleme:
  A1. Final modelin CV sonuclari (satir + kaza duzeyi). huseyin_tree_v2'nin OOF tahminleriyle birebir ayni olmali.
  A2. Dengesizlik yontemleri (none / balanced / undersample / oversample / cost 3:1), ayni final model.
      (Irem'in deneyinin v2 tekrari; aciklama amacli, secimi degistirmez.)
  A3. Esik tablosu (pooled OOF, satir ve kaza), aciklama amacli.
B. Holdout (bir kez): onisleme ve model gelistirme kumesinin TAMAMINDA egitilir, v2 holdout'unda skorlanir.
   Satir ve kaza duzeyinde metrikler, cogunluk baseline'i ve kaza bazli bootstrap %95 guven araliklari.
   Kaza duzeyi: kazanin skoru = satirlarinin en yuksek P(ciddi)'si; kaza ciddi = en az bir satiri ciddi.

Calistirma (proje klasorunden):
    python experiments/azra_final_holdout_v2.py --stage dev       # sadece A (istedigin kadar)
    python experiments/azra_final_holdout_v2.py --stage holdout   # A + B; B'nin klasoru varsa CALISMAZ
Ciktilar: outputs/azra_final_v2/dev/ , outputs/azra_final_v2/holdout/ , experiments/results/azra_final_v2.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

import accident_split_v2 as S  # noqa: E402
import ece_evaluation as E  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402
from src.classification import _rules_on_original  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.utils import deep_merge  # noqa: E402

OUT = ROOT / "outputs" / "azra_final_v2"
REPORT = ROOT / "experiments" / "results" / "azra_final_v2.md"
FINAL_NAME = "CART_gini_ccp_0p0015"
FINAL_SPEC = {"algorithm": "cart", "criterion": "gini", "max_depth": None, "min_samples_leaf": 1,
              "ccp_alpha": 0.0015}
THRESHOLD = 0.5
IMBALANCE = {
    "none": {"imbalance_method": "none"},
    "balanced": {"imbalance_method": "class_weight", "class_weight": "balanced"},
    "undersample": {"imbalance_method": "undersample", "sampling_ratio": 1.0},
    "oversample": {"imbalance_method": "oversample", "sampling_ratio": 1.0},
    "cost_3to1": {"imbalance_method": "class_weight", "class_weight": {"Serious": 3, "Slight": 1}},
}
THRESHOLD_GRID = [0.30, 0.40, 0.45, 0.475, 0.50, 0.525, 0.55, 0.60]
N_BOOT = 2000


def with_classification(settings, extra):
    return deep_merge(settings, {"CLASSIFICATION": {**extra, "decision_threshold": THRESHOLD}})


def load_all(settings):
    raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"]).reset_index(drop=True)
    if T.sha256_lf(T.SPLIT) != T.SPLIT_SHA256_LF:
        raise ValueError("Split v2 dosyasi degismis (SHA-256 tutmuyor).")
    plan = S.load_plan(T.SPLIT, raw, settings)
    dev = plan[plan.partition == "development"].reset_index(drop=True)
    hold = plan[plan.partition == "holdout"].reset_index(drop=True)
    if set(dev.accident_id) & set(hold.accident_id):
        raise ValueError("Bir kaza hem development hem holdout'ta.")
    if not ((np.diff(dev.accident_id) >= 0).all() and (np.diff(hold.accident_id) >= 0).all()):
        raise ValueError("Kaza satirlari ardisik degil.")
    return raw, dev, hold


def binary_counts(y, score, threshold=THRESHOLD):
    yb, pred = (np.asarray(y) == "Serious"), np.asarray(score) >= threshold
    tn, fp, fn, tp = confusion_matrix(yb, pred, labels=[False, True]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "flagged_share": float(pred.mean())}


def accident_level(y_rows, acc_rows, score_rows):
    y_acc = T.accident_target(np.asarray(y_rows), np.asarray(acc_rows))
    s_acc = pd.Series(np.asarray(score_rows)).groupby(np.asarray(acc_rows), sort=True).max()
    return y_acc.to_numpy(), s_acc.to_numpy()


# -----------------------------------------------------------------------------
# A. Gelistirme
# -----------------------------------------------------------------------------
def dev_cv(raw, dev, settings):
    rows, oof = [], []
    for fold in sorted(dev.inner_fold.unique()):
        tr, va = dev[dev.inner_fold != fold], dev[dev.inner_fold == fold]
        rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
        prep = E.FoldPreprocessor(settings).fit(rtr)
        Xtr, Xva = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
        model, score, _ = T.fit_predict(Xtr, tr.target.to_numpy(), Xva, FINAL_SPEC, settings)
        rows.append({"fold": int(fold), "n_leaves": model.n_leaves,
                     **T.both_units("row", va.target.to_numpy(), va.accident_id.to_numpy(), score, settings)})
        oof.append(pd.DataFrame({"fold": int(fold), "row_id": va.row_id.to_numpy(),
                                 "accident_id": va.accident_id.to_numpy(), "target": va.target.to_numpy(),
                                 "p_serious": score}))
    return pd.DataFrame(rows), pd.concat(oof, ignore_index=True)


def summarize_folds(df, cols):
    return {c: (float(df[c].mean()), float(df[c].std(ddof=1))) for c in cols}


def threshold_table(oof):
    y_acc, s_acc = accident_level(oof.target, oof.accident_id, oof.p_serious)
    out = []
    for t in THRESHOLD_GRID:
        r, a = binary_counts(oof.target, oof.p_serious, t), binary_counts(y_acc, s_acc, t)
        out.append({"threshold": t, **{f"row_{k}": v for k, v in r.items()}, **{f"acc_{k}": v for k, v in a.items()}})
    return pd.DataFrame(out)


def run_dev(raw, dev, base_settings):
    out = OUT / "dev"
    out.mkdir(parents=True, exist_ok=True)
    settings = with_classification(base_settings, IMBALANCE["balanced"])
    folds, oof = dev_cv(raw, dev, settings)
    # Saglamlik: huseyin_tree_v2 satir kolunun OOF tahminleriyle ayni mi?
    ref = pd.read_csv(ROOT / "outputs" / "huseyin_tree_v2" / "row" / "oof_predictions.csv")
    ref = ref[ref.candidate == FINAL_NAME].set_index("id").p_serious
    max_diff = float(np.abs(oof.set_index("row_id").p_serious - ref.loc[oof.row_id].to_numpy()).max())
    if max_diff > 1e-9:
        raise AssertionError(f"Final model CV tahminleri huseyin_tree_v2 ile tutmuyor (max fark {max_diff}).")
    thr = threshold_table(oof)
    imb = []
    for name, extra in IMBALANCE.items():
        f, _ = dev_cv(raw, dev, with_classification(base_settings, extra))
        imb.append(f.assign(method=name))
        print(f"[dev] imbalance {name}: row ROC-AUC {f.row_roc_auc.mean():.3f}", flush=True)
    imb = pd.concat(imb, ignore_index=True)
    folds.round(5).to_csv(out / "final_cv_folds.csv", index=False)
    oof.to_csv(out / "final_oof_predictions.csv", index=False)
    thr.round(5).to_csv(out / "threshold_table.csv", index=False)
    imb.round(5).to_csv(out / "imbalance_cv_folds.csv", index=False)
    return {"folds": folds, "oof": oof, "threshold": thr, "imbalance": imb, "max_diff_vs_huseyin": max_diff}


# -----------------------------------------------------------------------------
# B. Holdout (bir kez)
# -----------------------------------------------------------------------------
def bootstrap(y_rows, acc_rows, s_rows, n_boot=N_BOOT, seed=42):
    """Kaza bazli bootstrap: kazalar yerine koyarak cekilir, kazanin butun satirlari birlikte gelir."""
    acc_rows = np.asarray(acc_rows)
    ids, start = np.unique(acc_rows, return_index=True)
    bounds = np.r_[start, len(acc_rows)]
    y_acc, s_acc = accident_level(y_rows, acc_rows, s_rows)
    yb_rows, yb_acc = (np.asarray(y_rows) == "Serious"), (y_acc == "Serious")
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        rows = np.concatenate([np.arange(bounds[i], bounds[i + 1]) for i in pick])
        r, a = yb_rows[rows], yb_acc[pick]
        pr, pa = s_rows[rows] >= THRESHOLD, s_acc[pick] >= THRESHOLD
        stats.append({"row_roc_auc": roc_auc_score(r, s_rows[rows]), "acc_roc_auc": roc_auc_score(a, s_acc[pick]),
                      "row_recall": (pr & r).sum() / r.sum(), "row_precision": (pr & r).sum() / max(pr.sum(), 1),
                      "acc_recall": (pa & a).sum() / a.sum(), "acc_precision": (pa & a).sum() / max(pa.sum(), 1)})
    b = pd.DataFrame(stats)
    return {c: (float(b[c].quantile(0.025)), float(b[c].quantile(0.975))) for c in b}


def run_holdout(raw, dev, hold, base_settings):
    out = OUT / "holdout"
    if out.exists():
        raise FileExistsError(f"{out} zaten var: holdout bir kez degerlendirildi. Yeniden calistirilmaz.")
    settings = with_classification(base_settings, IMBALANCE["balanced"])
    rdev, rhold = raw.iloc[dev.row_id], raw.iloc[hold.row_id]
    prep = E.FoldPreprocessor(settings).fit(rdev)                 # sadece development satirlari
    Xdev, Xhold = prep.transform(rdev).reset_index(drop=True), prep.transform(rhold).reset_index(drop=True)
    model, score, cols = T.fit_predict(Xdev, dev.target.to_numpy(), Xhold, FINAL_SPEC, settings)
    y, acc = hold.target.to_numpy(), hold.accident_id.to_numpy()
    metrics = T.both_units("row", y, acc, score, settings)
    y_acc, s_acc = accident_level(y, acc, score)
    counts = {"row": binary_counts(y, score), "acc": binary_counts(y_acc, s_acc)}
    # cogunluk baseline'i: herkese gelistirmedeki Serious orani (sabit skor) -> 0.5'te hep Slight
    base_p = np.full(len(y), (dev.target == "Serious").mean())
    baseline = {**T.both_units("row", y, acc, base_p, settings),
                "row_counts": binary_counts(y, base_p), "acc_counts": binary_counts(y_acc, accident_level(y, acc, base_p)[1])}
    ci = bootstrap(y, acc, np.asarray(score))
    rules = _rules_on_original(model, Xdev[cols].reset_index(drop=True), pd.Series(dev.target.to_numpy()), "Serious")
    rules["lift_vs_overall"] = rules["Serious_rate"] / (dev.target == "Serious").mean()
    out.mkdir(parents=True)
    pd.DataFrame({"row_id": hold.row_id, "accident_id": acc, "target": y, "p_serious": score,
                  "prediction": np.where(score >= THRESHOLD, "Serious", "Slight")}).to_csv(out / "predictions.csv",
                                                                                          index=False)
    rules.sort_values(["Serious_rate", "support_n"], ascending=False).round(4).to_csv(out / "final_tree_rules.csv",
                                                                                        index=False)
    model.feature_importance().rename("importance").round(4).to_csv(out / "final_tree_importance.csv")
    res = {"evaluated_at": datetime.now(timezone.utc).isoformat(), "model": FINAL_NAME, "spec": FINAL_SPEC,
           "threshold": THRESHOLD, "n_rows": int(len(y)), "n_accidents": int(len(y_acc)),
           "serious_rate_rows": float((y == "Serious").mean()), "serious_rate_acc": float((y_acc == "Serious").mean()),
           "n_leaves": model.n_leaves, "depth": model.depth, "metrics": metrics, "counts": counts,
           "bootstrap_95ci": ci, "baseline": baseline}
    (out / "holdout_results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    return res


# -----------------------------------------------------------------------------
# Rapor
# -----------------------------------------------------------------------------
def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


def write_report(dv, ho):
    fo, imb, thr = dv["folds"], dv["imbalance"], dv["threshold"]
    L = ["# Final karar ağacı: split v2 (kaza bazlı) sonuçları", "",
         f"Model **{FINAL_NAME}** (CART Gini, tam ağaç + ccp_alpha 0.0015, balanced class weights), eşik **{THRESHOLD}**. "
         "Model ve eşik holdout'tan önce sabitlendi. Ayrım: `outputs/ece_shared_split_v2` (bir kazanın bütün satırları "
         "aynı tarafta).", "",
         "## A. Geliştirme kümesi (10 fold, holdout kullanılmadı)", "",
         f"Kontrol: CV tahminleri `huseyin_tree_v2` satır kolunun tahminleriyle birebir aynı (en büyük fark "
         f"{dv['max_diff_vs_huseyin']:.1e}).", "",
         "| Metrik | Satır | Kaza |", "|---|---|---|"]
    for name, key in [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Recall (ciddi) @ 0,5", "recall_Serious"),
                      ("Precision (ciddi) @ 0,5", "precision_Serious"), ("Macro F1 @ 0,5", "macro_f1"),
                      ("Yakalama @ %30 yanlış alarm", "recall_at_fpr30")]:
        r, a = fo[f"row_{key}"], fo[f"acc_{key}"]
        L.append(f"| {name} | {f3(r.mean())} ± {f3(r.std())} | {f3(a.mean())} ± {f3(a.std())} |")
    L += ["", f"Ortalama yaprak: {fo.n_leaves.mean():.1f}. Ortalama ± std, 10 fold.", "",
          "### A2. Dengesizlik yöntemleri (aynı model, v2 fold'ları, eşik 0,5)", "",
          "| Yöntem | ROC-AUC satır | ROC-AUC kaza | Recall satır | Precision satır | F1 satır | Accuracy satır |",
          "|---|---|---|---|---|---|---|"]
    for m, g in imb.groupby("method", sort=False):
        L.append(f"| {m} | {f3(g.row_roc_auc.mean())} | {f3(g.acc_roc_auc.mean())} | {pct(g.row_recall_Serious.mean())} | "
                 f"{pct(g.row_precision_Serious.mean())} | {f3(g.row_f1_Serious.mean())} | {pct(g.row_accuracy.mean())} |")
    L += ["", "### A3. Eşik tablosu (pooled OOF, açıklama amaçlı; eşik değiştirilmedi)", "",
          "| Eşik | Satır precision | Satır recall | Satır F1 | Kaza precision | Kaza recall | İşaretlenen kaza payı |",
          "|---|---|---|---|---|---|---|"]
    for r in thr.itertuples(index=False):
        L.append(f"| {r.threshold:.3f} | {pct(r.row_precision)} | {pct(r.row_recall)} | {f3(r.row_f1)} | "
                 f"{pct(r.acc_precision)} | {pct(r.acc_recall)} | {pct(r.acc_flagged_share)} |")
    if ho:
        m, ci, b, c = ho["metrics"], ho["bootstrap_95ci"], ho["baseline"], ho["counts"]
        L += ["", "## B. Holdout (tek seferlik değerlendirme)", "",
              f"{ho['n_rows']:,} satır, {ho['n_accidents']:,} kaza (ciddi oranı satırda {pct(ho['serious_rate_rows'])}, "
              f"kazada {pct(ho['serious_rate_acc'])}). Model geliştirme kümesinin tamamıyla eğitildi "
              f"({ho['n_leaves']} yaprak, derinlik {ho['depth']}). Güven aralıkları: kaza bazlı bootstrap, {N_BOOT} tekrar.", "",
              "| Metrik | Satır | Kaza | Baseline (satır) |", "|---|---|---|---|"]
        L += [f"| ROC-AUC | **{f3(m['row_roc_auc'])}** [{f3(ci['row_roc_auc'][0])}–{f3(ci['row_roc_auc'][1])}] | "
              f"**{f3(m['acc_roc_auc'])}** [{f3(ci['acc_roc_auc'][0])}–{f3(ci['acc_roc_auc'][1])}] | {f3(b['row_roc_auc'])} |",
              f"| Recall (ciddi) @ 0,5 | {pct(c['row']['recall'])} [{pct(ci['row_recall'][0])}–{pct(ci['row_recall'][1])}] | "
              f"{pct(c['acc']['recall'])} [{pct(ci['acc_recall'][0])}–{pct(ci['acc_recall'][1])}] | 0.0% |",
              f"| Precision (ciddi) @ 0,5 | {pct(c['row']['precision'])} [{pct(ci['row_precision'][0])}–"
              f"{pct(ci['row_precision'][1])}] | {pct(c['acc']['precision'])} [{pct(ci['acc_precision'][0])}–"
              f"{pct(ci['acc_precision'][1])}] | – |",
              f"| F1 (ciddi) @ 0,5 | {f3(c['row']['f1'])} | {f3(c['acc']['f1'])} | 0.000 |",
              f"| PR-AUC | {f3(m['row_pr_auc'])} | {f3(m['acc_pr_auc'])} | {f3(b['row_pr_auc'])} |",
              f"| Macro F1 @ 0,5 | {f3(m['row_macro_f1'])} | {f3(m['acc_macro_f1'])} | {f3(b['row_macro_f1'])} |",
              f"| Accuracy @ 0,5 | {pct(m['row_accuracy'])} | {pct(m['acc_accuracy'])} | {pct(b['row_accuracy'])} |",
              f"| Yakalama @ %30 yanlış alarm | {f3(m['row_recall_at_fpr30'])} | {f3(m['acc_recall_at_fpr30'])} | – |",
              "", "Karışıklık matrisi (eşik 0,5):", "",
              "| | TP | FP | FN | TN |", "|---|---|---|---|---|",
              f"| Satır | {c['row']['TP']} | {c['row']['FP']} | {c['row']['FN']} | {c['row']['TN']} |",
              f"| Kaza | {c['acc']['TP']} | {c['acc']['FP']} | {c['acc']['FN']} | {c['acc']['TN']} |"]
    L += ["", "Kaza düzeyi: kazanın skoru = satırlarının en yüksek P(ciddi)'si; kaza ciddi = en az bir satırı ciddi.", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


def main(stage):
    settings = E.load_settings()
    raw, dev, hold = load_all(settings)
    dv = run_dev(raw, dev, settings)
    print(f"[dev] final CV row ROC-AUC {dv['folds'].row_roc_auc.mean():.3f}, check vs huseyin OK "
          f"(max diff {dv['max_diff_vs_huseyin']:.1e})", flush=True)
    ho = run_holdout(raw, dev, hold, settings) if stage == "holdout" else None
    write_report(dv, ho)
    print("Report:", REPORT)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["dev", "holdout"], default="dev")
    main(ap.parse_args().stage)
