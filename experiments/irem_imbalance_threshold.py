"""irem_imbalance_threshold.py - Sinif dengesizligi ve esik (threshold) deneyleri
================================================================================
Adimlar:
  1. Hedef: Slight = 0, Serious + Fatal = 1. Sinif sayilari ve oranlari
     (tum veri, development, holdout).
  2. Ortak veri ayrimi: Ece'nin outputs/ece_shared_split_v1/splits.csv dosyasi.
     Model (Azra) ve holdout (Ece) calismasiyla AYNI egitim/test kayitlari.
     Tum deneyler sadece DEVELOPMENT satirlarinda 10-fold CV ile yapilir;
     final holdout'a hic dokunulmaz (esik secimi test verisiyle yapilmaz).
  3. Dengesizlik karsilastirmasi: ayni agac, imbalance_method="none" vs
     class_weight="balanced" (istege bagli: undersample, oversample, cost 3:1).
  4. Esik deneyleri: her model/yontem icin out-of-fold P(Serious) olasiliklarina
     0.3 / 0.4 / 0.5 esikleri uygulanir -> precision, recall, F1 tablosu.

config.py, src/ ve baskasinin ciktilarina dokunulmaz. Onisleme Ece'nin
FoldPreprocessor'u ile her egitim fold'unda ayri ogrenilir (sizinti yok).

Calistirma (proje klasorunden):
    python experiments/irem_imbalance_threshold.py
    python experiments/irem_imbalance_threshold.py --methods none,balanced,undersample,oversample,cost_3to1
    python experiments/irem_imbalance_threshold.py --candidates experiments/azra_final_candidate.json --run-name irem_imbalance_threshold_v2

Varsayilan modeller: Azra'nin taslak budanmis modelleri (outputs/azra_draft_tuning 1-SE
degerleri). Azra son modelleri verince --candidates ile yeniden calistirin.

Ciktilar:
    outputs/<run-name>/                              -> tum tablolar
    experiments/results/<run-name>.md                -> rapor icin ozet tablolar
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score  # noqa: E402

from experiments.ece_evaluation import (  # noqa: E402
    cross_validate_raw, load_settings, write_json,
)
from src.data_loader import load_raw  # noqa: E402
import experiments.ece_evaluation as ece  # noqa: E402

SPLIT_FILE = ROOT / "outputs" / "ece_shared_split_v1" / "splits.csv"
TUNING_DIR = ROOT / "outputs" / "azra_draft_tuning" / "03_classification"
RESULTS_DIR = ROOT / "experiments" / "results"
THRESHOLDS = [0.3, 0.4, 0.5]

# Dengesizlik yontemleri -> CLASSIFICATION override'lari (sadece egitim fold'larina uygulanir)
METHODS = {
    "none": {"imbalance_method": "none"},
    "balanced": {"imbalance_method": "class_weight", "class_weight": "balanced"},
    "undersample": {"imbalance_method": "undersample", "sampling_ratio": 1.0},
    "oversample": {"imbalance_method": "oversample", "sampling_ratio": 1.0},
    "cost_3to1": {"imbalance_method": "class_weight", "class_weight": {"Serious": 3, "Slight": 1}},
}


def azra_draft_candidates() -> dict:
    """Azra'nin taslak budanmis modelleri (azra_tree_comparison.py ile ayni tanim)."""
    def one_se(tag):
        path = TUNING_DIR / f"best_{tag}.json"
        if not path.exists():
            sys.exit(f"{path} yok. --candidates ile model tanimi verin.")
        return json.loads(path.read_text(encoding="utf-8"))["one_se_value"]
    return {
        "CART_gini_pruned": {"algorithm": "cart", "criterion": "gini", "max_depth": None,
                             "min_samples_leaf": 1, "ccp_alpha": one_se("CART_gini_full_ccp_alpha")},
        "CART_entropy_pruned": {"algorithm": "cart", "criterion": "entropy", "max_depth": None,
                                "min_samples_leaf": 1, "ccp_alpha": one_se("CART_entropy_full_ccp_alpha")},
        "C45_pruned": {"algorithm": "c45", "max_depth": None, "min_samples_leaf": 20,
                       "min_gain_ratio": 0.01, "pruning_cf": one_se("pruning_cf")},
    }


def load_shared_plan(raw, settings):
    """Ece'nin load_plan'i; tek fark: CSV satir sonlari (CRLF/LF) farkini tolere eder.

    Git (core.autocrlf) veya GitHub ZIP indirmesi CSV'yi LF/CRLF olarak farkli yazabilir.
    Icerik ayni oldugu halde SHA-256 degisir. Burada hash, satir sonlari CRLF'ye
    normallestirilerek de denenir; satir sirasi, hedef etiketleri ve fold'lar yine
    load_plan icinde birebir kontrol edilir.
    """
    try:
        return ece.load_plan(SPLIT_FILE, raw, settings)
    except ValueError as err:
        if "fingerprint" not in str(err):
            raise
        expected = json.loads(SPLIT_FILE.with_suffix(".json").read_text(encoding="utf-8"))["dataset_sha256"]
        data = Path(settings["DATA_PATH"]).read_bytes().replace(b"\r\n", b"\n")
        crlf = hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest()
        lf = hashlib.sha256(data).hexdigest()
        if expected not in (crlf, lf):
            raise
        print("Not: CSV satir sonlari split'teki dosyadan farkli (CRLF/LF); icerik ayni, split kullaniliyor.")
        original = ece.sha256_file
        ece.sha256_file = lambda path: expected if Path(path) == Path(settings["DATA_PATH"]) else original(path)
        try:
            return ece.load_plan(SPLIT_FILE, raw, settings)
        finally:
            ece.sha256_file = original


def class_distribution(plan: pd.DataFrame) -> pd.DataFrame:
    """Adim 1: Slight=0, Serious+Fatal=1 sayilari ve oranlari."""
    rows = []
    for name, part in [("all", plan), ("development", plan[plan.partition == "development"]),
                       ("holdout", plan[plan.partition == "holdout"])]:
        n = len(part)
        pos = int((part.target == "Serious").sum())
        rows.append({"partition": name, "n": n, "slight_0": n - pos, "serious_fatal_1": pos,
                     "share_0": (n - pos) / n, "share_1": pos / n, "imbalance_ratio_0_to_1": (n - pos) / pos})
    return pd.DataFrame(rows)


def threshold_rows(oof: pd.DataFrame, thresholds) -> pd.DataFrame:
    """Adim 4: pooled OOF + fold ortalamasi, her esik icin."""
    rows = []
    for (method, cand), g in oof.groupby(["method", "candidate"], sort=False):
        for t in thresholds:
            yb = (g.target == "Serious").astype(int).to_numpy()
            pred = (g.p_serious >= t).astype(int).to_numpy()
            tn, fp, fn, tp = confusion_matrix(yb, pred, labels=[0, 1]).ravel()
            fold_f1 = [f1_score((f.target == "Serious").astype(int), (f.p_serious >= t).astype(int), zero_division=0)
                       for _, f in g.groupby("fold")]
            fold_rec = [recall_score((f.target == "Serious").astype(int), (f.p_serious >= t).astype(int),
                                     zero_division=0) for _, f in g.groupby("fold")]
            rows.append({
                "method": method, "candidate": cand, "threshold": t,
                "precision_Serious": precision_score(yb, pred, zero_division=0),
                "recall_Serious": recall_score(yb, pred, zero_division=0),
                "f1_Serious": f1_score(yb, pred, zero_division=0),
                "macro_f1": f1_score(yb, pred, average="macro", zero_division=0),
                "specificity": tn / (tn + fp) if tn + fp else np.nan,
                "predicted_positive_share": pred.mean(),
                "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "f1_Serious_fold_mean": np.mean(fold_f1), "f1_Serious_fold_std": np.std(fold_f1, ddof=1),
                "recall_Serious_fold_mean": np.mean(fold_rec), "recall_Serious_fold_std": np.std(fold_rec, ddof=1),
            })
    return pd.DataFrame(rows)


def probability_summary(oof: pd.DataFrame) -> pd.DataFrame:
    return (oof.groupby(["method", "candidate"], sort=False).p_serious
            .describe(percentiles=[0.25, 0.5, 0.75]).reset_index())


def md_table(df: pd.DataFrame, cols, fmt=".3f") -> list[str]:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [format(r[c], fmt) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main(run_name, methods, candidates, thresholds):
    if not re.fullmatch(r"irem_[A-Za-z0-9_-]+", run_name):
        raise ValueError("Run name 'irem_' ile baslamali.")
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Bilinmeyen yontem(ler): {unknown}. Secenekler: {list(METHODS)}")
    base = load_settings()
    out = Path(base["OUTPUT_DIR"]) / run_name
    if out.exists():
        raise FileExistsError(f"{out} zaten var; yeni bir --run-name verin.")

    raw = load_raw(base["DATA_PATH"], base["TARGET_COLUMN"]).reset_index(drop=True)
    plan = load_shared_plan(raw, base)   # Ortak split; parmak izi tutmazsa hata verir
    out.mkdir(parents=True)

    dist = class_distribution(plan)
    dist.to_csv(out / "class_distribution.csv", index=False)
    print(dist.to_string(index=False))

    all_scores, all_summary, all_oof = [], [], []
    for m in methods:
        settings = load_settings({"CLASSIFICATION": {**METHODS[m], "decision_threshold": 0.5}})
        print(f"\n=== Yontem: {m} ===", flush=True)
        scores, summary, oof = cross_validate_raw(raw, plan, candidates, settings)
        for df in (scores, summary, oof):
            df.insert(0, "method", m)
        all_scores.append(scores); all_summary.append(summary); all_oof.append(oof)

    scores = pd.concat(all_scores, ignore_index=True)
    summary = pd.concat(all_summary, ignore_index=True)
    oof = pd.concat(all_oof, ignore_index=True)
    scores.to_csv(out / "imbalance_cv_scores.csv", index=False)
    summary.to_csv(out / "imbalance_cv_summary.csv", index=False)
    oof.to_csv(out / "development_oof_predictions.csv", index=False)

    thr = threshold_rows(oof, thresholds)
    thr.to_csv(out / "threshold_table.csv", index=False)
    probs = probability_summary(oof)
    probs.to_csv(out / "p_serious_distribution.csv", index=False)
    write_json(out / "experiment_config.json", {"methods": {m: METHODS[m] for m in methods},
               "candidates": candidates, "thresholds": thresholds, "split_file": str(SPLIT_FILE.relative_to(ROOT)),
               "note": "Development rows only, 10-fold CV from the shared split. Holdout not used."})

    # --- Rapor ozeti ---
    lines = [f"# Sinif dengesizligi ve esik deneyleri ({run_name})", "",
             "Ortak split: `outputs/ece_shared_split_v1/splits.csv`. Sadece development satirlari "
             "(10-fold CV); final holdout kullanilmadi. Pozitif sinif = Serious + Fatal (1).", "",
             "## 1. Hedef dagilimi (Slight = 0, Serious + Fatal = 1)", ""]
    lines += md_table(dist, ["partition", "n", "slight_0", "serious_fatal_1", "share_0", "share_1",
                             "imbalance_ratio_0_to_1"])
    lines += ["", "## 2. Dengesizlik yontemi karsilastirmasi (esik 0.5, fold ortalamasi)", "",
              "ROC-AUC esikten bagimsizdir; recall/precision/F1 esik 0.5 ile hesaplandi.", ""]
    s = summary.copy()
    for k in ["roc_auc", "pr_auc", "macro_f1", "recall_Serious", "precision_Serious", "f1_Serious",
              "balanced_accuracy", "accuracy"]:
        s[k] = s[f"{k}_mean"].map("{:.3f}".format) + " ± " + s[f"{k}_std"].map("{:.3f}".format)
    lines += md_table(s.sort_values(["candidate", "method"]),
                      ["candidate", "method", "roc_auc", "pr_auc", "recall_Serious", "precision_Serious",
                       "f1_Serious", "macro_f1", "balanced_accuracy", "accuracy"])
    lines += ["", "## 3. Esik tablosu (pooled out-of-fold tahminler)", ""]
    lines += md_table(thr.sort_values(["candidate", "method", "threshold"]),
                      ["candidate", "method", "threshold", "precision_Serious", "recall_Serious", "f1_Serious",
                       "macro_f1", "predicted_positive_share", "TP", "FP", "FN"])
    lines += ["", "## 4. P(Serious) dagilimi", "",
              "Dengesizlik duzeltmesi olmadan olasiliklar ~0.15 civarinda toplanir; bu yuzden 0.5 esiginde "
              "neredeyse hic Serious tahmini cikmaz. class_weight olasiliklari yukari kaydirir.", ""]
    lines += md_table(probs, ["method", "candidate", "mean", "25%", "50%", "75%", "max"])
    lines += ["", "Not: Esik secimi development OOF tahminleriyle yapilmalidir. Secilen esik Ece'nin "
              "`ece_evaluation.py --mode final` adimina `decision_threshold` override'i olarak verilir; "
              "holdout sonucuna bakip esik degistirilmez.", ""]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{run_name}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("Saved:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="irem_imbalance_threshold_v1")
    ap.add_argument("--methods", default="none,balanced",
                    help="Virgulle: " + ",".join(METHODS))
    ap.add_argument("--candidates", type=Path, help="JSON: model adi -> tam model tanimi (Azra'nin son modelleri)")
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS)))
    a = ap.parse_args()
    cands = json.loads(a.candidates.read_text(encoding="utf-8")) if a.candidates else azra_draft_candidates()
    main(a.run_name, [m.strip() for m in a.methods.split(",") if m.strip()], cands,
         [float(t) for t in a.thresholds.split(",")])
