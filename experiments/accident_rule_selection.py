"""
accident_rule_selection.py - Idea 2, kaza duzeyinde: kurallar kaza modelinin hangi degiskenleri kullanacagini secer
====================================================================================================================
Split v2 development'inin 10 inner fold'u (huseyin_tree_v2 / azra_rule_restricted_tree ile ayni fold'lar).
Holdout KULLANILMAZ.

Her fold'da, SADECE egitim kazalarindan:
  1. Kurallar cikarilir ve tekrar filtresi uygulanir (azra_rule_restricted_tree.replicated_rules: tam egitim verisi
     + 5 alt ornegin en az 4'u).
  2. Iki alan kumesi: F_kept = tekrar filtresini gecen kurallarin degiskenleri; F_all = BH-anlamli butun kurallarin
     degiskenleri (tekrar filtresi olmadan).
Model: kaza kolunun 1-SE ile secilmis modeli SABIT (CART-Gini, ccp_alpha=0.002, balanced) - huseyin_tree_v2 accident.
Girdi: huseyin_tree_v2.AccidentFeatures (kaza duzeyi sutunlar + "kazada en az bir satirda deger v" 0/1 sutunlari);
bir alan kisitlaninca o alandan turetilen butun sutunlar birlikte dahil/haric.
Kollar: full (23 alan) | rule_kept (F_kept) | random_kept (|F_kept| rastgele alan, 5 cekilis ortalamasi)
        | rule_all (F_all) | random_all (|F_all| rastgele alan, 5 cekilis).

Calistirma (proje klasorunden):
    python experiments/accident_rule_selection.py
Ciktilar:
    outputs/<run-name>/  fold_scores.csv, fold_fields.csv, summary.csv, paired.csv, experiment_config.json
    experiments/results/<run-name>.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import ece_evaluation as E  # noqa: E402
import huseyin_association_rules as H  # noqa: E402
import huseyin_tree_v2 as T  # noqa: E402
import azra_rule_restricted_tree as A  # noqa: E402
from src.utils import deep_merge  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
SPEC = {"algorithm": "cart", "criterion": "gini", "max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.002}
N_RANDOM = 5
ARMS = ["full", "rule_kept", "random_kept", "rule_all", "random_all"]
ARM_TR = {"full": "Tüm alanlar", "rule_kept": "Kural alanları (tekrar eden kurallar)",
          "random_kept": "Rastgele, aynı sayıda (tekrar eden)", "rule_all": "Kural alanları (tüm BH kuralları)",
          "random_all": "Rastgele, aynı sayıda (tüm kurallar)"}


def base_field(col: str) -> str:
    return col.split("=", 1)[0]


def restrict(X: pd.DataFrame, fields) -> pd.DataFrame:
    fields = set(fields)
    return X[[c for c in X if base_field(c) in fields]]


def score_arm(Xtr, ytr, Xva, settings):
    model, score, _ = T.fit_predict(Xtr, ytr, Xva, SPEC, settings)
    return model, score


def run_fold(raw, dev, fold, settings, assoc, n_random=N_RANDOM):
    t0 = time.time()
    tr, va = dev[dev.inner_fold != fold], dev[dev.inner_fold == fold]
    rtr, rva = raw.iloc[tr.row_id], raw.iloc[va.row_id]
    prep = E.FoldPreprocessor(settings).fit(rtr)
    Xtr_r, Xva_r = prep.transform(rtr).reset_index(drop=True), prep.transform(rva).reset_index(drop=True)
    fields = list(Xtr_r)
    feat = T.AccidentFeatures().fit(Xtr_r)
    Xtr, Xva = feat.transform(Xtr_r, tr.accident_id), feat.transform(Xva_r, va.accident_id)
    ytr = T.accident_target(tr.target.to_numpy(), tr.accident_id.to_numpy()).to_numpy()
    yva, acc_va = va.target.to_numpy(), va.accident_id.to_numpy()

    rules = A.replicated_rules(rtr, tr, settings, assoc, A.REPL_SPLITS, A.REPL_MIN, settings["RANDOM_STATE"] + int(fold))
    F_kept = [f for f in A.rule_fields(rules[rules.kept]) if f in fields] or fields
    F_all = [f for f in A.rule_fields(rules) if f in fields] or fields
    rng_seed = settings["RANDOM_STATE"] * 1000 + int(fold)
    designs = {"full": [fields], "rule_kept": [F_kept], "rule_all": [F_all],
               "random_kept": A.random_fields(fields, len(F_kept), n_random, rng_seed),
               "random_all": A.random_fields(fields, len(F_all), n_random, rng_seed + 1)}
    rows = []
    for arm, sets in designs.items():
        per = []
        for S in sets:
            a, b = restrict(Xtr, S), restrict(Xva, S)
            model, score = score_arm(a, ytr, b, settings)
            m = T.both_units("accident", yva, acc_va, score, settings)
            per.append({"acc_roc_auc": m["acc_roc_auc"], "row_roc_auc": m["row_roc_auc"],
                        "acc_recall_at_fpr30": m["acc_recall_at_fpr30"], "n_leaves": model.n_leaves,
                        "n_fields": len(S), "n_columns": a.shape[1]})
        rows.append({"arm": arm, "fold": int(fold), **pd.DataFrame(per).mean().to_dict()})
    info = {"fold": int(fold), "n_rules_all": len(rules), "n_rules_kept": int(rules.kept.sum()),
            "F_kept": ";".join(F_kept), "F_all": ";".join(F_all), "n_F_kept": len(F_kept), "n_F_all": len(F_all)}
    print(f"fold {int(fold) + 1}: |F_kept|={len(F_kept)}, |F_all|={len(F_all)}, {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows), info


def paired(scores, a, b, metric="acc_roc_auc"):
    pa = scores[scores.arm == a].set_index("fold")[metric]
    pb = scores[scores.arm == b].set_index("fold")[metric]
    d = (pb - pa).dropna()
    return {"first": a, "second": b, "metric": metric, "mean_first": pa.mean(), "mean_second": pb.mean(),
            "diff": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)), "second_better": int((d > 0).sum()), "k": len(d)}


def main(run_name, folds=None, overwrite=False):
    out = ROOT / "outputs" / run_name
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} zaten var; yeni bir --run-name verin ya da --overwrite.")
    settings = deep_merge(E.load_settings(), {"CLASSIFICATION": {"imbalance_method": "class_weight",
                                                                  "class_weight": "balanced", "decision_threshold": 0.5}})
    raw, dev = T.load_development(settings)
    assoc = H.association_settings({"targets": [("target", "Serious")]})
    folds = sorted(dev.inner_fold.unique()) if folds is None else list(folds)
    parts = [run_fold(raw, dev, f, settings, assoc) for f in folds]
    scores = pd.concat([p[0] for p in parts], ignore_index=True)
    info = pd.DataFrame([p[1] for p in parts])
    summary = scores.groupby("arm").agg(["mean", "std"]).drop(columns="fold", level=0).reindex(ARMS)
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    pairs = pd.DataFrame([paired(scores, "full", "rule_kept"), paired(scores, "random_kept", "rule_kept"),
                          paired(scores, "full", "rule_all"), paired(scores, "random_all", "rule_all")])
    out.mkdir(parents=True, exist_ok=True)
    scores.round(5).to_csv(out / "fold_scores.csv", index=False)
    info.to_csv(out / "fold_fields.csv", index=False)
    summary.round(5).to_csv(out / "summary.csv")
    pairs.round(5).to_csv(out / "paired.csv", index=False)
    cfg = {"run_name": run_name, "folds": [int(f) for f in folds], "model": SPEC, "imbalance": "balanced",
           "repl_splits": A.REPL_SPLITS, "repl_min": A.REPL_MIN, "n_random": N_RANDOM,
           "split": str(T.SPLIT.relative_to(ROOT)), "holdout": "not used"}
    (out / "experiment_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    lines = [f"# Kaza düzeyinde kural güdümlü alan seçimi ({run_name})", "",
             "Split v2 development, 10 inner fold, kaza modeli sabit (CART-Gini, ccp_alpha=0.002, balanced; "
             "huseyin_tree_v2 accident kolunun seçimi). Kurallar her fold'da sadece eğitim kazalarından. Holdout kullanılmadı.", "",
             "| Kol | Ort. alan | ROC-AUC kaza | ROC-AUC satır | Yakalama @ %30 FPR (kaza) | Yaprak |", "|---|---|---|---|---|---|"]
    for arm in ARMS:
        r = summary.loc[arm]
        lines.append(f"| {ARM_TR[arm]} | {r.n_fields_mean:.1f} | {r.acc_roc_auc_mean:.3f} ± {r.acc_roc_auc_std:.3f} | "
                     f"{r.row_roc_auc_mean:.3f} ± {r.row_roc_auc_std:.3f} | {r.acc_recall_at_fpr30_mean:.3f} | {r.n_leaves_mean:.1f} |")
    lines += ["", "Ortalama ± std (10 fold). Rastgele kollar: fold başına 5 çekilişin ortalaması.", "",
              "## Eşleştirilmiş farklar (ROC-AUC kaza, ikinci − birinci)", "",
              "| Birinci | İkinci | Fark ± SH | İkincinin daha iyi olduğu fold |", "|---|---|---|---|"]
    for _, p in pairs.iterrows():
        lines.append(f"| {ARM_TR[p['first']]} | {ARM_TR[p.second]} | {p['diff']:+.4f} ± {p.se:.4f} | {p.second_better}/{p.k} |")
    lines += ["", "## Fold başına alanlar", "", "| Fold | Kural (tümü / tekrar eden) | F_kept | F_all |", "|---|---|---|---|"]
    for _, r in info.iterrows():
        lines.append(f"| {r.fold + 1} | {r.n_rules_all} / {r.n_rules_kept} | {r.n_F_kept} | {r.n_F_all} |")
    lines += ["", "## Yeniden üretme", "", "```", f"python experiments/accident_rule_selection.py --run-name {run_name}", "```"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{run_name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary[["n_fields_mean", "acc_roc_auc_mean", "acc_roc_auc_std", "n_leaves_mean"]].round(3))
    print(pairs.round(4).to_string())
    return summary, pairs, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="accident_rule_selection_v1")
    ap.add_argument("--folds", type=int, nargs="+")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    main(a.run_name, a.folds, a.overwrite)
