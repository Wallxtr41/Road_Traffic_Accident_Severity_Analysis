"""Ece: shared holdout, training-only CV selection, metrics and ROC/PR curves.

Run from the project root. No existing config, source module or result is edited.
See experiments/ece_evaluation.md for the prepare -> select -> final-test workflow.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as C
from src.classification import compute_metrics, model_features, predict_labels, resample
from src.data_loader import load_raw
from src.preprocessing import (
    TARGET, SEVERITY_ORIGINAL, apply_category_mapping, bin_numeric, fix_typos,
    make_target, preprocess, recode_hidden_missing, time_to_period,
)
from src.trees import make_model
from src.utils import deep_merge


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_settings(overrides=None):
    """Experiment overrides affect CLASSIFICATION only; locked settings stay intact."""
    overrides = overrides or {}
    if set(overrides) - {"CLASSIFICATION"}:
        raise ValueError("Only CLASSIFICATION overrides are allowed; PREPROCESSING stays locked.")
    names = ["DATA_PATH", "OUTPUT_DIR", "RANDOM_STATE", "TARGET_COLUMN", "TARGET_MODE",
             "TARGET_MAPPING", "POSITIVE_CLASS", "PREPROCESSING", "CLASSIFICATION"]
    settings = deep_merge({n: getattr(C, n) for n in names}, overrides)
    if settings["TARGET_MODE"] != "binary" or settings["POSITIVE_CLASS"] != "Serious":
        raise ValueError("This experiment requires the agreed binary target: Serious+Fatal vs Slight.")
    p = settings["PREPROCESSING"]
    strategies = [p["missing_strategy"], *(p.get("missing_strategy_per_column") or {}).values()]
    if "drop_rows" in strategies:
        raise ValueError("Shared row IDs require row-preserving preprocessing; drop_rows is not supported.")
    if not p.get("drop_outcome_like_columns") or p.get("missing_strategy") != "category":
        raise ValueError("Expected locked policy: outcome-like columns dropped; missing = category.")
    return settings


def target_labels(raw, settings):
    clean = fix_typos(raw) if settings["PREPROCESSING"].get("fix_typos", True) else raw
    return make_target(clean[settings["TARGET_COLUMN"]], settings["TARGET_MODE"], settings["TARGET_MAPPING"])


class FoldPreprocessor:
    """Fit existing preprocessing on training rows, replay that state on held-out rows.

    Same settings and deterministic transformations as src.preprocessing. Missing-rate
    column removal, imputation values and rare-category membership come ONLY from fit.
    Unknown validation/test categories are left for the model's unknown-category handling.
    """

    def __init__(self, settings):
        self.settings = copy.deepcopy(settings)

    def _fixed(self, raw):
        s = self.settings
        p = s["PREPROCESSING"]
        df = fix_typos(raw) if p.get("fix_typos", True) else raw.copy()
        include = p.get("include_columns")
        if include:
            df = df[[c for c in df if c in include or c == s["TARGET_COLUMN"]]]
        df, _ = apply_category_mapping(df, p.get("category_mapping") or {})
        df = df.drop(columns=[s["TARGET_COLUMN"]])
        if "Time" in df:
            if p.get("time_bins"):
                df["Time_period"] = time_to_period(df["Time"], p["time_bins"])
            df = df.drop(columns=["Time"])
        for col, (edges, labels) in (p.get("numeric_bins") or {}).items():
            if col in df:
                df[col] = bin_numeric(df[col], edges, labels)
        df, _ = recode_hidden_missing(df, list(df), p["hidden_missing_tokens"],
                                     p.get("treat_other_as_missing", False))
        return df

    def fit(self, raw):
        s = self.settings
        data = preprocess(raw, s["TARGET_COLUMN"], s["TARGET_MODE"], s["TARGET_MAPPING"], s["PREPROCESSING"])
        if len(data.df) != len(raw):
            raise ValueError("Preprocessing changed row count; shared split would become invalid.")
        self.columns_ = list(data.feature_cols)
        self.rare_ = data.report["rare_categories_grouped"]
        self.dropped_ = data.report["dropped_columns"]
        fixed = self._fixed(raw)
        self.fill_ = {}
        p = s["PREPROCESSING"]
        for col in self.columns_:
            strategy = (p.get("missing_strategy_per_column") or {}).get(col, p["missing_strategy"])
            if strategy == "category":
                self.fill_[col] = p["missing_label"]
            elif strategy == "mode":
                modes = fixed[col].mode()
                if modes.empty:
                    raise ValueError("No training mode for " + col)
                self.fill_[col] = modes.iloc[0]
            else:
                raise ValueError("Unsupported missing strategy: " + strategy)
        # Guard against divergence from the project's locked preprocessing.
        pd.testing.assert_frame_equal(self.transform(raw).reset_index(drop=True),
                                      data.X.reset_index(drop=True), check_dtype=False)
        return self

    def transform(self, raw):
        df = self._fixed(raw).loc[:, self.columns_].copy()
        p = self.settings["PREPROCESSING"]
        for col in self.columns_:
            df[col] = df[col].fillna(self.fill_[col])
            rare_values = set(self.rare_.get(col, {}))
            if rare_values:
                df.loc[df[col].astype(str).isin(rare_values), col] = p.get("rare_label", "Rare")
        return df.astype(str)

    def state(self):
        return {"features": self.columns_, "dropped_columns": self.dropped_,
                "fill_values": self.fill_, "rare_categories": self.rare_}


def make_plan(raw, settings, test_size=0.2, inner_folds=None, outer_folds=5):
    """Raw, zero-based row positions are stable IDs for the unchanged input CSV."""
    y = target_labels(raw, settings).reset_index(drop=True)
    seed = int(settings["RANDOM_STATE"])
    inner_folds = int(inner_folds or settings["CLASSIFICATION"]["cv_folds"])
    if inner_folds < 2 or outer_folds < 2:
        raise ValueError("CV fold counts must be at least 2.")
    development, holdout = train_test_split(np.arange(len(raw)), test_size=test_size,
                                           stratify=y, random_state=seed)
    development, holdout = np.sort(development), np.sort(holdout)
    plan = pd.DataFrame({"row_id": np.arange(len(raw)), "target": y,
                         "partition": "holdout", "inner_fold": -1, "outer_fold": -1})
    plan.loc[development, "partition"] = "development"
    for col, k in [("inner_fold", inner_folds), ("outer_fold", outer_folds)]:
        if y.iloc[development].value_counts().min() < k:
            raise ValueError("Too few minority rows for " + str(k) + " folds.")
        splitter = StratifiedKFold(k, shuffle=True, random_state=seed)
        for fold, (_, val) in enumerate(splitter.split(development, y.iloc[development])):
            plan.loc[development[val], col] = fold
    return plan


def plan_metadata(raw, settings, plan):
    return {"dataset_sha256": sha256_file(settings["DATA_PATH"]), "n_rows": len(raw),
            "target_column": settings["TARGET_COLUMN"], "target_mode": settings["TARGET_MODE"],
            "positive_class": settings["POSITIVE_CLASS"],
            "target_mapping": settings["TARGET_MAPPING"][settings["TARGET_MODE"]],
            "preprocessing_sha256": fingerprint(settings["PREPROCESSING"]),
            "split_sha256": fingerprint(plan.to_dict(orient="list")),
            "random_state": settings["RANDOM_STATE"],
            "row_id_definition": "zero-based row position in the unchanged raw CSV"}


def load_plan(path, raw, settings):
    path = Path(path)
    plan = pd.read_csv(path)
    expected = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    required = ["row_id", "target", "partition", "inner_fold", "outer_fold"]
    if list(plan.columns) != required or not np.array_equal(plan.row_id, np.arange(len(raw))):
        raise ValueError("Split rows/columns do not match the raw data.")
    y = target_labels(raw, settings).reset_index(drop=True)
    if not np.array_equal(plan.target, y) or set(plan.partition) != {"development", "holdout"}:
        raise ValueError("Split target labels or partition are invalid.")
    dev = plan.partition == "development"
    if (plan.loc[dev, ["inner_fold", "outer_fold"]] < 0).any().any() or not (
        plan.loc[~dev, ["inner_fold", "outer_fold"]] == -1).all().all():
        raise ValueError("Invalid fold membership.")
    if plan_metadata(raw, settings, plan) != expected:
        raise ValueError("Split fingerprint mismatch: input, preprocessing or split changed.")
    return plan


def candidates_from(settings, candidate_specs=None):
    specs = copy.deepcopy(candidate_specs if candidate_specs is not None else settings["CLASSIFICATION"]["models"])
    if not specs or not isinstance(specs, dict):
        raise ValueError("Supply at least one named model specification.")
    for name, spec in specs.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or spec.get("algorithm", "cart") not in {"cart", "c45"}:
            raise ValueError("Invalid candidate name or algorithm: " + str(name))
    return specs


def fit_candidate(prep, train, valid, spec, settings):
    cfg = settings["CLASSIFICATION"]
    Xtr, Xval = prep.transform(train), prep.transform(valid)
    cols = model_features(spec, cfg, list(Xtr))
    ytr = target_labels(train, settings).reset_index(drop=True)
    Xtr = Xtr[cols].reset_index(drop=True)
    method = cfg["imbalance_method"]
    Xfit, yfit = resample(Xtr, ytr, method, cfg.get("sampling_ratio", 1.0),
                         np.random.default_rng(settings["RANDOM_STATE"]))
    cw = cfg.get("class_weight", "balanced") if method == "class_weight" else None
    model = make_model(spec, class_weight=cw, random_state=settings["RANDOM_STATE"]).fit(Xfit, yfit)
    proba = model.predict_proba(Xval[cols])
    aligned = np.column_stack([proba[:, list(model.classes_).index(c)] for c in ["Slight", "Serious"]])
    return model, aligned, cols


def metrics(y, proba, settings):
    return compute_metrics(y, proba, np.array(["Slight", "Serious"]), "Serious",
                           settings["CLASSIFICATION"]["decision_threshold"], True)


def selection_key(settings):
    return str(settings["CLASSIFICATION"].get("selection_metric", "roc_auc")) + "_mean"


def rank_candidates(summary, settings):
    key = selection_key(settings)
    if key not in summary.columns:
        raise ValueError("Unknown selection_metric '" + str(settings["CLASSIFICATION"].get("selection_metric", "roc_auc")) + "'")
    return summary.reset_index().sort_values([key, "candidate"],
                                            ascending=[False, True], kind="stable")


def cross_validate_raw(raw, plan, candidates, settings):
    """Validation rows never determine preprocessing or model fitting."""
    rows, predictions = [], []
    dev = plan.partition == "development"
    for fold in sorted(plan.loc[dev, "inner_fold"].unique()):
        train_ids = plan.loc[dev & (plan.inner_fold != fold), "row_id"].to_numpy()
        val_ids = plan.loc[dev & (plan.inner_fold == fold), "row_id"].to_numpy()
        train, valid = raw.iloc[train_ids], raw.iloc[val_ids]
        prep = FoldPreprocessor(settings).fit(train)
        for name, spec in candidates.items():
            print("CV fold", int(fold) + 1, "candidate", name, flush=True)
            _, proba, _ = fit_candidate(prep, train, valid, spec, settings)
            y = target_labels(valid, settings)
            rows.append({"candidate": name, "fold": int(fold), **metrics(y, proba, settings)})
            predictions.append(pd.DataFrame({"candidate": name, "row_id": val_ids,
                                             "fold": int(fold), "target": y.to_numpy(),
                                             "p_serious": proba[:, 1]}))
    scores = pd.DataFrame(rows)
    columns = [c for c in scores if c not in {"candidate", "fold"}]
    summary = scores.groupby("candidate", sort=True)[columns].agg(["mean", "std"])
    summary.columns = [a + "_" + b for a, b in summary.columns]
    summary = rank_candidates(summary, settings)
    return scores, summary, pd.concat(predictions, ignore_index=True)


def save_evaluation(y, proba, row_ids, name, settings, out):
    out.mkdir(parents=True, exist_ok=True)
    classes = np.array(["Slight", "Serious"])
    threshold = settings["CLASSIFICATION"]["decision_threshold"]
    pred = predict_labels(proba, classes, "Serious", threshold, True)
    result = metrics(y, proba, settings)
    pd.DataFrame({"row_id": row_ids, "target": np.asarray(y), "y_true_binary": (np.asarray(y) == "Serious").astype(int),
                  "prediction": pred, "p_serious": proba[:, 1]}).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame([{"model": name, "threshold": threshold, **result}]).to_csv(out / "metrics.csv", index=False)
    cm = confusion_matrix(y, pred, labels=classes)
    pd.DataFrame(cm, index=["true_Slight", "true_Serious"],
                 columns=["pred_Slight", "pred_Serious"]).to_csv(out / "confusion_matrix.csv")
    (out / "classification_report.txt").write_text(
        classification_report(y, pred, labels=list(classes), digits=4, zero_division=0), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes,
           xlabel="Predicted class", ylabel="Actual class", title=name + ": confusion matrix")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)
    binary = (np.asarray(y) == "Serious").astype(int)
    fpr, tpr, thresholds = roc_curve(binary, proba[:, 1])
    pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds}).to_csv(out / "roc_points.csv", index=False)
    precision, recall, pr_thresholds = precision_recall_curve(binary, proba[:, 1])
    pd.DataFrame({"precision": precision, "recall": recall,
                  "threshold": np.r_[pr_thresholds, np.nan]}).to_csv(out / "pr_points.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    axes[0].plot(fpr, tpr, label="AUC = " + format(result["roc_auc"], ".3f"))
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC: " + name,
                xlim=(0, 1), ylim=(0, 1))
    axes[1].plot(recall, precision, label="Average precision = " + format(result["pr_auc"], ".3f"))
    axes[1].axhline(binary.mean(), linestyle="--", color="gray", label="Positive prevalence")
    axes[1].set(xlabel="Recall (Serious+Fatal)", ylabel="Precision", title="Precision-recall",
                xlim=(0, 1), ylim=(0, 1))
    for ax in axes:
        ax.legend(fontsize=8); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(out / "roc_pr_curves.png", dpi=150); plt.close(fig)
    return result


def nested_cv(raw, plan, candidates, settings, out):
    """Nested CV on DEVELOPMENT only. Final holdout remains untouched."""
    rows, pooled = [], []
    dev_plan = plan[plan.partition == "development"]
    for outer in sorted(dev_plan.outer_fold.unique()):
        tr = dev_plan.loc[dev_plan.outer_fold != outer, "row_id"].to_numpy()
        te = dev_plan.loc[dev_plan.outer_fold == outer, "row_id"].to_numpy()
        train = raw.iloc[tr].reset_index(drop=True)
        inner = pd.DataFrame({"row_id": np.arange(len(train)), "partition": "development", "inner_fold": -1})
        k = int(plan.loc[plan.partition == "development", "inner_fold"].max()) + 1
        y = target_labels(train, settings)
        if y.value_counts().min() < k:
            raise ValueError("Too few minority records in an outer training fold.")
        assignments = []
        for f, (_, vi) in enumerate(StratifiedKFold(k, shuffle=True, random_state=settings["RANDOM_STATE"]).split(train, y)):
            inner.loc[vi, "inner_fold"] = f
            assignments.extend({"row_id": int(tr[i]), "inner_fold": f} for i in vi)
        fold_dir = out / ("outer_" + str(outer)); fold_dir.mkdir()
        pd.DataFrame(assignments).to_csv(fold_dir / "inner_membership.csv", index=False)
        scores, summary, _ = cross_validate_raw(train, inner, candidates, settings)
        scores.to_csv(fold_dir / "inner_scores.csv", index=False)
        summary.to_csv(fold_dir / "inner_summary.csv", index=False)
        winner = str(summary.iloc[0]["candidate"])
        prep = FoldPreprocessor(settings).fit(raw.iloc[tr])
        _, prob, _ = fit_candidate(prep, raw.iloc[tr], raw.iloc[te], candidates[winner], settings)
        write_json(fold_dir / "preprocessing_state.json", prep.state())
        result = save_evaluation(target_labels(raw.iloc[te], settings), prob, te, winner, settings, fold_dir)
        rows.append({"outer_fold": int(outer), "selected_candidate": winner, **result})
        pooled.append(pd.DataFrame({"row_id": te, "p_serious": prob[:, 1]}))
    table = pd.DataFrame(rows); table.to_csv(out / "nested_cv_scores.csv", index=False)
    table.drop(columns=["outer_fold", "selected_candidate"]).agg(["mean", "std"]).to_csv(out / "nested_cv_summary.csv")
    preds = pd.concat(pooled).sort_values("row_id")
    prob = np.column_stack([1 - preds.p_serious, preds.p_serious])
    save_evaluation(target_labels(raw.iloc[preds.row_id], settings), prob, preds.row_id.to_numpy(),
                    "Nested CV selection procedure (pooled outer predictions)", settings, out / "pooled")


def run(run_name="ece_evaluation", mode="prepare", overrides=None, candidate_specs=None,
        split_file=None, test_size=0.2, inner_folds=None, outer_folds=5):
    if not re.fullmatch(r"ece_[A-Za-z0-9_-]+", run_name):
        raise ValueError("Run name must start with ece_ and contain only letters, numbers, _ or -.")
    if mode not in {"prepare", "cv", "nested", "final"}:
        raise ValueError("Unknown mode: " + mode)
    settings = load_settings(overrides)
    raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"]).reset_index(drop=True)
    plan = load_plan(split_file, raw, settings) if split_file else make_plan(raw, settings, test_size, inner_folds, outer_folds)
    if mode != "prepare" and split_file is None:
        raise ValueError("First prepare and share a split; evaluation modes require --split-file.")
    out = Path(settings["OUTPUT_DIR"]) / run_name
    out.mkdir(parents=True, exist_ok=False)  # Never overwrite any prior run.
    plan.to_csv(out / "splits.csv", index=False)
    write_json(out / "splits.json", plan_metadata(raw, settings, plan))
    distribution = plan.groupby(["partition", "target"]).size().rename("count").reset_index()
    distribution["share"] = distribution["count"] / distribution.groupby("partition")["count"].transform("sum")
    distribution.to_csv(out / "split_distribution.csv", index=False)
    candidate_specs = candidates_from(settings, candidate_specs)
    versions = {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scikit-learn", "scipy", "matplotlib"]}
    write_json(out / "evaluation_config.json", {"mode": mode, "created_at": datetime.now(timezone.utc).isoformat(),
               "settings": settings, "candidates": candidate_specs, "versions": versions,
               "selection_metric": selection_key(settings), "tie_break": "candidate name ascending",
               "source_hashes": {n: sha256_file(ROOT / n) for n in
                    ["config.py", "requirements.txt", "src/trees.py", "src/preprocessing.py", "src/classification.py"]}})
    if mode == "prepare":
        print(distribution.to_string(index=False))
        print("Share", out / "splits.csv", "and splits.json with Azra and Irem.")
        return out
    dev_ids = plan.loc[plan.partition == "development", "row_id"].to_numpy()
    if mode == "nested":
        nested_cv(raw, plan, candidate_specs, settings, out)
    else:
        scores, summary, oof = cross_validate_raw(raw, plan, candidate_specs, settings)
        scores.to_csv(out / "development_cv_scores.csv", index=False)
        summary.to_csv(out / "development_cv_summary.csv", index=False)
        oof.to_csv(out / "development_oof_predictions.csv", index=False)
        winner = str(summary.iloc[0]["candidate"])
        write_json(out / "selected_candidate.json", {"candidate": winner, "spec": candidate_specs[winner],
                   "selection_metric": selection_key(settings), "cv_score": float(summary.iloc[0][selection_key(settings)]),
                   "threshold": settings["CLASSIFICATION"]["decision_threshold"]})
        chosen = oof[oof.candidate == winner].sort_values("row_id")
        save_evaluation(chosen.target, np.column_stack([1 - chosen.p_serious, chosen.p_serious]),
                        chosen.row_id.to_numpy(), winner + " (development OOF)", settings, out / "development_oof")
        if mode == "final":
            te = plan.loc[plan.partition == "holdout", "row_id"].to_numpy()
            # No tuning or threshold search is performed on these held-out rows.
            prep = FoldPreprocessor(settings).fit(raw.iloc[dev_ids])
            _, prob, cols = fit_candidate(prep, raw.iloc[dev_ids], raw.iloc[te], candidate_specs[winner], settings)
            write_json(out / "final_preprocessing_state.json", prep.state())
            write_json(out / "final_features.json", cols)
            save_evaluation(target_labels(raw.iloc[te], settings), prob, te, winner, settings, out / "holdout")
            # Majority baseline learns natural development prevalence, never resampled prevalence.
            base = make_model({"algorithm": "baseline"}).fit(raw.iloc[dev_ids], target_labels(raw.iloc[dev_ids], settings))
            p = base.predict_proba(raw.iloc[te])
            aligned = np.column_stack([p[:, list(base.classes_).index(c)] for c in ["Slight", "Serious"]])
            save_evaluation(target_labels(raw.iloc[te], settings), aligned, te, "Majority baseline", settings,
                            out / "holdout_baseline")
        print(summary.to_string(index=False))
    print("Saved:", out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "cv", "nested", "final"], default="prepare")
    parser.add_argument("--run-name", default="ece_evaluation")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--inner-folds", type=int)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--candidates", type=Path, help="Optional JSON: candidate name -> full model spec")
    args = parser.parse_args()
    specs = json.loads(args.candidates.read_text(encoding="utf-8")) if args.candidates else None
    run(run_name=args.run_name, mode=args.mode, candidate_specs=specs, split_file=args.split_file,
        test_size=args.test_size, inner_folds=args.inner_folds, outer_folds=args.outer_folds)
