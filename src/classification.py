"""
classification.py - Karar agaclariyla siddet tahmini ve degerlendirme
======================================================================
Akis:
  1. Stratified k-fold CV: her fold'da
       a) SADECE egitim kismina dengesizlik yontemi uygulanir (class_weight /
          undersample / oversample)  -> test verisine dokunulmaz (leakage yok)
       b) model egitilir, test kisminda olasiliklar tahmin edilir
  2. Metrikler: fold bazinda (ortalama +/- std) ve tum out-of-fold tahminler uzerinden
  3. Modeller arasi eslestirilmis t-testi (fold skorlari uzerinden)
  4. Esik (threshold) analizi, ROC ve Precision-Recall egrileri
  5. Parametre taramasi (overfitting analizi; varsayilan max_depth)
  6. Tum veriyle son model -> kurallar, degisken onemleri, agac gorseli

Ciktilar: outputs/<RUN_NAME>/classification/
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold

from .preprocessing import TARGET, ProcessedData
from .trees import CartModel, make_model
from .utils import (COLORS, header, log, save_fig, save_json, save_table, save_text, select_features,
                    set_plot_style)


# -----------------------------------------------------------------------------
# Dengesizlik: yeniden ornekleme (sadece egitim verisine!)
# -----------------------------------------------------------------------------
def resample(X: pd.DataFrame, y: pd.Series, method: str, ratio: float, rng: np.random.Generator):
    """undersample: cogunluk sinif(lar)ini azalt; oversample: azinlik sinif(lar)ini cogalt.
    ratio = hedeflenen (azinlik / cogunluk) orani. 1.0 -> siniflar esit."""
    if method not in ("undersample", "oversample"):
        return X, y
    counts = y.value_counts()
    idx_parts = []
    for cls, n in counts.items():
        cls_idx = np.flatnonzero(y.values == cls)
        if method == "undersample":
            target_n = int(min(n, round(counts.min() / ratio)))
            chosen = rng.choice(cls_idx, size=target_n, replace=False)
        else:
            target_n = int(max(n, round(counts.max() * ratio)))
            extra = rng.choice(cls_idx, size=target_n - n, replace=True) if target_n > n else np.array([], int)
            chosen = np.concatenate([cls_idx, extra])
        idx_parts.append(chosen)
    idx = rng.permutation(np.concatenate(idx_parts))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


# -----------------------------------------------------------------------------
# Metrikler
# -----------------------------------------------------------------------------
def predict_labels(proba, classes, positive_class, threshold, binary):
    if binary:
        pos = list(classes).index(positive_class)
        neg = classes[1 - pos]
        return np.where(proba[:, pos] >= threshold, positive_class, neg)
    return np.asarray(classes)[proba.argmax(axis=1)]


def compute_metrics(y_true, proba, classes, positive_class, threshold, binary) -> dict:
    y_true = np.asarray(y_true)
    y_pred = predict_labels(proba, classes, positive_class, threshold, binary)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if binary:
        pos = list(classes).index(positive_class)
        yb = (y_true == positive_class).astype(int)
        m.update({
            f"recall_{positive_class}": recall_score(y_true, y_pred, pos_label=positive_class, zero_division=0),
            f"precision_{positive_class}": precision_score(y_true, y_pred, pos_label=positive_class, zero_division=0),
            f"f1_{positive_class}": f1_score(y_true, y_pred, pos_label=positive_class, zero_division=0),
            "roc_auc": roc_auc_score(yb, proba[:, pos]) if len(np.unique(yb)) > 1 else np.nan,
            "pr_auc": average_precision_score(yb, proba[:, pos]) if yb.any() else np.nan,
        })
    else:
        for c in classes:
            m[f"recall_{c}"] = recall_score(y_true, y_pred, labels=[c], average="macro", zero_division=0)
        try:
            m["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=list(classes))
        except ValueError:
            m["roc_auc"] = np.nan
    return m


# -----------------------------------------------------------------------------
# Cross-validation
# -----------------------------------------------------------------------------
def cross_validate(model_spec, X, y, classes, settings, positive_class, binary, random_state,
                   return_train_scores=False):
    skf = StratifiedKFold(n_splits=settings["cv_folds"], shuffle=True, random_state=random_state)
    rng = np.random.default_rng(random_state)
    method = settings["imbalance_method"]
    cw = _class_weight(settings)
    oof = np.zeros((len(X), len(classes)))
    fold_rows, train_rows = [], []
    for fold, (tr, te) in enumerate(skf.split(X, y), start=1):
        Xtr, ytr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
        Xtr_res, ytr_res = resample(Xtr, ytr, method, settings.get("sampling_ratio", 1.0), rng)
        model = make_model(model_spec, class_weight=cw, random_state=random_state).fit(Xtr_res, ytr_res)
        proba = _align(model.predict_proba(X.iloc[te]), model.classes_, classes)
        oof[te] = proba
        fm = compute_metrics(y.iloc[te], proba, classes, positive_class, settings["decision_threshold"], binary)
        fm.update({"fold": fold, "tree_depth": model.depth, "n_leaves": model.n_leaves})
        fold_rows.append(fm)
        if return_train_scores:
            ptr = _align(model.predict_proba(Xtr), model.classes_, classes)
            train_rows.append(compute_metrics(ytr, ptr, classes, positive_class,
                                              settings["decision_threshold"], binary))
    return oof, pd.DataFrame(fold_rows), pd.DataFrame(train_rows)


def _class_weight(settings):
    """imbalance_method = "class_weight" ise kullanilacak agirliklar ("balanced" veya {sinif: agirlik})."""
    if settings["imbalance_method"] != "class_weight":
        return None
    return settings.get("class_weight", "balanced")


def model_features(spec: dict, settings: dict, available) -> list[str]:
    """Bir modelin kullanacagi ozellikler: modelin kendi 'features' ayari varsa o,
    yoksa CLASSIFICATION['features'] (o da yoksa tum ozellikler)."""
    fspec = spec.get("features") if spec.get("features") is not None else settings.get("features")
    return select_features(available, fspec, where=f"CLASSIFICATION / {spec.get('algorithm', '')}")


def _align(proba, model_classes, classes):
    """Olasilik sutunlarini ortak sinif sirasina getirir."""
    out = np.zeros((proba.shape[0], len(classes)))
    for i, c in enumerate(model_classes):
        out[:, list(classes).index(c)] = proba[:, i]
    return out


# -----------------------------------------------------------------------------
# Ana fonksiyon
# -----------------------------------------------------------------------------
def run_classification(data: ProcessedData, settings: dict, positive_class: str, target_mode: str,
                       random_state: int, out_dir) -> dict:
    header("CLASSIFICATION - Decision trees")
    set_plot_style()
    X, y = data.X, data.y
    classes = np.array(sorted(str(c) for c in y.unique()))
    binary = target_mode == "binary"
    thr = settings["decision_threshold"]
    log(f"Target mode: {target_mode} | classes: {[str(c) for c in classes]} | imbalance: {settings['imbalance_method']}"
        f" | CV folds: {settings['cv_folds']}" + (f" | threshold: {thr}" if binary else ""))

    models = dict(settings["models"])
    if settings.get("include_baseline", True):
        models = {"Baseline_majority": {"algorithm": "baseline"}, **models}

    summary_rows, all_folds, oof_store, feat_rows = [], [], {}, []
    for name, spec in models.items():
        cols = model_features(spec, settings, data.feature_cols)
        feat_rows.append({"model": name, "n_features": len(cols), "features": ", ".join(cols)})
        log(f"  -> {name} ({len(cols)} features) ...")
        oof, folds, _ = cross_validate(spec, X[cols], y, classes, settings, positive_class, binary, random_state)
        oof_store[name] = oof
        folds.insert(0, "model", name)
        all_folds.append(folds)
        pooled = compute_metrics(y, oof, classes, positive_class, thr, binary)
        metric_cols = [c for c in folds.columns if c not in ("model", "fold", "tree_depth", "n_leaves")]
        row = {"model": name, "n_features": len(cols)}
        for mcol in metric_cols:
            row[f"{mcol}_mean"] = folds[mcol].mean()
            row[f"{mcol}_std"] = folds[mcol].std(ddof=1)
        row["avg_tree_depth"] = folds["tree_depth"].mean()
        row["avg_n_leaves"] = folds["n_leaves"].mean()
        summary_rows.append(row)

        # Out-of-fold tahminlerle classification report + confusion matrix
        y_pred = predict_labels(oof, classes, positive_class, thr, binary)
        rep = classification_report(y, y_pred, labels=list(classes), digits=3, zero_division=0)
        cm = pd.DataFrame(confusion_matrix(y, y_pred, labels=classes),
                          index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
        save_text(f"{name} (out-of-fold predictions, threshold={thr})\n\n{rep}\nConfusion matrix:\n{cm}\n\n"
                  f"Pooled metrics: {pd.Series(pooled).round(4).to_dict()}",
                  out_dir / "reports" / f"report_{name}.txt")
        save_table(cm, out_dir / "reports" / f"confusion_matrix_{name}.csv", index=True)
        _plot_confusion(cm, name, out_dir / "figures" / f"confusion_matrix_{name}.png")

    summary = pd.DataFrame(summary_rows)
    folds_df = pd.concat(all_folds, ignore_index=True)
    metric = _selection_metric(settings, summary)
    save_table(pd.DataFrame(feat_rows), out_dir / "features_used_per_model.csv")
    save_table(summary.round(4), out_dir / "cv_summary.csv")
    save_table(folds_df.round(4), out_dir / "cv_per_fold_metrics.csv")

    # --- Okunabilir ozet tablo: mean +/- std ---
    key_metrics = (["macro_f1", f"recall_{positive_class}", f"precision_{positive_class}", "roc_auc", "pr_auc",
                    "accuracy"] if binary else ["macro_f1", "balanced_accuracy", "roc_auc", "accuracy"]
                   + [f"recall_{c}" for c in classes])
    pretty = summary[["model", "n_features"]].copy()
    for m in key_metrics:
        if f"{m}_mean" in summary:
            pretty[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
    pretty["avg_depth"] = summary["avg_tree_depth"].round(1)
    pretty["avg_leaves"] = summary["avg_n_leaves"].round(1)
    save_table(pretty, out_dir / "cv_summary_readable.csv")
    log("\nCross-validation results (mean ± std over folds):\n" + pretty.to_string(index=False))

    # --- Istatistiksel karsilastirma: eslestirilmis t-testi ---
    tests = _paired_tests(folds_df, ["macro_f1", "roc_auc"])
    save_table(tests, out_dir / "model_comparison_paired_ttest.csv")
    log("\nPaired t-tests on fold scores (note: CV folds share training data, so p-values are optimistic):\n"
        + tests.to_string(index=False))

    # --- Esik analizi, ROC, PR ---
    if binary:
        pos = list(classes).index(positive_class)
        thr_tables = []
        for name, oof in oof_store.items():
            t = _threshold_table(y, oof[:, pos], positive_class, settings["threshold_grid"])
            t.insert(0, "model", name)
            thr_tables.append(t)
        save_table(pd.concat(thr_tables).round(4), out_dir / "threshold_analysis.csv")
        best = summary.loc[summary["model"] != "Baseline_majority"].sort_values(f"{metric}_mean").iloc[-1]["model"]
        _plot_threshold(pd.concat(thr_tables), best, positive_class, out_dir / "figures" / "threshold_tradeoff.png")
        _plot_roc_pr(y, oof_store, pos, positive_class, out_dir / "figures")

    # --- Overfitting: parametre taramasi (tek sozluk veya sozluk listesi) ---
    sweeps = settings.get("param_sweep") or []
    sweeps = [sweeps] if isinstance(sweeps, dict) else list(sweeps)
    sweeps = [s for s in sweeps if s and s.get("enabled", True)]
    params = [s.get("param", "max_depth") for s in sweeps]
    for sweep in sweeps:
        if sweep.get("model") not in settings["models"]:
            log(f"  ! param_sweep.model '{sweep.get('model')}' CLASSIFICATION['models'] icinde yok, tarama atlandi")
            continue
        spec = settings["models"][sweep["model"]]
        cols = model_features(spec, settings, data.feature_cols)
        # Ayni parametre birden fazla modelde taraniyorsa dosya adina model adi eklenir
        tag = sweep.get("param", "max_depth")
        if params.count(tag) > 1:
            tag = f"{sweep['model']}_{tag}"
        _param_sweep(sweep, settings, metric, tag, X[cols], y, classes, positive_class, binary, random_state,
                     out_dir)

    # --- Tum veriyle son modeller: kurallar ve degisken onemi ---
    _final_models(settings, X, y, classes, positive_class, random_state, out_dir)
    return {"summary": summary, "folds": folds_df, "oof": oof_store, "selection_metric": metric}


# -----------------------------------------------------------------------------
# Yardimci analizler
# -----------------------------------------------------------------------------
def _selection_metric(settings, summary) -> str:
    """Model / parametre secimi icin kullanilacak metrik (varsayilan: roc_auc).
    Gecerli adlar cv_summary.csv'deki '<metrik>_mean' sutunlaridir."""
    metric = settings.get("selection_metric", "roc_auc")
    if f"{metric}_mean" not in summary:
        valid = [c[:-5] for c in summary.columns if c.endswith("_mean")]
        raise ValueError(f"selection_metric '{metric}' gecersiz. Secenekler: {valid}")
    log(f"\nSelection metric (model / parameter choice): {metric}")
    return metric


def _paired_tests(folds_df, metrics):
    rows = []
    names = list(dict.fromkeys(folds_df["model"]))
    for metric in metrics:
        if metric not in folds_df:
            continue
        means = folds_df.groupby("model")[metric].mean()
        best = means.drop("Baseline_majority", errors="ignore").idxmax()
        for other in names:
            if other == best:
                continue
            a = folds_df.loc[folds_df["model"] == best].sort_values("fold")[metric].values
            b = folds_df.loc[folds_df["model"] == other].sort_values("fold")[metric].values
            t, p = ttest_rel(a, b)
            rows.append({"metric": metric, "best_model": best, "compared_to": other,
                         "mean_difference": round(a.mean() - b.mean(), 4), "t_stat": round(float(t), 3),
                         "p_value": float(p), "significant_at_0.05": bool(p < 0.05)})
    return pd.DataFrame(rows)


def _threshold_table(y, p_pos, positive_class, grid):
    yb = (np.asarray(y) == positive_class)
    rows = []
    for t in grid:
        pred = p_pos >= t
        tp, fp = (pred & yb).sum(), (pred & ~yb).sum()
        fn = (~pred & yb).sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"threshold": t, "precision": prec, "recall": rec, "f1": f1,
                     "flagged_share": pred.mean(), "true_positives": int(tp), "false_positives": int(fp)})
    return pd.DataFrame(rows)


def _param_sweep(sweep, settings, metric, tag, X, y, classes, positive_class, binary, random_state, out_dir):
    """Bir modelin TEK bir parametresini farkli degerlerle dener; egitim ve CV skorlarini karsilastirir.
    En iyi deger secim metrigine (metric) gore belirlenir ve best_<tag>.json'a yazilir."""
    param = sweep.get("param", "max_depth")
    log(f"\nParameter sweep: {sweep['model']} / {param} (overfitting analysis, selection by {metric}) ...")
    base_spec = settings["models"][sweep["model"]]
    metrics = list(dict.fromkeys([metric, "macro_f1", "roc_auc"]))
    rows = []
    for v in sweep["values"]:
        spec = {**base_spec, param: v}
        _, folds, train = cross_validate(spec, X, y, classes, settings, positive_class, binary, random_state,
                                         return_train_scores=True)
        row = {param: "None" if v is None else v}
        for m in metrics:
            row[f"train_{m}"] = train[m].mean()
            row[f"cv_{m}"] = folds[m].mean()
            row[f"cv_{m}_std"] = folds[m].std(ddof=1)
        row.update({"avg_depth": folds["tree_depth"].mean(), "avg_leaves": folds["n_leaves"].mean()})
        rows.append(row)
    df = pd.DataFrame(rows)
    save_table(df.round(4), out_dir / f"param_sweep_{tag}.csv")
    log(df.round(3).to_string(index=False))

    best_i = int(df[f"cv_{metric}"].idxmax())
    # 1-SE kurali (Breiman vd., 1984): en iyi skorun 1 standart hatasi icindeki EN BASIT model
    se = df[f"cv_{metric}_std"][best_i] / np.sqrt(settings["cv_folds"])
    within = df[df[f"cv_{metric}"] >= df[f"cv_{metric}"][best_i] - se]
    se_i = int(within["avg_leaves"].idxmin())
    best = {"model": sweep["model"], "param": param, "selection_metric": metric,
            "best_value": sweep["values"][best_i], f"cv_{metric}": round(float(df[f"cv_{metric}"][best_i]), 4),
            f"cv_{metric}_std": round(float(df[f"cv_{metric}_std"][best_i]), 4),
            "avg_leaves": round(float(df["avg_leaves"][best_i]), 1),
            "one_se_value": sweep["values"][se_i], f"one_se_cv_{metric}": round(float(df[f"cv_{metric}"][se_i]), 4),
            "one_se_avg_leaves": round(float(df["avg_leaves"][se_i]), 1)}
    save_json(best, out_dir / f"best_{tag}.json")
    log(f"  -> best {param} by CV {metric}: {best['best_value']} | 1-SE rule (simplest): {best['one_se_value']}")

    titles = {"macro_f1": "Macro F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 3.8))
    x = np.arange(len(df))
    for ax, m in zip(axes, metrics):
        title = titles.get(m, m)
        ax.plot(x, df[f"train_{m}"], marker="o", color=COLORS["series"][0], label="Training folds")
        ax.plot(x, df[f"cv_{m}"], marker="o", color=COLORS["series"][1], label="Validation folds (CV)")
        bi = int(df[f"cv_{m}"].idxmax())
        ha = "left" if bi == 0 else "right" if bi == len(df) - 1 else "center"   # kenarda tasmasin
        ax.annotate(f"best CV: {param} = {df[param][bi]}", (bi, df[f"cv_{m}"][bi]),
                    textcoords="offset points", xytext=(0, -18), ha=ha, fontsize=8, color=COLORS["muted"])
        ax.set_xticks(x, df[param].astype(str))
        ax.set_xlabel(param)
        ax.set_ylabel(title)
        ax.set_title(f"{title}: training vs validation" + (" (selection metric)" if m == metric else ""))
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(f"Overfitting analysis - {sweep['model']} / {param}", fontweight="bold", y=1.04)
    save_fig(fig, out_dir / "figures" / f"param_sweep_{tag}.png")


def _final_models(settings, X, y, classes, positive_class, random_state, out_dir):
    """Her modeli TUM veriyle egitir (dengesizlik yontemiyle) ve yorumlanabilir ciktilar uretir."""
    rng = np.random.default_rng(random_state)
    method = settings["imbalance_method"]
    cw = _class_weight(settings)
    Xr_all, yr = resample(X, y, method, settings.get("sampling_ratio", 1.0), rng)
    overall_rate = (y == positive_class).mean()
    for name, spec in settings["models"].items():
        cols = model_features(spec, settings, list(X.columns))
        model = make_model(spec, class_weight=cw, random_state=random_state).fit(Xr_all[cols], yr)
        # Kurallar her zaman ORIJINAL veri uzerindeki gercek oranlarla raporlanir
        rules = _rules_on_original(model, X[cols], y, positive_class)
        rules["lift_vs_overall"] = rules[f"{positive_class}_rate"] / overall_rate
        rules = rules.sort_values([f"{positive_class}_rate", "support_n"], ascending=False)
        save_table(rules.round(4), out_dir / "rules" / f"all_leaves_{name}.csv")
        top = rules[rules["support_n"] >= settings.get("min_rule_support", 30)].head(settings["n_rules_to_report"])
        lines = [f"{name}: top {len(top)} highest-risk leaves (support >= {settings.get('min_rule_support', 30)})",
                 f"Overall {positive_class} rate: {overall_rate:.1%}", ""]
        for i, r in enumerate(top.itertuples(index=False), 1):
            lines.append(f"{i:2d}. IF {r.rule}\n    THEN {positive_class} rate = {getattr(r, f'{positive_class}_rate'):.1%}"
                         f"  (n = {r.support_n}, lift = {r.lift_vs_overall:.2f})")
        save_text("\n".join(lines), out_dir / "rules" / f"top_rules_{name}.txt")

        imp = model.feature_importance()
        save_table(imp.rename("importance").reset_index().rename(columns={"index": "feature"}).round(4),
                   out_dir / "feature_importance" / f"importance_{name}.csv")
        _plot_importance(imp, name, out_dir / "figures" / f"feature_importance_{name}.png")
        if isinstance(model, CartModel):
            _plot_tree(model, name, settings.get("plot_tree_depth", 3), out_dir / "figures" / f"tree_{name}.png")
        used = imp[imp > 0]
        log(f"  Final {name}: depth={model.depth}, leaves={model.n_leaves}, top features: "
            + (", ".join(used.head(3).index) if len(used) else "none (the tree made no split)"))


def _rules_on_original(model, X, y, positive_class):
    """Kural oranlarini orijinal (yeniden orneklenmemis) veri uzerinden hesaplar."""
    if isinstance(model, CartModel):
        Xe = model.encoder.transform(X)
        model._train_leaves = model.tree.apply(Xe)
        model._train_y = np.asarray(y)
        return model.rules(positive_class)
    # C4.5: yapraklardaki sayilari orijinal veriyle yeniden hesapla
    codes = model._encode(X)
    yv = np.asarray(y)

    def recount(node, idx):
        node["n"] = len(idx)
        node["counts"] = np.array([(yv[idx] == c).sum() for c in model.classes_])
        if node["children"] is None:
            return
        vals = codes[idx, node["feature"]]
        for v, child in node["children"].items():
            recount(child, idx[vals == v])

    recount(model.root, np.arange(len(X)))
    return model.rules(positive_class)


# -----------------------------------------------------------------------------
# Grafikler
# -----------------------------------------------------------------------------
def _model_colors(names):
    cols, i = {}, 0
    for n in names:
        if n == "Baseline_majority":
            cols[n] = COLORS["neutral"]
        else:
            cols[n] = COLORS["series"][i % len(COLORS["series"])]
            i += 1
    return cols


def _plot_roc_pr(y, oof_store, pos, positive_class, fig_dir):
    yb = (np.asarray(y) == positive_class).astype(int)
    colors = _model_colors(oof_store)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, oof in oof_store.items():
        ls = "--" if name == "Baseline_majority" else "-"
        fpr, tpr, _ = roc_curve(yb, oof[:, pos])
        auc = roc_auc_score(yb, oof[:, pos])
        axes[0].plot(fpr, tpr, ls, color=colors[name], label=f"{name} (AUC {auc:.3f})")
        if name == "Baseline_majority":
            continue  # sabit skorlu modelin PR egrisi anlamsiz; yerine prevalans cizgisi cizilir
        prec, rec, _ = precision_recall_curve(yb, oof[:, pos])
        ap = average_precision_score(yb, oof[:, pos])
        axes[1].plot(rec, prec, ls, color=colors[name], label=f"{name} (AP {ap:.3f})")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves")
    axes[1].axhline(yb.mean(), color=COLORS["neutral"], lw=1.5, ls="--",
                    label=f"No-skill baseline (prevalence {yb.mean():.1%})")
    axes[1].set_ylim(0, 1.02)
    axes[1].set(xlabel=f"Recall ({positive_class})", ylabel="Precision", title="Precision-Recall curves")
    for ax in axes:
        ax.legend(fontsize=8, loc="best")
    save_fig(fig, fig_dir / "roc_pr_curves.png")


def _plot_threshold(thr_df, model, positive_class, path):
    t = thr_df[thr_df["model"] == model]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(t["threshold"], t["recall"], marker="o", color=COLORS["series"][0], label="Recall")
    ax.plot(t["threshold"], t["precision"], marker="o", color=COLORS["series"][1], label="Precision")
    ax.plot(t["threshold"], t["f1"], marker="o", color=COLORS["series"][2], label="F1")
    ax.set(xlabel=f"Decision threshold on P({positive_class})", ylabel="Score",
           title=f"Threshold trade-off - {model}")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    save_fig(fig, path)


def _plot_confusion(cm: pd.DataFrame, name, path):
    fig, ax = plt.subplots(figsize=(3.6 + 0.5 * len(cm), 3.2 + 0.4 * len(cm)))
    vals = cm.values
    ax.imshow(vals, cmap="Blues")
    ax.grid(False)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:,}", ha="center", va="center",
                    color="white" if vals[i, j] > vals.max() * 0.6 else COLORS["text"])
    ax.set_xticks(range(len(cm.columns)), [c.replace("pred_", "") for c in cm.columns])
    ax.set_yticks(range(len(cm.index)), [c.replace("true_", "") for c in cm.index])
    ax.set(xlabel="Predicted", ylabel="Actual", title=name)
    save_fig(fig, path)


def _plot_importance(imp: pd.Series, name, path, top=12):
    imp = imp[imp > 0].head(top).iloc[::-1]
    if imp.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(imp) + 1.2))
    ax.barh(imp.index, imp.values, color=COLORS["series"][0], height=0.65)
    ax.set_xlabel("Importance (share of total impurity reduction)")
    ax.set_title(f"Feature importance - {name}")
    ax.grid(axis="y", visible=False)
    save_fig(fig, path)


def _plot_tree(model: CartModel, name, depth, path):
    from sklearn.tree import plot_tree
    fig, ax = plt.subplots(figsize=(28, 9))
    plot_tree(model.tree, max_depth=depth, feature_names=model.onehot_names, class_names=list(model.classes_),
              filled=False, impurity=False, proportion=True, fontsize=7, ax=ax)
    ax.set_title(f"{name} (top {depth} levels)")
    save_fig(fig, path)
