"""
azra_final_selection.py - Karar agaci modeli secimi (CART vs C4.5, budama)
==========================================================================
Ece'nin ortak ayrimini (outputs/ece_shared_split_v1) ve degerlendirme akisini
(experiments/ece_evaluation.py) kullanir:
  * Sadece GELISTIRME kumesi (%80) kullanilir; holdout'a DOKUNULMAZ.
  * On isleme her fold'da sadece egitim satirlarindan ogrenilir.
  * Secim metrigi: CLASSIFICATION["selection_metric"] (varsayilan ROC-AUC).
  * 1-SE kurali (Breiman vd., 1984): en iyi ortalamanin bir standart hatasi
    (std / sqrt(fold)) icindeki EN BASIT (en az yaprakli) aday secilir.

Aday aileleri:
  * CART Gini / Entropy + cost-complexity post-pruning (ccp_alpha)
  * CART Gini + pre-pruning (max_depth)
  * C4.5-style (gain ratio) + pessimistic error pruning (pruning_cf)
  * config.py'deki budanmamis C4.5 (referans)

Calistirma (proje klasorunden):
    python experiments/azra_final_selection.py
Ciktilar:
    outputs/azra_selection/                         -> tum tablolar, grafikler, kurallar
    experiments/results/azra_tree_selection.md      -> rapor icin ozet
    experiments/azra_final_candidate.json           -> secilen model (final holdout icin)
Final holdout (ekip esik kararini verdikten sonra, BIR KEZ):
    python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 \
        --split-file outputs/ece_shared_split_v1/splits.csv --candidates experiments/azra_final_candidate.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ttest_rel  # noqa: E402

import ece_evaluation as E  # noqa: E402
from src.classification import _rules_on_original  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.utils import COLORS, set_plot_style  # noqa: E402

SPLIT = ROOT / "outputs" / "ece_shared_split_v1" / "splits.csv"
OUT = ROOT / "outputs" / "azra_selection"
RESULTS = ROOT / "experiments" / "results"
FINAL_JSON = ROOT / "experiments" / "azra_final_candidate.json"

CCP = [0.0, 0.0002, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005]
DEPTHS = [2, 3, 4, 5, 6, 8]
CFS = [0.5, 0.25, 0.1, 0.05, 0.01]


def _num(v) -> str:
    return str(v).replace(".", "p")


def candidate_grid() -> tuple[dict, dict]:
    """Doner: (aday adi -> model spec, aday adi -> (aile, parametre, deger))"""
    specs, meta = {}, {}
    for crit in ["gini", "entropy"]:
        for a in CCP:
            name = f"CART_{crit}_ccp_{_num(a)}"
            specs[name] = {"algorithm": "cart", "criterion": crit, "max_depth": None, "min_samples_leaf": 1,
                           "ccp_alpha": a}
            meta[name] = (f"CART {crit} + ccp_alpha", "ccp_alpha", a)
    for d in DEPTHS:
        name = f"CART_gini_depth_{d}"
        specs[name] = {"algorithm": "cart", "criterion": "gini", "max_depth": d, "min_samples_leaf": 20}
        meta[name] = ("CART gini + max_depth", "max_depth", d)
    for cf in CFS:
        name = f"C45_cf_{_num(cf)}"
        specs[name] = {"algorithm": "c45", "max_depth": None, "min_samples_leaf": 20, "min_gain_ratio": 0.01,
                       "pruning_cf": cf}
        meta[name] = ("C4.5 + pessimistic pruning", "pruning_cf", cf)
    specs["C45_unpruned_depth_5"] = {"algorithm": "c45", "max_depth": 5, "min_samples_leaf": 20,
                                     "min_gain_ratio": 0.01}
    meta["C45_unpruned_depth_5"] = ("C4.5 unpruned (config)", "max_depth", 5)
    return specs, meta


def one_se_choice(df: pd.DataFrame, key: str, k: int) -> tuple[str, str]:
    """df: aday satirlari (key_mean, key_std, n_leaves). Doner: (en iyi, 1-SE secimi)."""
    best = df[f"{key}_mean"].idxmax()
    se = df.loc[best, f"{key}_std"] / np.sqrt(k)
    within = df[df[f"{key}_mean"] >= df.loc[best, f"{key}_mean"] - se]
    return best, within["n_leaves"].idxmin()


def main():
    settings = E.load_settings()
    metric = settings["CLASSIFICATION"].get("selection_metric", "roc_auc")
    key = metric
    raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"]).reset_index(drop=True)
    plan = E.load_plan(SPLIT, raw, settings)
    dev_ids = plan.loc[plan.partition == "development", "row_id"].to_numpy()
    k = int(plan.loc[plan.partition == "development", "inner_fold"].nunique())
    specs, meta = candidate_grid()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidate_grid.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")

    # 1) Gelistirme CV (holdout kullanilmaz)
    scores, summary, _ = E.cross_validate_raw(raw, plan, specs, settings)

    # 2) Karmasiklik: her aday tum gelistirme verisiyle bir kez egitilir -> yaprak / derinlik
    dev = raw.iloc[dev_ids]
    prep = E.FoldPreprocessor(settings).fit(dev)
    Xdev = prep.transform(dev).reset_index(drop=True)
    ydev = E.target_labels(dev, settings).reset_index(drop=True)
    models, comp = {}, []
    for name, spec in specs.items():
        model, _, cols = E.fit_candidate(prep, dev, dev, spec, settings)
        models[name] = (model, cols)
        comp.append({"candidate": name, "n_leaves": model.n_leaves, "depth": model.depth})
    summary = summary.merge(pd.DataFrame(comp), on="candidate")
    summary["family"] = summary["candidate"].map(lambda c: meta[c][0])
    summary["param"] = summary["candidate"].map(lambda c: meta[c][1])
    summary["value"] = summary["candidate"].map(lambda c: meta[c][2])
    summary = summary.set_index("candidate")

    # 3) Secim: genel ve aile bazinda (en iyi + 1-SE)
    best, final = one_se_choice(summary, key, k)
    families = {}
    for fam, g in summary.groupby("family", sort=False):
        fb, fs = one_se_choice(g, key, k)
        families[fam] = {"best": fb, "one_se": fs}

    # 4) Aile kazananlari arasinda eslestirilmis t-testi (fold skorlari)
    pivot = scores.pivot(index="fold", columns="candidate", values=key)
    tests = []
    for fam, f in families.items():
        if f["one_se"] == final:
            continue
        t, p = ttest_rel(pivot[final], pivot[f["one_se"]])
        tests.append({"final": final, "compared_to": f["one_se"], "family": fam,
                      "mean_difference": pivot[final].mean() - pivot[f["one_se"]].mean(), "t": t, "p_value": p})
    tests = pd.DataFrame(tests)

    # 5) Kaydet
    cols = ["family", "param", "value", "n_leaves", "depth"] + [
        f"{m}_{s}" for m in [key, "pr_auc", "macro_f1", "recall_Serious", "precision_Serious", "accuracy"]
        for s in ["mean", "std"] if f"{m}_{s}" in summary]
    summary[cols].sort_values(f"{key}_mean", ascending=False).round(4).to_csv(OUT / "dev_cv_summary.csv")
    scores.round(4).to_csv(OUT / "dev_cv_scores.csv", index=False)
    tests.round(4).to_csv(OUT / "paired_ttests.csv", index=False)
    selection = {"selection_metric": metric, "rule": "1-SE (simplest within one standard error of the best)",
                 "cv_folds": k, "best_by_metric": best, "final": final, "final_spec": specs[final],
                 "families": families}
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2, default=str), encoding="utf-8")
    FINAL_JSON.write_text(json.dumps({final: specs[final]}, indent=2), encoding="utf-8")

    # 6) Yorumlama: aile kazananlarinin kurallari ve degisken onemleri (gelistirme verisi)
    for fam, f in families.items():
        name = f["one_se"]
        model, mcols = models[name]
        rules = _rules_on_original(model, Xdev[mcols], ydev, "Serious")
        rate = (ydev == "Serious").mean()
        rules["lift_vs_overall"] = rules["Serious_rate"] / rate
        rules = rules.sort_values(["Serious_rate", "support_n"], ascending=False)
        rules.round(4).to_csv(OUT / f"rules_{name}.csv", index=False)
        model.feature_importance().rename("importance").round(4).to_csv(OUT / f"importance_{name}.csv")

    _plot(summary, key, final, k)
    _write_markdown(summary, families, final, best, tests, key, k, models, Xdev, ydev)


def _plot(summary, key, final, k):
    set_plot_style()
    groups = [("CART gini + ccp_alpha", "ccp_alpha"), ("CART entropy + ccp_alpha", "ccp_alpha"),
              ("CART gini + max_depth", "max_depth"), ("C4.5 + pessimistic pruning", "pruning_cf")]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 3.8), sharey=True)
    for ax, (fam, param) in zip(axes, groups):
        g = summary[summary["family"] == fam].sort_values("value")
        x = np.arange(len(g))
        se = g[f"{key}_std"] / np.sqrt(k)
        ax.errorbar(x, g[f"{key}_mean"], yerr=se, marker="o", color=COLORS["series"][0], capsize=3)
        for i, (name, n) in enumerate(zip(g.index, g["n_leaves"])):
            ax.annotate(f"{n}", (i, g[f"{key}_mean"].iloc[i]), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, color=COLORS["muted"])
            if name == final:
                ax.scatter([i], [g[f"{key}_mean"].iloc[i]], s=120, facecolor="none",
                           edgecolor=COLORS["series"][1], linewidth=2, zorder=5, label="final (1-SE)")
        ax.set_xticks(x, [f"{v:g}" for v in g["value"]], rotation=45)
        ax.set(xlabel=param, title=fam)
        if final in g.index:
            ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel(f"Development CV {key} (± 1 SE)")
    fig.suptitle("Model selection on the development set (numbers above points = leaves)", fontweight="bold",
                 y=1.04)
    fig.savefig(OUT / "selection_curves.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def _fmt(r, m):
    return f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}"


def _write_markdown(summary, families, final, best, tests, key, k, models, Xdev, ydev):
    s = summary
    lines = ["# Decision tree model selection (development set)", "",
             f"Shared split `outputs/ece_shared_split_v1` — development set only ({len(ydev):,} rows), "
             f"{k}-fold CV with fold-level preprocessing. **The holdout set was not used.**", "",
             f"Selection metric: **{key}**. Rule: **1-SE** — the simplest candidate (fewest leaves) whose mean "
             f"is within one standard error (std / √{k}) of the best mean (Breiman et al., 1984).", "",
             f"- Best mean {key}: `{best}` ({s.loc[best, f'{key}_mean']:.4f}, {s.loc[best, 'n_leaves']} leaves)",
             f"- **Final model (1-SE): `{final}`** ({s.loc[final, f'{key}_mean']:.4f}, "
             f"{s.loc[final, 'n_leaves']} leaves, depth {s.loc[final, 'depth']})", "",
             "## Best candidate per family (1-SE)", "",
             "| Family | Candidate | Leaves | Depth | ROC-AUC | PR-AUC | Macro F1 | Recall (Serious) "
             "| Precision (Serious) |", "|---|---|---|---|---|---|---|---|---|"]
    for fam, f in families.items():
        r = s.loc[f["one_se"]]
        name = f"**{f['one_se']}**" if f["one_se"] == final else f["one_se"]
        lines.append(f"| {fam} | {name} | {r['n_leaves']} | {r['depth']} | {_fmt(r, 'roc_auc')} | "
                     f"{_fmt(r, 'pr_auc')} | {_fmt(r, 'macro_f1')} | {_fmt(r, 'recall_Serious')} | "
                     f"{_fmt(r, 'precision_Serious')} |")
    lines += ["", f"Recall / precision / macro F1 use the default threshold 0.5; the threshold is chosen "
              "separately on the development set (threshold analysis).", "",
              f"## Paired t-test on fold {key} (final vs other family winners)", "",
              "Folds share training data, so p-values are optimistic.", "",
              "| Compared to | Mean difference | p | Significant (0.05) |", "|---|---|---|---|"]
    for t in tests.itertuples(index=False):
        lines.append(f"| {t.compared_to} | {t.mean_difference:+.4f} | {t.p_value:.3g} | "
                     f"{'yes' if t.p_value < 0.05 else 'no'} |")
    lines += ["", "## All candidates", "", f"| Candidate | Leaves | {key} | Macro F1 |", "|---|---|---|---|"]
    for name, r in s.sort_values(f"{key}_mean", ascending=False).iterrows():
        lines.append(f"| {name} | {r['n_leaves']} | {_fmt(r, key)} | {_fmt(r, 'macro_f1')} |")
    lines += ["", "## Highest-risk rules (family winners, fitted on the full development set, support ≥ 30)", ""]
    rate = (ydev == "Serious").mean()
    for fam, f in families.items():
        rules = pd.read_csv(OUT / f"rules_{f['one_se']}.csv")
        top = rules[rules["support_n"] >= 30].head(5)
        lines += [f"### {f['one_se']} ({fam})", "", f"Overall Serious rate: {rate:.1%}", "", "```"]
        for i, r in enumerate(top.itertuples(index=False), 1):
            lines.append(f"{i}. IF {r.rule}\n   THEN Serious rate = {r.Serious_rate:.1%} "
                         f"(n = {r.support_n}, lift = {r.lift_vs_overall:.2f})")
        lines += ["```", ""]
    lines += ["Figure: `outputs/azra_selection/selection_curves.png`. "
              "Full tables: `outputs/azra_selection/`.", "",
              "Next: after the threshold is agreed, evaluate the final model ONCE on the holdout:", "",
              "```bash", "python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 "
              "--split-file outputs/ece_shared_split_v1/splits.csv --candidates experiments/azra_final_candidate.json",
              "```"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "azra_tree_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    try:  # Windows konsolunda ozel karakterler (√, ±) hata vermesin
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    main()
