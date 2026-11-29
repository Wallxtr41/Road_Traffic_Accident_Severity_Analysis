"""
azra_tree_comparison.py - Budanmis CART (Gini / Entropy) ve C4.5 karsilastirmasi  (TASLAK, deney 5)
====================================================================================================
azra_tree_tuning.py'nin buldugu 1-SE degerleriyle budanmis modelleri kurar ve
config.py'deki budanmamis modellerle yan yana karsilastirir:
  * CART_gini_pruned    : tam agac + ccp_alpha (cost-complexity post-pruning)
  * CART_entropy_pruned : ayni, entropy kriteriyle
  * C45_pruned          : gain ratio + pessimistic error pruning (pruning_cf), derinlik siniri yok
Referans: config.py'deki CART_gini, CART_entropy (max_depth=6), C45_gain_ratio (budamasiz), Baseline.

TASLAK: Once azra_tree_tuning.py calistirilmali. Holdout eklenince ikisi de yeniden calistirilmali.

Calistirma (proje klasorunden):
    python experiments/azra_tree_comparison.py
Ciktilar:
    outputs/azra_draft_comparison/                      -> tum sonuclar, kurallar, grafikler, report.html
    experiments/results/azra_draft_tree_comparison.md   -> karsilastirma tablosu + en riskli kurallar
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from main import run  # noqa: E402

TUNING_DIR = ROOT / "outputs" / "azra_draft_tuning" / "03_classification"
RUN_NAME = "azra_draft_comparison"
RESULTS_DIR = ROOT / "experiments" / "results"
TUNED = ["CART_gini_pruned", "CART_entropy_pruned", "C45_pruned"]


def _one_se(tag: str):
    path = TUNING_DIR / f"best_{tag}.json"
    if not path.exists():
        sys.exit(f"{path} yok. Once 'python experiments/azra_tree_tuning.py' calistirin.")
    return json.loads(path.read_text(encoding="utf-8"))["one_se_value"]


def tuned_models() -> dict:
    return {
        "CART_gini_pruned": {"algorithm": "cart", "criterion": "gini", "max_depth": None, "min_samples_leaf": 1,
                             "ccp_alpha": _one_se("CART_gini_full_ccp_alpha")},
        "CART_entropy_pruned": {"algorithm": "cart", "criterion": "entropy", "max_depth": None,
                                "min_samples_leaf": 1, "ccp_alpha": _one_se("CART_entropy_full_ccp_alpha")},
        # CART'taki gibi: derinlik siniri yok, karmasikligi SADECE post-pruning belirler.
        # (Ayri ayri secilen max_depth + min_samples_leaf + pruning_cf birlikte uygulaninca agac fazla budaniyor.)
        "C45_pruned": {"algorithm": "c45", "max_depth": None, "min_samples_leaf": 20, "min_gain_ratio": 0.01,
                       "pruning_cf": _one_se("pruning_cf")},
    }


def _fmt(row, m):
    return f"{row[f'{m}_mean']:.3f} ± {row[f'{m}_std']:.3f}"


def main():
    models = tuned_models()
    res = run(steps=["classify"], run_name=RUN_NAME, overrides={"CLASSIFICATION": {
        "models": models, "param_sweep": {"enabled": False}}})
    summary = res["classification"]["summary"]
    metric = res["classification"]["selection_metric"]
    out = ROOT / "outputs" / RUN_NAME / "03_classification"

    lines = ["# CART vs C4.5 karsilastirmasi (TASLAK)", "",
             f"10-fold CV, ortalama ± std. Secim metrigi: **{metric}**. Budanmis modellerin parametreleri "
             "`azra_draft_tree_tuning.md`'deki 1-SE degerleridir. Holdout eklenince yeniden calistirilacak.", "",
             "| Model | Parametreler | ROC-AUC | PR-AUC | Macro F1 | Recall (Serious) | Precision (Serious) "
             "| Ort. derinlik | Ort. yaprak |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        spec = models.get(r["model"]) or res_spec(r["model"])
        params = ", ".join(f"{k}={v}" for k, v in spec.items() if k not in ("algorithm", "features"))
        name = f"**{r['model']}**" if r["model"] in TUNED else r["model"]
        lines.append(f"| {name} | {params} | {_fmt(r, 'roc_auc')} | {_fmt(r, 'pr_auc')} | {_fmt(r, 'macro_f1')} | "
                     f"{_fmt(r, 'recall_Serious')} | {_fmt(r, 'precision_Serious')} | "
                     f"{r['avg_tree_depth']:.1f} | {r['avg_n_leaves']:.1f} |")

    tests = pd.read_csv(out / "model_comparison_paired_ttest.csv")
    lines += ["", "## Eslestirilmis t-testi (en iyi model vs digerleri)", "",
              "Not: CV fold'lari egitim verisini paylastigi icin p-degerleri iyimserdir.", "",
              "| Metrik | En iyi | Karsilastirilan | Fark | p | Anlamli (0.05) |", "|---|---|---|---|---|---|"]
    for _, t in tests.iterrows():
        lines.append(f"| {t['metric']} | {t['best_model']} | {t['compared_to']} | {t['mean_difference']:+.4f} | "
                     f"{t['p_value']:.3g} | {'evet' if t['significant_at_0.05'] else 'hayir'} |")

    lines += ["", "## En riskli 5 kural (budanmis modeller, tum veriyle egitilmis son model)", ""]
    for name in TUNED:
        text = (out / "rules" / f"top_rules_{name}.txt").read_text(encoding="utf-8").splitlines()
        lines += [f"### {name}", "", "```", *text[:3 + 2 * 5], "```", ""]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "azra_draft_tree_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def res_spec(name: str) -> dict:
    """config.py'deki (budanmamis) modelin ayarlari; baseline icin bos."""
    import config
    return config.CLASSIFICATION["models"].get(name, {})


if __name__ == "__main__":
    main()
