"""
azra_tree_tuning.py - Karar agaclarinda budama / parametre taramasi  (KESIF)
=============================================================================
config.py'yi degistirmeden (overrides ile) su taramalari yapar:
  * CART (Gini)       : max_depth, min_samples_leaf  -> pre-pruning
  * CART tam agac     : ccp_alpha (Gini ve Entropy)   -> post-pruning (cost-complexity)
  * C4.5 (budamali)   : pruning_cf, max_depth, min_samples_leaf -> pessimistic error pruning
En iyi degerler secim metrigine gore (varsayilan ROC-AUC) secilir ve
outputs/<run>/03_classification/best_*.json dosyalarina yazilir.

KESIF: Tum veride CV yapilir; egitim vs CV egrileri overfitting'i gostermek icindir.
FINAL SECIM burada degil: experiments/azra_final_selection.py (ortak gelistirme kumesi).

Calistirma (proje klasorunden):
    python experiments/azra_tree_tuning.py                    # ROC-AUC ile
    python experiments/azra_tree_tuning.py --metric pr_auc    # baska secim metrigi
Ciktilar:
    outputs/azra_draft_tuning/                      -> taramalarin tum sonuclari ve grafikleri
    experiments/results/azra_draft_tree_tuning.md   -> en iyi degerlerin ozeti
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import run  # noqa: E402

RUN_NAME = "azra_draft_tuning"
RESULTS_DIR = ROOT / "experiments" / "results"

# Taramada kullanilan ek modeller (config.py'deki modellere eklenir)
EXTRA_MODELS = {
    # Tam buyutulmus CART: post-pruning (ccp_alpha) bu agaci budar
    "CART_gini_full": {"algorithm": "cart", "criterion": "gini", "max_depth": None, "min_samples_leaf": 1},
    "CART_entropy_full": {"algorithm": "cart", "criterion": "entropy", "max_depth": None, "min_samples_leaf": 1},
    # Derinlik siniri olmayan, pessimistic pruning ile budanan C4.5
    "C45_pruned": {"algorithm": "c45", "max_depth": None, "min_samples_leaf": 20, "min_gain_ratio": 0.01,
                   "pruning_cf": 0.25},
}

CCP_VALUES = [0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005]
SWEEPS = [
    {"model": "CART_gini", "param": "max_depth", "values": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]},
    {"model": "CART_gini", "param": "min_samples_leaf", "values": [1, 5, 10, 20, 50, 100, 200]},
    {"model": "CART_gini_full", "param": "ccp_alpha", "values": CCP_VALUES},
    {"model": "CART_entropy_full", "param": "ccp_alpha", "values": CCP_VALUES},
    {"model": "C45_pruned", "param": "pruning_cf", "values": [0.5, 0.25, 0.1, 0.05, 0.01]},
    {"model": "C45_pruned", "param": "max_depth", "values": [2, 3, 4, 5, 7, 10, None]},
    {"model": "C45_pruned", "param": "min_samples_leaf", "values": [5, 10, 20, 50, 100]},
]


def main(metric: str):
    run(steps=["classify"], run_name=RUN_NAME, overrides={"CLASSIFICATION": {
        "models": EXTRA_MODELS, "param_sweep": SWEEPS, "selection_metric": metric}})

    out = ROOT / "outputs" / RUN_NAME / "03_classification"
    best = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("best_*.json"))]
    lines = ["# Karar agaci ayar taramasi (KESIF / exploratory)", "",
             f"Tum veride 10-fold CV, secim metrigi **{metric}**. Bu tablo ve `param_sweep_*` grafikleri sadece "
             "overfitting'i gostermek icindir (egitim vs CV egrileri). **Final model secimi burada degil**, ortak "
             "gelistirme kumesinde yapildi: `experiments/results/azra_tree_selection.md`.", "",
             f"| Model | Parametre | En iyi deger | CV {metric} ± std | Ort. yaprak "
             f"| 1-SE degeri | 1-SE CV {metric} | 1-SE ort. yaprak |",
             "|---|---|---|---|---|---|---|---|"]
    for b in best:
        lines.append(f"| {b['model']} | {b['param']} | {b['best_value']} | {b[f'cv_{metric}']:.4f} ± "
                     f"{b[f'cv_{metric}_std']:.4f} | {b['avg_leaves']} | **{b['one_se_value']}** | "
                     f"{b[f'one_se_cv_{metric}']:.4f} | {b['one_se_avg_leaves']} |")
    lines += ["", "1-SE kurali (Breiman vd., 1984): en iyi skorun bir standart hatasi (std / sqrt(fold)) "
              "icinde kalan en basit (en az yaprakli) deger.", "",
              f"Tum tablolar ve grafikler: `outputs/{RUN_NAME}/03_classification/param_sweep_*`"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "azra_draft_tree_tuning.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="roc_auc", help="Secim metrigi (roc_auc, pr_auc, macro_f1 ...)")
    main(ap.parse_args().metric)
