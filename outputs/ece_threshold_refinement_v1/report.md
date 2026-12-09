# Balanced-model threshold refinement

Development OOF predictions from PR #8, commit bc659500d4dc2cc966b6028b54bb497bbaae8196.
Model CART_gini_ccp_0p001 uses balanced class weights. The grid covers 0.400 to 0.600 in steps of 0.005.
All 9,852 row IDs, labels and fold assignments match the shared development split.
The 0.5 confusion matrix reproduces PR #8 exactly. Saved OOF probabilities are reused.

| Threshold | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.400 | 0.1732 | 0.8172 | 0.2858 | 1243 | 5933 | 278 |
| 0.425 | 0.1756 | 0.7890 | 0.2873 | 1200 | 5634 | 321 |
| 0.450 | 0.1803 | 0.7311 | 0.2892 | 1112 | 5057 | 409 |
| 0.475 | 0.1911 | 0.6016 | 0.2900 | 915 | 3874 | 606 |
| 0.500 | 0.2163 | 0.4661 | 0.2955 | 709 | 2569 | 812 |
| 0.525 | 0.2388 | 0.4050 | 0.3004 | 616 | 1964 | 905 |
| 0.530 | 0.2427 | 0.3964 | 0.3010 | 603 | 1882 | 918 |
| 0.550 | 0.2460 | 0.3813 | 0.2990 | 580 | 1778 | 941 |
| 0.575 | 0.2526 | 0.3642 | 0.2983 | 554 | 1639 | 967 |
| 0.600 | 0.2534 | 0.3577 | 0.2966 | 544 | 1603 | 977 |

## Exploratory selection

A recall target of 60% is an example for discussion with the team.
The highest precision satisfying that target within this grid occurs at threshold 0.475, with precision 0.1911, recall 0.6016 and F1 0.2900.
The highest pooled F1 in this grid occurs at threshold 0.530, with F1 0.3010.

These development scores support threshold selection. The final holdout supplies the performance estimate after the team fixes the operating point.
Weighted tree probabilities depend on class weighting. Threshold choice represents a precision/recall tradeoff.
The CSV also records fold means and standard deviations. The table above uses pooled OOF metrics.

## Reproduce

```bash
python experiments/ece_threshold_refinement.py --oof outputs/irem_imbalance_threshold_v2/development_oof_predictions.csv --split outputs/ece_shared_split_v1/splits.csv --out outputs/ece_threshold_refinement_v1
```

The source OOF file is supplied by PR #8. Use a fresh output directory for each run.
