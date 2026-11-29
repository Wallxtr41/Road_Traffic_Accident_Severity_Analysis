# Ece — Holdout, cross-validation and ROC evaluation

This experiment uses the existing models in `src/trees.py` and metrics in
`src/classification.py`. It adds files under `experiments/` and writes only to new
`outputs/ece_.../` directories. It does not modify config.py, requirements.txt,
raw data, existing source modules, baseline outputs or another contributor's runs.
Clustering and association analysis are not executed. Irem's imbalance and
threshold experiments can use the same split.

## 1. Prepare and share the split

Run from the project root:

```bash
python experiments/ece_evaluation.py --mode prepare --run-name ece_shared_split_v1
```

This command does not train a model. Using `config.RANDOM_STATE` (42), it creates
an 80% development / 20% final holdout split, stratified by the binary target.
Development rows also receive 10 inner-fold and 5 outer-fold assignments.
The inner-fold count defaults to `CLASSIFICATION["cv_folds"]`.

Share these two generated files together with Azra and Irem:

- `outputs/ece_shared_split_v1/splits.csv`
- `outputs/ece_shared_split_v1/splits.json`

`row_id` is the **zero-based row position in the unchanged raw CSV**, not an Excel
row number. Holdout rows are reserved for final testing and have both fold fields
set to -1. For inner fold `f`, validation rows have `partition=development` and
`inner_fold == f`; training rows are all other development rows.

```python
from pathlib import Path
from experiments.ece_evaluation import load_settings, load_plan
from src.data_loader import load_raw

settings = load_settings()
raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"]).reset_index(drop=True)
plan = load_plan(Path("outputs/ece_shared_split_v1/splits.csv"), raw, settings)
development = raw.iloc[plan.loc[plan.partition == "development", "row_id"]]
holdout = raw.iloc[plan.loc[plan.partition == "holdout", "row_id"]]
```

Split validation checks the raw file's SHA-256, row order, target mapping,
preprocessing policy and saved assignments. If the dataset changes, agree on a
new split; do not edit a fingerprint to force an incompatible split to load.

## 2. Development CV

```bash
python experiments/ece_evaluation.py --mode cv --run-name ece_development_cv_v1 --split-file outputs/ece_shared_split_v1/splits.csv
```

This mode trains and validates on development rows only. It never predicts or
scores the final holdout. Default candidates are the models in the current config.
It uses the current `src/trees.py` implementation, including Azra's changes after
integration.

Selection reads `CLASSIFICATION["selection_metric"]`, defaulting to `roc_auc`.
Candidates are ranked by the **mean development-fold ROC-AUC** by default, with
exact ties broken alphabetically by candidate name. Invalid metric names raise
`ValueError`. Other available metrics can be requested through CLASSIFICATION
overrides. `evaluation_config.json` and `selected_candidate.json` record the
actual summary key (for example `roc_auc_mean`); `cv_score` uses that same key.
Macro F1 remains a reported metric. Threshold selection is separate and must use
development data only. This script does not search thresholds; it uses
`CLASSIFICATION["decision_threshold"]` (currently 0.5).

`Serious` means Serious Injury + Fatal injury and is the positive class. `Slight`
is negative. Probability columns are aligned by class name.

| Output | Contents |
|---|---|
| `development_cv_scores.csv` | Per-candidate, per-fold metrics |
| `development_cv_summary.csv` | Fold means and sample standard deviations |
| `development_oof_predictions.csv` | Candidate, raw row ID, target and P(Serious) |
| `selected_candidate.json` | Candidate/settings selected using development CV |
| `development_oof/` | Selected candidate's OOF metrics, confusion matrix and ROC/PR plots |
| `evaluation_config.json` | Settings, candidate specs, versions and source hashes |

Metrics include precision, recall, positive-class F1, macro F1, ROC-AUC, average
precision (the existing metric key is `pr_auc`), accuracy and balanced accuracy.
Pooled OOF AUC differs from mean fold AUC; both are labeled separately.
Development OOF results for a CV-selected candidate may be optimistic and are
not final performance estimates. Nested CV evaluates the selection procedure.

## 3. Optional nested CV

```bash
python experiments/ece_evaluation.py --mode nested --run-name ece_nested_cv_v1 --split-file outputs/ece_shared_split_v1/splits.csv
```

Nested CV also uses **development rows only**. Each outer training portion has an
inner CV for candidate selection. The selected candidate is then evaluated on
that outer validation portion. Inner memberships, inner scores, selected
candidates and outer scores are saved; pooled outer predictions are in `pooled/`.
Fold standard deviation is not a confidence interval.

Supply complete candidate specifications with
`--candidates experiments/azra_candidates.json`. For example:

```json
{
  "cart_pruned": {
    "algorithm": "cart", "criterion": "gini", "max_depth": 6,
    "ccp_alpha": 0.001, "min_samples_leaf": 20
  }
}
```

Values above illustrate the format; they are not recommended or selected results.
Names can vary; algorithms must be `cart` or `c45`. Use a model factory version
supporting `pruning_cf` before supplying that parameter.
Nested CV evaluates selection within the supplied candidate set. It cannot
retroactively remove optimism from settings previously selected on the full data.
Place depth/pruning options inside the inner-CV candidate search.

## Training-only preprocessing

The original `main.run()` preprocesses all rows before CV. Rare-category membership
and missing-rate-based column removal are learned from data; this experiment learns
them separately on each training fold. `FoldPreprocessor` fits the existing
`preprocess()` on training rows and replays the deterministic transformations and
learned state on held-out rows. A runtime assertion checks that its training
transformation exactly matches the existing preprocessing output.

The locked policy remains unchanged: Missing is a category, casualty and
Number_of_casualties columns are excluded, and the same time/numeric bins,
missing-rate cutoff and rare-category cutoff apply. Only the rows used to learn
these decisions change. Scores can differ from the old baseline; that baseline
is not regenerated. OneHotEncoder is trained only on training rows; unseen
categories use the existing model behavior. Resampling applies only to training rows.

## 4. Final holdout after model and threshold decisions are fixed

```bash
python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 --split-file outputs/ece_shared_split_v1/splits.csv
```

This mode repeats development CV selection, fits the selected candidate on all
development rows and evaluates only that candidate plus a majority baseline on
the final holdout. Outputs are in `holdout/` and `holdout_baseline/`, including
predictions, P(Serious), metrics, confusion matrices, ROC/PR coordinates and plots.
`y_true_binary=1` means Serious+Fatal.

Do not tune model parameters or thresholds in response to this final score.
A new run name permits another execution technically, but repeated test-based
tuning removes the holdout's independence.

Irem can select a threshold on development validation/OOF predictions and supply
that fixed threshold without editing config.py:

```python
from experiments.ece_evaluation import run
run(run_name="ece_final_agreed_threshold", mode="final",
    split_file="outputs/ece_shared_split_v1/splits.csv",
    overrides={"CLASSIFICATION": {"decision_threshold": 0.4}})
```

0.4 is only an API example, not a selected threshold.
This experiment's `run(..., overrides=...)` accepts CLASSIFICATION overrides only.
It has its own runner rather than calling `main.run()` because it needs raw-row
splits and training-only preprocessing. Shared runs_comparison files are not written.

## Checks and output protection

```bash
python experiments/ece_evaluation_checks.py
```

- Run names must start with `ece_`; paths and other prefixes are rejected.
- Existing run directories cannot be overwritten. Use a new name for a new experiment.
- No new dependency is added; pinned requirements remain unchanged.
- Synthetic checks cover reproducible/disjoint splits, training-only preprocessing,
  positive-class metrics, fingerprints, holdout exclusion during CV/nested CV,
  the final workflow and overwrite prevention.

After integrating Azra's updated model, rerun checks and development CV with new
`ece_...` run names. Do not rerun the final holdout until decisions are fixed.

## Validation recorded on 29 November 2026

The original five synthetic check groups passed. The review update adds a sixth
group for selection defaults, overrides, tie handling and invalid metric names,
and checks that saved selection metadata matches the ranked metric. All pinned requirements were installed
without editing requirements.txt. Tests ran on Python 3.12; the team's installation
note refers to Python 3.11.

The input CSV was recovered from the earlier user-uploaded `RTA Dataset.csv.xls`,
which contains CSV data. Check its identity against the repository CSV using the
split's SHA-256 fingerprint. If it differs, agree on a fresh split using repository
data rather than forcing the saved split to load.

Prepared split: **9,852 development rows** (1,521 Serious, 8,331 Slight) and
**2,464 holdout rows** (380 Serious, 2,084 Slight).
Ten-fold CV was run on development rows with the original config models:

| Candidate | Macro F1 (fold mean) | Recall Serious | Precision Serious | ROC-AUC (fold mean) |
|---|---:|---:|---:|---:|
| CART Gini | 0.5332 | 0.4064 | 0.2163 | 0.5891 |
| CART Entropy | 0.5369 | 0.4037 | 0.2214 | 0.5893 |
| C4.5-style Gain Ratio | 0.5723 | 0.3728 | 0.2591 | 0.6125 |

These are **provisional development results**, not results for Azra's final tuned
models. Real-data final holdout evaluation was not run. Nested/final workflows
were tested on synthetic data; full real-data nested CV was not run.

## PR review update

The shared split is versioned at `outputs/ece_shared_split_v1/splits.csv` and
`splits.json`. Reuse these files rather than generating a new split per person.
Azra confirmed that the repository CSV reproduces the original split and
development table exactly. The real holdout remains unscored.

Main, including merged PR #4, was merged into `ece/evaluation`. Model selection
now follows the configurable ROC-AUC default in ordinary CV, every nested inner
CV, and the final workflow.


## Review validation (29 November 2026)

Main was merged into `ece/evaluation` after PR #4 was merged. Six synthetic check
groups pass against the updated tree/classification source modules and pinned
dependencies. Regression checks cover ROC-AUC default ranking, explicit metric
overrides, deterministic ties, invalid metrics, selection metadata and all four
execution modes. The development-only 10-fold CV was rerun with ROC-AUC selection.
The real holdout remains unscored. The shared split CSV and JSON are committed in
`outputs/ece_shared_split_v1/`; use those files directly rather than recreating or
exchanging separate copies. Existing output directories cannot be overwritten.
