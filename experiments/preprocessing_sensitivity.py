"""
preprocessing_sensitivity.py - Onisleme kararlarinin sonuclara etkisi
=======================================================================
Ana ayar (config.py) ile bir kez tum adimlar calistirilir ("baseline").
Sonra her deneyde SADECE BIR onisleme ayari degistirilir ve siniflandirma
(+ gerekirse birliktelik kurallari) tekrar calistirilir. config.py degismez.

Calistirma (proje klasorunden):
    python experiments/preprocessing_sensitivity.py

Ciktilar:
    outputs/baseline/, outputs/pre_<deney>/          -> her deneyin tum sonuclari
    experiments/results/preprocessing_sensitivity.csv -> karsilastirma tablosu
    experiments/results/preprocessing_sensitivity.md  -> ayni tablo, rapora kopyalamak icin
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from main import run  # noqa: E402

RESULTS_DIR = ROOT / "experiments" / "results"
FATAL = "severity_original=Fatal injury"
SERIOUS = "target=Serious"

# Deneylerde parametre taramasi kapali: cv_summary'yi etkilemez, sadece sure ekler
NO_SWEEP = {"CLASSIFICATION": {"param_sweep": {"enabled": False}}}

# (run adi, aciklama, overrides, adimlar)
EXPERIMENTS = [
    ("pre_casualties_included", "drop_outcome_like_columns: False",
     {"PREPROCESSING": {"drop_outcome_like_columns": False}}, ["classify", "rules"]),
    ("pre_missing_mode", 'missing_strategy: "mode"',
     {"PREPROCESSING": {"missing_strategy": "mode"}}, ["classify"]),
    ("pre_missing_drop_rows", 'missing_strategy: "drop_rows"',
     {"PREPROCESSING": {"missing_strategy": "drop_rows"}}, ["classify"]),
    ("pre_rare_50", "rare_category_min_count: 50",
     {"PREPROCESSING": {"rare_category_min_count": 50}}, ["classify"]),
    ("pre_other_as_missing", "treat_other_as_missing: True",
     {"PREPROCESSING": {"treat_other_as_missing": True}}, ["classify"]),
    ("pre_merge_darkness", 'category_mapping: 3 karanlik turu -> "Darkness"',
     {"PREPROCESSING": {"category_mapping": {"Light_conditions": {
         "Darkness - lights lit": "Darkness", "Darkness - no lighting": "Darkness",
         "Darkness - lights unlit": "Darkness"}}}}, ["classify"]),
]

METRICS = {"macro_f1_mean": "macro_f1", "recall_Serious_mean": "recall_Serious",
           "precision_Serious_mean": "precision_Serious", "roc_auc_mean": "roc_auc"}


def _rows(run_name, change, res):
    data = res["data"]
    summary = res["classification"]["summary"]
    rules = res.get("association", {})
    out = []
    for _, r in summary.iterrows():
        row = {"experiment": run_name, "change": change, "model": r["model"],
               "rows": len(data.df), "features": len(data.feature_cols)}
        row.update({new: round(r[old], 3) for old, new in METRICS.items()})
        row["serious_rules"] = len(rules[SERIOUS]["rules"]) if SERIOUS in rules else ""
        row["fatal_rules"] = len(rules[FATAL]["rules"]) if FATAL in rules else ""
        out.append(row)
    return out


def main():
    rows = []
    res = run(run_name="baseline")   # ana ayar, tum adimlar
    rows += _rows("baseline", "- (ana ayar)", res)
    for name, change, overrides, steps in EXPERIMENTS:
        overrides = {**overrides, "CLASSIFICATION": NO_SWEEP["CLASSIFICATION"]}
        res = run(steps=steps, run_name=name, overrides=overrides)
        rows += _rows(name, change, res)

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "preprocessing_sensitivity.csv", index=False, encoding="utf-8-sig")
    md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)]
    (RESULTS_DIR / "preprocessing_sensitivity.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
