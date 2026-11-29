# Exploratory analysis for model evaluation

The raw dataset contains 12,316 rows and 32 columns. The shared development split contains 9,852 rows. All figures and tables below use that split.

Serious + Fatal accounts for **1,521 records (15.4%)**. An always-Slight classifier would reach 84.6% accuracy with zero Serious recall. Report positive-class precision and recall alongside ROC-AUC and F1.

Missingness includes blank cells and the team's configured unknown/NA markers. The model handles retained missing values as a category and learns preprocessing inside each training fold. Some highly incomplete fields describe casualties. Consult the locked preprocessing settings for exclusions.

| Column | Missing records | Missing share |
|---|---:|---:|
| Service_year_of_vehicle | 5,416 | 55.0% |
| Age_band_of_casualty | 3,548 | 36.0% |
| Casualty_severity | 3,548 | 36.0% |
| Casualty_class | 3,548 | 36.0% |
| Sex_of_casualty | 3,548 | 36.0% |
| Defect_of_vehicle | 3,543 | 36.0% |
| Work_of_casuality | 2,547 | 25.9% |

## Light conditions

| Category | Records | Serious + Fatal | Share |
|---|---:|---:|---:|
| Daylight | 7,059 | 1,054 | 14.9% |
| Darkness - lights lit | 2,602 | 417 | 16.0% |
| Darkness - no lighting | 157 | 43 | 27.4% |
| Darkness - lights unlit | 34 | 7 | 20.6% |

## Road surface conditions

| Category | Records | Serious + Fatal | Share |
|---|---:|---:|---:|
| Dry | 7,483 | 1,159 | 15.5% |
| Wet or damp | 2,311 | 359 | 15.5% |
| Snow | 57 | 3 | 5.3% |
| Flood over 3cm. deep | 1 | 0 | 0.0% |

These are descriptive rates. Small groups can have unstable percentages, and group differences do not establish causation.

![Development split overview](ece_eda_overview.png)

Reproduce from the repository root with a fresh output path:

```bash
python experiments/ece_eda.py --data "data/RTA Dataset.csv" --split outputs/ece_shared_split_v1/splits.csv --out outputs/ece_eda_v1
```
