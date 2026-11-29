# CART vs C4.5 karsilastirmasi (TASLAK)

10-fold CV, ortalama ± std. Secim metrigi: **roc_auc**. Budanmis modellerin parametreleri `azra_draft_tree_tuning.md`'deki 1-SE degerleridir. Holdout eklenince yeniden calistirilacak.

| Model | Parametreler | ROC-AUC | PR-AUC | Macro F1 | Recall (Serious) | Precision (Serious) | Ort. derinlik | Ort. yaprak |
|---|---|---|---|---|---|---|---|---|
| Baseline_majority |  | 0.500 ± 0.000 | 0.154 ± 0.000 | 0.458 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.0 | 1.0 |
| CART_gini | criterion=gini, max_depth=6, min_samples_leaf=20, min_samples_split=2, ccp_alpha=0.0 | 0.609 ± 0.021 | 0.230 ± 0.016 | 0.546 ± 0.027 | 0.429 ± 0.083 | 0.231 ± 0.023 | 6.0 | 39.4 |
| CART_entropy | criterion=entropy, max_depth=6, min_samples_leaf=20, ccp_alpha=0.0 | 0.607 ± 0.028 | 0.231 ± 0.019 | 0.546 ± 0.026 | 0.431 ± 0.090 | 0.232 ± 0.024 | 6.0 | 34.0 |
| C45_gain_ratio | max_depth=5, min_samples_leaf=20, min_gain_ratio=0.01 | 0.626 ± 0.019 | 0.247 ± 0.020 | 0.583 ± 0.017 | 0.391 ± 0.033 | 0.274 ± 0.025 | 5.0 | 115.8 |
| **CART_gini_pruned** | criterion=gini, max_depth=None, min_samples_leaf=1, ccp_alpha=0.001 | 0.619 ± 0.023 | 0.228 ± 0.017 | 0.566 ± 0.025 | 0.404 ± 0.117 | 0.260 ± 0.030 | 7.9 | 14.0 |
| **CART_entropy_pruned** | criterion=entropy, max_depth=None, min_samples_leaf=1, ccp_alpha=0.001 | 0.623 ± 0.032 | 0.252 ± 0.025 | 0.519 ± 0.024 | 0.561 ± 0.096 | 0.215 ± 0.016 | 19.0 | 107.5 |
| **C45_pruned** | max_depth=None, min_samples_leaf=20, min_gain_ratio=0.01, pruning_cf=0.05 | 0.625 ± 0.018 | 0.221 ± 0.015 | 0.584 ± 0.015 | 0.402 ± 0.036 | 0.275 ± 0.021 | 6.3 | 47.5 |

## Eslestirilmis t-testi (en iyi model vs digerleri)

Not: CV fold'lari egitim verisini paylastigi icin p-degerleri iyimserdir.

| Metrik | En iyi | Karsilastirilan | Fark | p | Anlamli (0.05) |
|---|---|---|---|---|---|
| macro_f1 | C45_pruned | Baseline_majority | +0.1259 | 9.29e-10 | evet |
| macro_f1 | C45_pruned | CART_gini | +0.0380 | 0.00278 | evet |
| macro_f1 | C45_pruned | CART_entropy | +0.0381 | 0.00167 | evet |
| macro_f1 | C45_pruned | C45_gain_ratio | +0.0014 | 0.374 | hayir |
| macro_f1 | C45_pruned | CART_gini_pruned | +0.0182 | 0.0696 | hayir |
| macro_f1 | C45_pruned | CART_entropy_pruned | +0.0655 | 5.25e-05 | evet |
| roc_auc | C45_gain_ratio | Baseline_majority | +0.1262 | 6.8e-09 | evet |
| roc_auc | C45_gain_ratio | CART_gini | +0.0174 | 0.0541 | hayir |
| roc_auc | C45_gain_ratio | CART_entropy | +0.0187 | 0.0515 | hayir |
| roc_auc | C45_gain_ratio | CART_gini_pruned | +0.0072 | 0.306 | hayir |
| roc_auc | C45_gain_ratio | CART_entropy_pruned | +0.0034 | 0.727 | hayir |
| roc_auc | C45_gain_ratio | C45_pruned | +0.0013 | 0.458 | hayir |

## En riskli 5 kural (budanmis modeller, tum veriyle egitilmis son model)

### CART_gini_pruned

```
CART_gini_pruned: top 12 highest-risk leaves (support >= 30)
Overall Serious rate: 15.4%

 1. IF Number_of_vehicles_involved = 1 AND Light_conditions != Daylight
    THEN Serious rate = 36.0%  (n = 630, lift = 2.33)
 2. IF Number_of_vehicles_involved = 1 AND Light_conditions = Daylight
    THEN Serious rate = 24.5%  (n = 1366, lift = 1.59)
 3. IF Number_of_vehicles_involved not in {1, 2} AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Types_of_Junction != Other AND Time_period != Afternoon (12-18) AND Day_of_week != Monday
    THEN Serious rate = 22.7%  (n = 673, lift = 1.47)
 4. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Types_of_Junction = Other
    THEN Serious rate = 21.0%  (n = 305, lift = 1.36)
 5. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver != Missing AND Weather_conditions != Normal AND Time_period != Morning (06-12) AND Types_of_Junction != Crossing
    THEN Serious rate = 14.5%  (n = 1009, lift = 0.94)
```

### CART_entropy_pruned

```
CART_entropy_pruned: top 15 highest-risk leaves (support >= 30)
Overall Serious rate: 15.4%

 1. IF Number_of_vehicles_involved = 1 AND Light_conditions = Darkness - no lighting
    THEN Serious rate = 70.2%  (n = 47, lift = 4.55)
 2. IF Number_of_vehicles_involved = 1 AND Light_conditions != Darkness - no lighting AND Age_band_of_driver = Under 18
    THEN Serious rate = 48.5%  (n = 99, lift = 3.14)
 3. IF Number_of_vehicles_involved not in {1, 2} AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Types_of_Junction != Other AND Time_period != Afternoon (12-18) AND Day_of_week = Tuesday AND Light_conditions != Darkness - lights lit
    THEN Serious rate = 47.6%  (n = 82, lift = 3.08)
 4. IF Number_of_vehicles_involved = 1 AND Light_conditions = Darkness - lights lit AND Age_band_of_driver != Under 18 AND Vehicle_driver_relation != Owner
    THEN Serious rate = 35.9%  (n = 457, lift = 2.32)
 5. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver = 31-50 AND Weather_conditions not in {Normal, Snow} AND Time_period != Morning (06-12) AND Types_of_Junction not in {Crossing, No junction} AND Day_of_week = Wednesday
    THEN Serious rate = 33.3%  (n = 36, lift = 2.16)
```

### C45_pruned

```
C45_pruned: top 15 highest-risk leaves (support >= 30)
Overall Serious rate: 15.4%

 1. IF Number_of_vehicles_involved = 4+ AND Light_conditions = Daylight AND Sex_of_driver = Male AND Road_surface_conditions = Wet or damp
    THEN Serious rate = 53.8%  (n = 39, lift = 3.49)
 2. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Night (00-06)
    THEN Serious rate = 31.5%  (n = 54, lift = 2.04)
 3. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Afternoon (12-18) AND Road_surface_conditions = Dry AND Day_of_week = Friday AND Defect_of_vehicle = No defect
    THEN Serious rate = 28.4%  (n = 67, lift = 1.84)
 4. IF Number_of_vehicles_involved = 1
    THEN Serious rate = 28.2%  (n = 1996, lift = 1.82)
 5. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Morning (06-12) AND Day_of_week = Wednesday
    THEN Serious rate = 27.3%  (n = 77, lift = 1.77)
```

