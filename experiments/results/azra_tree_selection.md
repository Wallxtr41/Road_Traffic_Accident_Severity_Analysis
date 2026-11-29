# Decision tree model selection (development set)

Shared split `outputs/ece_shared_split_v1` — development set only (9,852 rows), 10-fold CV with fold-level preprocessing. **The holdout set was not used.**

Selection metric: **roc_auc**. Rule: **1-SE** — the simplest candidate (fewest leaves) whose mean is within one standard error (std / √10) of the best mean (Breiman et al., 1984).

- Best mean roc_auc: `C45_unpruned_depth_5` (0.6125, 118 leaves)
- **Final model (1-SE): `CART_gini_ccp_0p001`** (0.6094, 11 leaves, depth 6)

## Best candidate per family (1-SE)

| Family | Candidate | Leaves | Depth | ROC-AUC | PR-AUC | Macro F1 | Recall (Serious) | Precision (Serious) |
|---|---|---|---|---|---|---|---|---|
| C4.5 unpruned (config) | C45_unpruned_depth_5 | 118 | 5 | 0.612 ± 0.015 | 0.235 ± 0.020 | 0.572 ± 0.013 | 0.373 ± 0.036 | 0.259 ± 0.017 |
| C4.5 + pessimistic pruning | C45_cf_0p1 | 48 | 7 | 0.610 ± 0.019 | 0.208 ± 0.011 | 0.572 ± 0.012 | 0.383 ± 0.047 | 0.259 ± 0.017 |
| CART entropy + ccp_alpha | CART_entropy_ccp_0p0015 | 23 | 9 | 0.610 ± 0.031 | 0.228 ± 0.016 | 0.517 ± 0.039 | 0.513 ± 0.094 | 0.214 ± 0.030 |
| CART gini + ccp_alpha | **CART_gini_ccp_0p001** | 11 | 6 | 0.609 ± 0.031 | 0.222 ± 0.025 | 0.531 ± 0.038 | 0.466 ± 0.124 | 0.223 ± 0.031 |
| CART gini + max_depth | CART_gini_depth_5 | 24 | 5 | 0.586 ± 0.026 | 0.212 ± 0.014 | 0.526 ± 0.043 | 0.425 ± 0.086 | 0.215 ± 0.037 |

Recall / precision / macro F1 use the default threshold 0.5; the threshold is chosen separately on the development set (threshold analysis).

## Paired t-test on fold roc_auc (final vs other family winners)

Folds share training data, so p-values are optimistic.

| Compared to | Mean difference | p | Significant (0.05) |
|---|---|---|---|
| C45_unpruned_depth_5 | -0.0031 | 0.733 | no |
| C45_cf_0p1 | -0.0007 | 0.933 | no |
| CART_entropy_ccp_0p0015 | -0.0001 | 0.977 | no |
| CART_gini_depth_5 | +0.0237 | 0.00235 | yes |

## All candidates

| Candidate | Leaves | roc_auc | Macro F1 |
|---|---|---|---|
| C45_unpruned_depth_5 | 118 | 0.612 ± 0.015 | 0.572 ± 0.013 |
| C45_cf_0p25 | 51 | 0.612 ± 0.015 | 0.574 ± 0.013 |
| C45_cf_0p1 | 48 | 0.610 ± 0.019 | 0.572 ± 0.012 |
| CART_entropy_ccp_0p0015 | 23 | 0.610 ± 0.031 | 0.517 ± 0.039 |
| CART_gini_ccp_0p001 | 11 | 0.609 ± 0.031 | 0.531 ± 0.038 |
| C45_cf_0p05 | 48 | 0.609 ± 0.019 | 0.573 ± 0.012 |
| C45_cf_0p5 | 63 | 0.608 ± 0.015 | 0.572 ± 0.013 |
| C45_cf_0p01 | 25 | 0.607 ± 0.020 | 0.575 ± 0.013 |
| CART_gini_depth_8 | 84 | 0.592 ± 0.023 | 0.528 ± 0.034 |
| CART_gini_ccp_0p0005 | 187 | 0.592 ± 0.028 | 0.496 ± 0.012 |
| CART_entropy_ccp_0p001 | 164 | 0.592 ± 0.029 | 0.483 ± 0.026 |
| CART_gini_depth_6 | 38 | 0.589 ± 0.027 | 0.533 ± 0.030 |
| CART_entropy_ccp_0p002 | 9 | 0.586 ± 0.023 | 0.563 ± 0.022 |
| CART_gini_depth_5 | 24 | 0.586 ± 0.026 | 0.526 ± 0.043 |
| CART_gini_ccp_0p0015 | 7 | 0.582 ± 0.019 | 0.571 ± 0.015 |
| CART_gini_depth_4 | 15 | 0.582 ± 0.024 | 0.555 ± 0.022 |
| CART_gini_depth_2 | 4 | 0.582 ± 0.020 | 0.574 ± 0.012 |
| CART_gini_depth_3 | 8 | 0.581 ± 0.021 | 0.559 ± 0.027 |
| CART_entropy_ccp_0p005 | 2 | 0.577 ± 0.014 | 0.574 ± 0.012 |
| CART_gini_ccp_0p003 | 2 | 0.577 ± 0.014 | 0.574 ± 0.012 |
| CART_gini_ccp_0p005 | 2 | 0.577 ± 0.014 | 0.574 ± 0.012 |
| CART_gini_ccp_0p002 | 2 | 0.576 ± 0.014 | 0.574 ± 0.012 |
| CART_entropy_ccp_0p003 | 2 | 0.576 ± 0.014 | 0.574 ± 0.012 |
| CART_entropy_ccp_0p0005 | 827 | 0.562 ± 0.023 | 0.534 ± 0.020 |
| CART_gini_ccp_0p0002 | 984 | 0.559 ± 0.023 | 0.537 ± 0.020 |
| CART_gini_ccp_0p0 | 1872 | 0.548 ± 0.017 | 0.546 ± 0.017 |
| CART_entropy_ccp_0p0002 | 1668 | 0.546 ± 0.019 | 0.542 ± 0.018 |
| CART_entropy_ccp_0p0 | 1741 | 0.546 ± 0.019 | 0.542 ± 0.018 |

## Highest-risk rules (family winners, fitted on the full development set, support ≥ 30)

### C45_unpruned_depth_5 (C4.5 unpruned (config))

Overall Serious rate: 15.4%

```
1. IF Number_of_vehicles_involved = 1 AND Light_conditions = Darkness - no lighting
   THEN Serious rate = 65.8% (n = 38, lift = 4.26)
2. IF Number_of_vehicles_involved = 1 AND Light_conditions = Darkness - lights lit AND Weather_conditions = Normal AND Road_allignment = Tangent road with flat terrain AND Area_accident_occured = Residential areas
   THEN Serious rate = 44.4% (n = 63, lift = 2.88)
3. IF Number_of_vehicles_involved = 1 AND Light_conditions = Darkness - lights lit AND Weather_conditions = Normal AND Road_allignment = Tangent road with flat terrain AND Area_accident_occured = Office areas
   THEN Serious rate = 40.6% (n = 69, lift = 2.63)
4. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Evening (18-24) AND Types_of_Junction = No junction AND Light_conditions = Daylight
   THEN Serious rate = 35.4% (n = 65, lift = 2.29)
5. IF Number_of_vehicles_involved = 1 AND Light_conditions = Daylight AND Road_surface_type = Asphalt roads AND Weather_conditions = Normal AND Pedestrian_movement = Missing
   THEN Serious rate = 34.4% (n = 32, lift = 2.23)
```

### C45_cf_0p1 (C4.5 + pessimistic pruning)

Overall Serious rate: 15.4%

```
1. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Evening (18-24) AND Types_of_Junction = Crossing
   THEN Serious rate = 40.0% (n = 50, lift = 2.59)
2. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Evening (18-24) AND Types_of_Junction = No junction AND Light_conditions = Daylight
   THEN Serious rate = 35.4% (n = 65, lift = 2.29)
3. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Night (00-06)
   THEN Serious rate = 34.0% (n = 47, lift = 2.21)
4. IF Number_of_vehicles_involved = 1
   THEN Serious rate = 27.5% (n = 1632, lift = 1.78)
5. IF Number_of_vehicles_involved = 3 AND Weather_conditions = Normal AND Time_period = Morning (06-12) AND Day_of_week = Wednesday
   THEN Serious rate = 27.3% (n = 66, lift = 1.77)
```

### CART_entropy_ccp_0p0015 (CART entropy + ccp_alpha)

Overall Serious rate: 15.4%

```
1. IF Number_of_vehicles_involved = 1 AND Light_conditions = Darkness - no lighting
   THEN Serious rate = 65.8% (n = 38, lift = 4.26)
2. IF Number_of_vehicles_involved = 1 AND Light_conditions != Darkness - no lighting AND Age_band_of_driver = Under 18
   THEN Serious rate = 47.9% (n = 71, lift = 3.10)
3. IF Number_of_vehicles_involved = 3 AND Age_band_of_driver != Missing AND Time_period = Evening (18-24) AND Day_of_week != Monday
   THEN Serious rate = 26.7% (n = 255, lift = 1.73)
4. IF Number_of_vehicles_involved = 1 AND Light_conditions != Darkness - no lighting AND Age_band_of_driver != Under 18 AND Type_of_vehicle != Motorcycle
   THEN Serious rate = 26.0% (n = 1501, lift = 1.68)
5. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver != Missing AND Time_period not in {Evening (18-24), Morning (06-12)} AND Road_surface_conditions != Snow AND Weather_conditions != Normal AND Day_of_week != Saturday AND Driving_experience = 2-5yr
   THEN Serious rate = 24.7% (n = 93, lift = 1.60)
```

### CART_gini_ccp_0p001 (CART gini + ccp_alpha)

Overall Serious rate: 15.4%

```
1. IF Number_of_vehicles_involved = 1 AND Age_band_of_driver = Under 18
   THEN Serious rate = 51.9% (n = 77, lift = 3.36)
2. IF Number_of_vehicles_involved = 3 AND Age_band_of_driver != Missing AND Time_period = Evening (18-24) AND Day_of_week != Monday
   THEN Serious rate = 26.7% (n = 255, lift = 1.73)
3. IF Number_of_vehicles_involved = 1 AND Age_band_of_driver != Under 18
   THEN Serious rate = 26.3% (n = 1555, lift = 1.70)
4. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver != Missing AND Time_period = Evening (18-24) AND Day_of_week = Monday AND Weather_conditions != Normal
   THEN Serious rate = 20.6% (n = 68, lift = 1.33)
5. IF Number_of_vehicles_involved not in {1, 3} AND Age_band_of_driver != Missing AND Time_period = Evening (18-24) AND Day_of_week != Monday
   THEN Serious rate = 15.0% (n = 1394, lift = 0.97)
```

### CART_gini_depth_5 (CART gini + max_depth)

Overall Serious rate: 15.4%

```
1. IF Number_of_vehicles_involved = 1 AND Age_band_of_driver = Under 18 AND Time_period = Evening (18-24)
   THEN Serious rate = 72.2% (n = 36, lift = 4.68)
2. IF Number_of_vehicles_involved = 1 AND Age_band_of_driver != Under 18 AND Light_conditions = Darkness - no lighting
   THEN Serious rate = 59.4% (n = 32, lift = 3.85)
3. IF Number_of_vehicles_involved = 1 AND Age_band_of_driver != Under 18 AND Light_conditions not in {Daylight, Darkness - no lighting} AND Area_accident_occured = Residential areas
   THEN Serious rate = 43.8% (n = 89, lift = 2.84)
4. IF Number_of_vehicles_involved = 1 AND Age_band_of_driver != Under 18 AND Light_conditions not in {Daylight, Darkness - no lighting} AND Area_accident_occured != Residential areas
   THEN Serious rate = 27.9% (n = 341, lift = 1.80)
5. IF Number_of_vehicles_involved = 3 AND Age_band_of_driver != Missing AND Time_period = Evening (18-24) AND Day_of_week != Monday
   THEN Serious rate = 26.7% (n = 255, lift = 1.73)
```

Figure: `outputs/azra_selection/selection_curves.png`. Full tables: `outputs/azra_selection/`.

Next: after the threshold is agreed, evaluate the final model ONCE on the holdout:

```bash
python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 --split-file outputs/ece_shared_split_v1/splits.csv --candidates experiments/azra_final_candidate.json
```
