| experiment | change | model | rows | features | macro_f1 | recall_Serious | precision_Serious | roc_auc | serious_rules | fatal_rules |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | - (ana ayar) | Baseline_majority | 12316 | 23 | 0.458 | 0.0 | 0.0 | 0.5 | 16 | 1 |
| baseline | - (ana ayar) | CART_gini | 12316 | 23 | 0.546 | 0.429 | 0.231 | 0.609 | 16 | 1 |
| baseline | - (ana ayar) | CART_entropy | 12316 | 23 | 0.546 | 0.431 | 0.232 | 0.607 | 16 | 1 |
| baseline | - (ana ayar) | C45_gain_ratio | 12316 | 23 | 0.583 | 0.391 | 0.274 | 0.626 | 16 | 1 |
| pre_casualties_included | drop_outcome_like_columns: False | Baseline_majority | 12316 | 24 | 0.458 | 0.0 | 0.0 | 0.5 | 19 | 8 |
| pre_casualties_included | drop_outcome_like_columns: False | CART_gini | 12316 | 24 | 0.577 | 0.36 | 0.27 | 0.622 | 19 | 8 |
| pre_casualties_included | drop_outcome_like_columns: False | CART_entropy | 12316 | 24 | 0.57 | 0.364 | 0.261 | 0.62 | 19 | 8 |
| pre_casualties_included | drop_outcome_like_columns: False | C45_gain_ratio | 12316 | 24 | 0.586 | 0.386 | 0.281 | 0.63 | 19 | 8 |
| pre_missing_mode | missing_strategy: "mode" | Baseline_majority | 12316 | 23 | 0.458 | 0.0 | 0.0 | 0.5 |  |  |
| pre_missing_mode | missing_strategy: "mode" | CART_gini | 12316 | 23 | 0.553 | 0.436 | 0.236 | 0.619 |  |  |
| pre_missing_mode | missing_strategy: "mode" | CART_entropy | 12316 | 23 | 0.553 | 0.437 | 0.235 | 0.617 |  |  |
| pre_missing_mode | missing_strategy: "mode" | C45_gain_ratio | 12316 | 23 | 0.58 | 0.398 | 0.27 | 0.622 |  |  |
| pre_missing_drop_rows | missing_strategy: "drop_rows" | Baseline_majority | 4408 | 23 | 0.456 | 0.0 | 0.0 | 0.5 |  |  |
| pre_missing_drop_rows | missing_strategy: "drop_rows" | CART_gini | 4408 | 23 | 0.53 | 0.404 | 0.223 | 0.587 |  |  |
| pre_missing_drop_rows | missing_strategy: "drop_rows" | CART_entropy | 4408 | 23 | 0.529 | 0.411 | 0.221 | 0.583 |  |  |
| pre_missing_drop_rows | missing_strategy: "drop_rows" | C45_gain_ratio | 4408 | 23 | 0.571 | 0.334 | 0.269 | 0.588 |  |  |
| pre_rare_50 | rare_category_min_count: 50 | Baseline_majority | 12316 | 23 | 0.458 | 0.0 | 0.0 | 0.5 |  |  |
| pre_rare_50 | rare_category_min_count: 50 | CART_gini | 12316 | 23 | 0.552 | 0.396 | 0.234 | 0.606 |  |  |
| pre_rare_50 | rare_category_min_count: 50 | CART_entropy | 12316 | 23 | 0.554 | 0.392 | 0.238 | 0.605 |  |  |
| pre_rare_50 | rare_category_min_count: 50 | C45_gain_ratio | 12316 | 23 | 0.581 | 0.389 | 0.272 | 0.625 |  |  |
| pre_other_as_missing | treat_other_as_missing: True | Baseline_majority | 12316 | 23 | 0.458 | 0.0 | 0.0 | 0.5 |  |  |
| pre_other_as_missing | treat_other_as_missing: True | CART_gini | 12316 | 23 | 0.531 | 0.462 | 0.222 | 0.609 |  |  |
| pre_other_as_missing | treat_other_as_missing: True | CART_entropy | 12316 | 23 | 0.529 | 0.456 | 0.223 | 0.601 |  |  |
| pre_other_as_missing | treat_other_as_missing: True | C45_gain_ratio | 12316 | 23 | 0.582 | 0.388 | 0.274 | 0.625 |  |  |
| pre_merge_darkness | category_mapping: 3 karanlik turu -> "Darkness" | Baseline_majority | 12316 | 23 | 0.458 | 0.0 | 0.0 | 0.5 |  |  |
| pre_merge_darkness | category_mapping: 3 karanlik turu -> "Darkness" | CART_gini | 12316 | 23 | 0.546 | 0.428 | 0.232 | 0.609 |  |  |
| pre_merge_darkness | category_mapping: 3 karanlik turu -> "Darkness" | CART_entropy | 12316 | 23 | 0.546 | 0.423 | 0.232 | 0.607 |  |  |
| pre_merge_darkness | category_mapping: 3 karanlik turu -> "Darkness" | C45_gain_ratio | 12316 | 23 | 0.583 | 0.393 | 0.274 | 0.623 |  |  |
