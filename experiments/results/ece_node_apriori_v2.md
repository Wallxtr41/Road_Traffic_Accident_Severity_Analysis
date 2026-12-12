# Can a smaller tree retain performance, and can rules refine a tree alert?

We compared models on 5,204 inferred accident groups (890 severe) in the ten development folds of the shared v2 split. Each group has one validation prediction. The fixed balanced Gini CART uses ccp_alpha 0.002. The team selected it previously on development data. These are exploratory development results. The holdout was excluded from modelling.

## Restricted decision tree

| Source fields | Mean fields | Mean ROC-AUC | Recall at 10% FPR | At 20% | At 30% |
|---|---:|---:|---:|---:|---:|
| Full tree | 23 | 0.6222 | 18.44% | 37.23% | 49.78% |
| Fields appearing in qualifying Apriori rules | 14.7 | 0.6197 | 18.44% | 37.23% | 49.71% |
| Random fields, matched count | 14.7 | 0.5953 | 16.39% | 33.02% | 45.30% |

Each training fold supplied its own rules with at least two conditions using the project's accident-level settings. We kept all encoded columns of each selected source field. The restricted tree used 13–17 fields, including driver age in nine folds. The control draws ten equally sized subsets per fold using a fixed seed. Counts refer to available source fields, not the number of actual tree splits. Recall uses fold-wise ROC interpolation. At 0.50 the restricted and full trees made identical binary decisions on all 5,204 groups. The small AUC difference is descriptive.

## Apriori within nodes

We searched all 44 non-root nodes and leaves with at least 100 training accidents across the ten fitted trees. Every rule was mined inside its training node, with the project support, lift, improvement and BH filters. Validation accidents were routed through that same tree. Conditions had to co-occur on one row. Fold and node identifiers link node_rules.csv to paths.csv.

All 128 rule occurrences across folds came from the single-vehicle branch. Repeated discoveries count separately. Of 127 occurrences with evaluable validation lift, 87 exceeded their own node rate. No rule passed in a multi-vehicle node. Overlapping rules and folds make these descriptive counts.

| Validation group | Accidents | Severe | Severe share |
|---|---:|---:|---:|
| Tree alert and any local rule match | 296 | 106 | 35.81% |
| Tree alert only | 1,152 | 296 | 25.69% |
| No tree alert and a rule match | 0 | 0 | undefined |
| Neither | 3,756 | 488 | 12.99% |

Each accident counts once in this table. The 10.12 percentage-point difference suggests that local rules may help prioritize alerts. They captured zero additional severe cases beyond the tree at 0.50.

One recurring pattern within single-vehicle accidents combined driver age under 18, asphalt and normal weather. It appeared in nine training folds. In those corresponding validation folds 24 of 45 matches were severe (53.3%), versus 359 of 1,304 single-vehicle accidents (27.5%). Its validation lift exceeded one in all nine. The sample is small and the example was chosen after exploration. Independent confirmation is needed.

## Reproduction

From the repository root use the pinned requirements and the shared v2 split. Run python experiments/accident_split_v2.py only if the split is missing. Run python experiments/ece_rules_v2.py for the earlier contrast comparisons and python experiments/ece_node_apriori.py for these two experiments. Both scripts require fresh output paths. The latter imports the former. The multi-vehicle extension now masks single-vehicle rows on both training and validation sides. Re-running gave the same reported metrics. Reference outputs are supplied separately in the archive.
