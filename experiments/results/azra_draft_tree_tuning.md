# Karar agaci ayar taramasi (KESIF / exploratory)

Tum veride 10-fold CV, secim metrigi **roc_auc**. Bu tablo ve `param_sweep_*` grafikleri sadece overfitting'i gostermek icindir (egitim vs CV egrileri). **Final model secimi burada degil**, ortak gelistirme kumesinde yapildi: `experiments/results/azra_tree_selection.md`.

| Model | Parametre | En iyi deger | CV roc_auc ± std | Ort. yaprak | 1-SE degeri | 1-SE CV roc_auc | 1-SE ort. yaprak |
|---|---|---|---|---|---|---|---|
| C45_pruned | max_depth | 7 | 0.6263 ± 0.0191 | 65.1 | **5** | 0.6215 | 53.1 |
| C45_pruned | min_samples_leaf | 10 | 0.6300 ± 0.0158 | 125.4 | **20** | 0.6263 | 65.1 |
| CART_entropy_full | ccp_alpha | 0.001 | 0.6227 ± 0.0320 | 107.5 | **0.001** | 0.6227 | 107.5 |
| CART_gini_full | ccp_alpha | 0.0005 | 0.6264 ± 0.0267 | 133.9 | **0.001** | 0.6190 | 14.0 |
| CART_gini | max_depth | 6 | 0.6088 ± 0.0207 | 39.4 | **5** | 0.6026 | 25.5 |
| CART_gini | min_samples_leaf | 100 | 0.6170 ± 0.0284 | 27.2 | **100** | 0.6170 | 27.2 |
| C45_pruned | pruning_cf | 0.5 | 0.6271 ± 0.0184 | 129.5 | **0.05** | 0.6248 | 47.5 |

1-SE kurali (Breiman vd., 1984): en iyi skorun bir standart hatasi (std / sqrt(fold)) icinde kalan en basit (en az yaprakli) deger. 

Tum tablolar ve grafikler: `outputs/azra_draft_tuning/03_classification/param_sweep_*`
