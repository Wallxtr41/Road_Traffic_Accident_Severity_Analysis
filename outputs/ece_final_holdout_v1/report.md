# Final holdout değerlendirmesi (ece_final_holdout_v1)

Tek seferlik değerlendirme. Model ve eşik sadece development verisiyle seçildi; bu sonuca bakılarak hiçbir ayar değiştirilmez.

- Model: `CART_gini_ccp_0p001` (`experiments/azra_final_candidate.json`), class_weight = balanced
- Eşik: 0.5 (development OOF tahminleriyle seçildi)
- Eğitim: 9.852 development satırının tamamı. Test: 2.464 holdout satırı (380 Serious + Fatal).
- Development CV bu çalıştırmada tekrar üretildi: ROC-AUC 0.609 ± 0.031 (Azra ve İrem'in raporlarıyla aynı).

| | ROC-AUC | PR-AUC | Recall | Precision | F1 | Macro F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Final ağaç | 0.621 | 0.229 | 0.326 | 0.279 | 0.301 | 0.580 | 0.766 |
| Majority baseline | 0.500 | 0.154 | 0.000 | 0.000 | 0.000 | 0.458 | 0.846 |

Confusion matrix (final ağaç): TP 124, FN 256, FP 320, TN 1764.

Recall, CV ortalamasından (0.466) düşük ama fold'lar arası oynamanın (±0.124) içinde. Split satır bazlı olduğu için
aynı kazanın satırları iki tarafta da olabilir; skorlar biraz iyimser olabilir.

Komut:

```bash
python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 --split-file outputs/ece_shared_split_v1/splits.csv --candidates experiments/azra_final_candidate.json
```
