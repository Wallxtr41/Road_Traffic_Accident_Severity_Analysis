# Final karar ağacı: split v2 (kaza bazlı) sonuçları

Model **CART_gini_ccp_0p0015** (CART Gini, tam ağaç + ccp_alpha 0.0015, balanced class weights), eşik **0.5**. Model ve eşik holdout'tan önce sabitlendi. Ayrım: `outputs/ece_shared_split_v2` (bir kazanın bütün satırları aynı tarafta).

## A. Geliştirme kümesi (10 fold, holdout kullanılmadı)

Kontrol: CV tahminleri `huseyin_tree_v2` satır kolunun tahminleriyle birebir aynı (en büyük fark 1.1e-16).

| Metrik | Satır | Kaza |
|---|---|---|
| ROC-AUC | 0.616 ± 0.026 | 0.618 ± 0.019 |
| PR-AUC | 0.216 ± 0.015 | 0.232 ± 0.012 |
| Recall (ciddi) @ 0,5 | 0.392 ± 0.068 | 0.516 ± 0.062 |
| Precision (ciddi) @ 0,5 | 0.247 ± 0.037 | 0.252 ± 0.025 |
| Macro F1 @ 0,5 | 0.561 ± 0.030 | 0.550 ± 0.029 |
| Yakalama @ %30 yanlış alarm | 0.462 ± 0.044 | 0.502 ± 0.036 |

Ortalama yaprak: 8.9. Ortalama ± std, 10 fold.

### A2. Dengesizlik yöntemleri (aynı model, v2 fold'ları, eşik 0,5)

| Yöntem | ROC-AUC satır | ROC-AUC kaza | Recall satır | Precision satır | F1 satır | Accuracy satır |
|---|---|---|---|---|---|---|
| none | 0.581 | 0.606 | 1.2% | 42.8% | 0.023 | 84.6% |
| balanced | 0.616 | 0.618 | 39.2% | 24.7% | 0.300 | 71.7% |
| undersample | 0.598 | 0.603 | 50.7% | 21.5% | 0.294 | 62.0% |
| oversample | 0.601 | 0.611 | 40.5% | 22.8% | 0.279 | 67.9% |
| cost_3to1 | 0.593 | 0.607 | 28.1% | 28.3% | 0.277 | 78.1% |

### A3. Eşik tablosu (pooled OOF, açıklama amaçlı; eşik değiştirilmedi)

| Eşik | Satır precision | Satır recall | Satır F1 | Kaza precision | Kaza recall | İşaretlenen kaza payı |
|---|---|---|---|---|---|---|
| 0.300 | 15.7% | 98.2% | 0.270 | 17.3% | 99.1% | 97.8% |
| 0.400 | 17.2% | 86.9% | 0.287 | 18.2% | 92.9% | 87.5% |
| 0.450 | 17.9% | 78.4% | 0.291 | 18.8% | 85.5% | 77.7% |
| 0.475 | 18.7% | 64.7% | 0.290 | 19.9% | 74.2% | 63.7% |
| 0.500 | 24.2% | 39.3% | 0.300 | 25.0% | 51.6% | 35.3% |
| 0.525 | 24.7% | 37.5% | 0.298 | 25.4% | 50.2% | 33.8% |
| 0.550 | 26.9% | 34.6% | 0.303 | 26.9% | 47.9% | 30.5% |
| 0.600 | 27.0% | 34.6% | 0.304 | 26.9% | 47.9% | 30.4% |

## B. Holdout (tek seferlik değerlendirme)

2,463 satır, 1,302 kaza (ciddi oranı satırda 15.4%, kazada 17.0%). Model geliştirme kümesinin tamamıyla eğitildi (10 yaprak, derinlik 6). Güven aralıkları: kaza bazlı bootstrap, 2000 tekrar.

| Metrik | Satır | Kaza | Baseline (satır) |
|---|---|---|---|
| ROC-AUC | **0.595** [0.553–0.638] | **0.602** [0.563–0.642] | 0.500 |
| Recall (ciddi) @ 0,5 | 34.7% [28.4%–41.7%] | 47.1% [40.8%–53.5%] | 0.0% |
| Precision (ciddi) @ 0,5 | 24.9% [20.1%–30.5%] | 25.4% [21.3%–29.8%] | – |
| F1 (ciddi) @ 0,5 | 0.290 | 0.330 | 0.000 |
| PR-AUC | 0.206 | 0.224 | 0.154 |
| Macro F1 @ 0,5 | 0.565 | 0.558 | 0.458 |
| Accuracy @ 0,5 | 73.8% | 67.6% | 84.6% |
| Yakalama @ %30 yanlış alarm | 0.433 | 0.483 | – |

Karışıklık matrisi (eşik 0,5):

| | TP | FP | FN | TN |
|---|---|---|---|---|
| Satır | 132 | 398 | 248 | 1685 |
| Kaza | 104 | 305 | 117 | 776 |

Kaza düzeyi: kazanın skoru = satırlarının en yüksek P(ciddi)'si; kaza ciddi = en az bir satırı ciddi.
