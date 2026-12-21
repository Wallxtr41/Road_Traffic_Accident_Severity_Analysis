# Kaza düzeyinde kural güdümlü alan seçimi (accident_rule_selection_v1)

Split v2 development, 10 inner fold, kaza modeli sabit (CART-Gini, ccp_alpha=0.002, balanced; huseyin_tree_v2 accident kolunun seçimi). Kurallar her fold'da sadece eğitim kazalarından. Holdout kullanılmadı.

| Kol | Ort. alan | ROC-AUC kaza | ROC-AUC satır | Yakalama @ %30 FPR (kaza) | Yaprak |
|---|---|---|---|---|---|
| Tüm alanlar | 23.0 | 0.622 ± 0.019 | 0.607 ± 0.027 | 0.498 | 3.2 |
| Kural alanları (tekrar eden kurallar) | 9.7 | 0.617 ± 0.017 | 0.601 ± 0.025 | 0.497 | 2.9 |
| Rastgele, aynı sayıda (tekrar eden) | 9.7 | 0.564 ± 0.021 | 0.557 ± 0.023 | 0.393 | 3.3 |
| Kural alanları (tüm BH kuralları) | 14.7 | 0.620 ± 0.017 | 0.605 ± 0.025 | 0.497 | 3.1 |
| Rastgele, aynı sayıda (tüm kurallar) | 14.7 | 0.588 ± 0.018 | 0.578 ± 0.018 | 0.436 | 3.3 |

Ortalama ± std (10 fold). Rastgele kollar: fold başına 5 çekilişin ortalaması.

## Eşleştirilmiş farklar (ROC-AUC kaza, ikinci − birinci)

| Birinci | İkinci | Fark ± SH | İkincinin daha iyi olduğu fold |
|---|---|---|---|
| Tüm alanlar | Kural alanları (tekrar eden kurallar) | -0.0047 ± 0.0029 | 0/10 |
| Rastgele, aynı sayıda (tekrar eden) | Kural alanları (tekrar eden kurallar) | +0.0534 ± 0.0098 | 10/10 |
| Tüm alanlar | Kural alanları (tüm BH kuralları) | -0.0025 ± 0.0025 | 0/10 |
| Rastgele, aynı sayıda (tüm kurallar) | Kural alanları (tüm BH kuralları) | +0.0318 ± 0.0037 | 10/10 |

## Fold başına alanlar

| Fold | Kural (tümü / tekrar eden) | F_kept | F_all |
|---|---|---|---|
| 1 | 18 / 12 | 11 | 16 |
| 2 | 16 / 13 | 12 | 13 |
| 3 | 25 / 9 | 8 | 17 |
| 4 | 28 / 13 | 11 | 17 |
| 5 | 18 / 11 | 10 | 14 |
| 6 | 24 / 13 | 10 | 16 |
| 7 | 17 / 8 | 8 | 14 |
| 8 | 17 / 12 | 11 | 14 |
| 9 | 20 / 8 | 7 | 13 |
| 10 | 16 / 9 | 9 | 13 |

## Yeniden üretme

```
python experiments/accident_rule_selection.py --run-name accident_rule_selection_v1
```
