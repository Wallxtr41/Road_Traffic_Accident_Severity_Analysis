# Sinif dengesizligi ve esik deneyleri (irem_imbalance_threshold_v2)

Ortak split: `outputs/ece_shared_split_v1/splits.csv`. Sadece development satirlari (10-fold CV); final holdout kullanilmadi. Pozitif sinif = Serious + Fatal (1).

## 1. Hedef dagilimi (Slight = 0, Serious + Fatal = 1)

| partition | n | slight_0 | serious_fatal_1 | share_0 | share_1 | imbalance_ratio_0_to_1 |
|---|---|---|---|---|---|---|
| all | 12316 | 10415 | 1901 | 0.846 | 0.154 | 5.479 |
| development | 9852 | 8331 | 1521 | 0.846 | 0.154 | 5.477 |
| holdout | 2464 | 2084 | 380 | 0.846 | 0.154 | 5.484 |

## 2. Dengesizlik yontemi karsilastirmasi (esik 0.5, fold ortalamasi)

ROC-AUC esikten bagimsizdir; recall/precision/F1 esik 0.5 ile hesaplandi.

| candidate | method | roc_auc | pr_auc | recall_Serious | precision_Serious | f1_Serious | macro_f1 | balanced_accuracy | accuracy |
|---|---|---|---|---|---|---|---|---|---|
| CART_gini_ccp_0p001 | balanced | 0.609 ± 0.031 | 0.222 ± 0.025 | 0.466 ± 0.124 | 0.223 ± 0.031 | 0.294 ± 0.028 | 0.531 ± 0.038 | 0.579 ± 0.022 | 0.657 ± 0.081 |
| CART_gini_ccp_0p001 | cost_3to1 | 0.595 ± 0.021 | 0.211 ± 0.017 | 0.224 ± 0.113 | 0.291 ± 0.045 | 0.232 ± 0.082 | 0.555 ± 0.032 | 0.559 ± 0.029 | 0.790 ± 0.035 |
| CART_gini_ccp_0p001 | none | 0.577 ± 0.014 | 0.193 ± 0.008 | 0.014 ± 0.009 | 0.509 ± 0.199 | 0.028 ± 0.016 | 0.472 ± 0.008 | 0.506 ± 0.003 | 0.845 ± 0.001 |
| CART_gini_ccp_0p001 | oversample | 0.603 ± 0.041 | 0.221 ± 0.023 | 0.554 ± 0.125 | 0.207 ± 0.032 | 0.296 ± 0.030 | 0.501 ± 0.048 | 0.576 ± 0.033 | 0.592 ± 0.089 |
| CART_gini_ccp_0p001 | undersample | 0.594 ± 0.030 | 0.205 ± 0.016 | 0.577 ± 0.069 | 0.201 ± 0.013 | 0.297 ± 0.019 | 0.498 ± 0.020 | 0.578 ± 0.022 | 0.579 ± 0.036 |

## 3. Esik tablosu (pooled out-of-fold tahminler)

| candidate | method | threshold | precision_Serious | recall_Serious | f1_Serious | macro_f1 | predicted_positive_share | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| CART_gini_ccp_0p001 | balanced | 0.150 | 0.158 | 0.988 | 0.272 | 0.171 | 0.968 | 1502 | 8031 | 19 |
| CART_gini_ccp_0p001 | balanced | 0.200 | 0.158 | 0.982 | 0.272 | 0.180 | 0.958 | 1493 | 7946 | 28 |
| CART_gini_ccp_0p001 | balanced | 0.300 | 0.161 | 0.938 | 0.275 | 0.234 | 0.899 | 1426 | 7433 | 95 |
| CART_gini_ccp_0p001 | balanced | 0.400 | 0.173 | 0.817 | 0.286 | 0.361 | 0.728 | 1243 | 5933 | 278 |
| CART_gini_ccp_0p001 | balanced | 0.500 | 0.216 | 0.466 | 0.295 | 0.534 | 0.333 | 709 | 2569 | 812 |
| CART_gini_ccp_0p001 | cost_3to1 | 0.150 | 0.155 | 0.995 | 0.269 | 0.145 | 0.990 | 1514 | 8242 | 7 |
| CART_gini_ccp_0p001 | cost_3to1 | 0.200 | 0.157 | 0.970 | 0.270 | 0.180 | 0.956 | 1476 | 7939 | 45 |
| CART_gini_ccp_0p001 | cost_3to1 | 0.300 | 0.168 | 0.827 | 0.280 | 0.338 | 0.758 | 1258 | 6211 | 263 |
| CART_gini_ccp_0p001 | cost_3to1 | 0.400 | 0.256 | 0.343 | 0.293 | 0.569 | 0.206 | 521 | 1511 | 1000 |
| CART_gini_ccp_0p001 | cost_3to1 | 0.500 | 0.278 | 0.224 | 0.248 | 0.563 | 0.124 | 340 | 883 | 1181 |
| CART_gini_ccp_0p001 | none | 0.150 | 0.275 | 0.295 | 0.285 | 0.574 | 0.166 | 449 | 1183 | 1072 |
| CART_gini_ccp_0p001 | none | 0.200 | 0.275 | 0.295 | 0.285 | 0.574 | 0.166 | 449 | 1183 | 1072 |
| CART_gini_ccp_0p001 | none | 0.300 | 0.458 | 0.014 | 0.028 | 0.472 | 0.005 | 22 | 26 | 1499 |
| CART_gini_ccp_0p001 | none | 0.400 | 0.458 | 0.014 | 0.028 | 0.472 | 0.005 | 22 | 26 | 1499 |
| CART_gini_ccp_0p001 | none | 0.500 | 0.458 | 0.014 | 0.028 | 0.472 | 0.005 | 22 | 26 | 1499 |
| CART_gini_ccp_0p001 | oversample | 0.150 | 0.157 | 0.982 | 0.270 | 0.169 | 0.968 | 1493 | 8040 | 28 |
| CART_gini_ccp_0p001 | oversample | 0.200 | 0.158 | 0.968 | 0.272 | 0.192 | 0.945 | 1472 | 7835 | 49 |
| CART_gini_ccp_0p001 | oversample | 0.300 | 0.162 | 0.926 | 0.275 | 0.245 | 0.885 | 1409 | 7314 | 112 |
| CART_gini_ccp_0p001 | oversample | 0.400 | 0.172 | 0.796 | 0.282 | 0.365 | 0.716 | 1210 | 5842 | 311 |
| CART_gini_ccp_0p001 | oversample | 0.500 | 0.201 | 0.554 | 0.295 | 0.504 | 0.425 | 843 | 3345 | 678 |
| CART_gini_ccp_0p001 | undersample | 0.150 | 0.159 | 0.949 | 0.272 | 0.210 | 0.924 | 1444 | 7660 | 77 |
| CART_gini_ccp_0p001 | undersample | 0.200 | 0.161 | 0.937 | 0.275 | 0.237 | 0.896 | 1425 | 7404 | 96 |
| CART_gini_ccp_0p001 | undersample | 0.300 | 0.168 | 0.842 | 0.281 | 0.330 | 0.772 | 1281 | 6324 | 240 |
| CART_gini_ccp_0p001 | undersample | 0.400 | 0.183 | 0.693 | 0.289 | 0.436 | 0.585 | 1054 | 4710 | 467 |
| CART_gini_ccp_0p001 | undersample | 0.500 | 0.200 | 0.577 | 0.297 | 0.499 | 0.444 | 877 | 3499 | 644 |

## 4. P(Serious) dagilimi

Dengesizlik duzeltmesi olmadan olasiliklar ~0.15 civarinda toplanir; bu yuzden 0.5 esiginde neredeyse hic Serious tahmini cikmaz. class_weight olasiliklari yukari kaydirir.

| method | candidate | mean | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|
| none | CART_gini_ccp_0p001 | 0.154 | 0.130 | 0.130 | 0.131 | 0.710 |
| balanced | CART_gini_ccp_0p001 | 0.472 | 0.395 | 0.467 | 0.534 | 1.000 |
| undersample | CART_gini_ccp_0p001 | 0.476 | 0.317 | 0.475 | 0.651 | 1.000 |
| oversample | CART_gini_ccp_0p001 | 0.470 | 0.381 | 0.471 | 0.554 | 1.000 |
| cost_3to1 | CART_gini_ccp_0p001 | 0.343 | 0.301 | 0.321 | 0.349 | 1.000 |

Not: Esik secimi development OOF tahminleriyle yapilmalidir. Secilen esik Ece'nin `ece_evaluation.py --mode final` adimina `decision_threshold` override'i olarak verilir; holdout sonucuna bakip esik degistirilmez.

## Notlar

- Model: Azra'nin final modeli `CART_gini_ccp_0p001` (`experiments/azra_final_candidate.json`). Balanced satiri
  Azra'nin `azra_tree_selection.md` tablosuyla birebir ayni (ROC-AUC 0.609, recall 0.466): ayni split ve ayni
  ayarlar dogrulandi.
- **Dikkat:** ccp_alpha = 0.001, class_weight="balanced" altinda secildi. "none" ve diger yontemler icin ayni
  ccp_alpha kullanildi; bu yontemlere gore ayrica ayarlanmadi. Bu yuzden "none" biraz dezavantajli olabilir.
- Dengesizlik duzeltmesi olmadan 0.3 / 0.4 / 0.5 esiklerinin hepsi cok yuksek (olasiliklar ~0.13 civarinda).
  Esik 0.15-0.2'ye indirilince F1 ~0.285 olur; balanced + 0.5 ile (0.295) neredeyse ayni. Yani class weighting
  buyuk olcude karar esigini kaydirmakla benzer etki yapiyor.
- Balanced modelde 0.3 ve 0.4 neredeyse her kazayi Serious der (precision ~ taban oran 0.16). Balanced icin
  en makul esik 0.5.

## Yeniden uretme

Proje klasorunden (varsayilan ayarlar bu raporla aynidir):

```
python experiments/irem_imbalance_threshold.py --run-name irem_imbalance_threshold_v2
```

Acik hali (ayni sonuc):

```
python experiments/irem_imbalance_threshold.py --run-name irem_imbalance_threshold_v2 --candidates experiments/azra_final_candidate.json --methods none,balanced,undersample,oversample,cost_3to1 --thresholds 0.15,0.2,0.3,0.4,0.5
```

`outputs/irem_imbalance_threshold_v2/` zaten varsa script uzerine yazmaz; tekrar calistirmak icin farkli bir
`--run-name` verin. Varsayilan ayarlarla yeni bir calismanin tablolari bu raporla birebir ayni cikti (kontrol edildi).
