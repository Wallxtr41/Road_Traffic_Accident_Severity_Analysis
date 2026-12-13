# Kural kısıtlı ağaç: kurallar ağaca bilgi mi katıyor, ağacı sadeleştiriyor mu? (azra_rule_restricted_v1)

Split v2 development, satır kolu, 10 inner fold (kazalar bölünmeden). Holdout kullanılmadı. Kurallar her fold'da sadece eğitim kazalarından çıkarıldı ve 5 alt örneğin en az 4'ünde tekrar bulunanlar tutuldu. Her kol kendi ızgarasından ROC-AUC (satır) + 1-SE ile seçildi.

## 1. Fold kuralları

- Fold başına kural: ortalama 19.9; tekrar filtresini geçen ortalama 10.8.
- Kural alanı sayısı |F|: ortalama 9.7 (en az 7, en çok 12); 23 değişkenden.

| Kural alanı | Kaç fold'da F'de |
|---|---|
| Light_conditions | 10/10 |
| Number_of_vehicles_involved | 10/10 |
| Time_period | 10/10 |
| Area_accident_occured | 9/10 |
| Vehicle_driver_relation | 9/10 |
| Day_of_week | 8/10 |
| Age_band_of_driver | 7/10 |
| Driving_experience | 7/10 |
| Weather_conditions | 7/10 |
| Types_of_Junction | 5/10 |
| Educational_level | 3/10 |
| Road_surface_conditions | 3/10 |
| Owner_of_vehicle | 2/10 |
| Type_of_vehicle | 2/10 |
| Vehicle_movement | 2/10 |
| Road_allignment | 1/10 |
| Lanes_or_Medians | 1/10 |
| Sex_of_driver | 1/10 |

## 2. Seçilen modeller

| Kol | Seçilen (1-SE) | ROC-AUC satır | ROC-AUC kaza | Yakalama @ %30 yanlış alarm (kaza) | Ort. yaprak | Ort. alan |
|---|---|---|---|---|---|---|
| CART, tüm değişkenler | `ccp_0p0015` | 0.616 ± 0.026 | 0.618 ± 0.019 | 0.502 | 8.9 | 23.0 |
| CART + kural değişkenleri (0/1) | `ccp_0p0015` | 0.616 ± 0.026 | 0.618 ± 0.019 | 0.502 | 8.9 | 32.8 |
| CART, sadece kural alanları | `ccp_0p001` | 0.610 ± 0.018 | 0.616 ± 0.013 | 0.502 | 15.0 | 9.7 |
| CART, aynı sayıda rastgele alan | `ccp_0p001` | 0.549 ± 0.014 | 0.545 ± 0.019 | 0.380 | 5.9 | 9.7 |
| C4.5, kısıtsız | `cf_0p01` | 0.595 ± 0.019 | 0.612 ± 0.014 | 0.506 | 27.5 | 23.0 |
| C4.5, yol kısıtlı | `cf_0p01` | 0.593 ± 0.018 | 0.610 ± 0.013 | 0.505 | 22.5 | 23.0 |

Ortalama ± std (10 fold). Std, fold'lar arası kararlılığın ölçüsü.

## 3. Eşleştirilmiş karşılaştırmalar (aynı fold'lar, seçilen adaylar)

Fark = ikinci kol − birinci kol. Fark iki standart hatadan küçükse kollar ayırt edilemiyor. Yaprak sayısında 'daha iyi' = daha az yaprak.

| Karşılaştırma | Metrik | Birinci | İkinci | Fark ± SH | İkincinin daha iyi olduğu fold |
|---|---|---|---|---|---|
| cart_rule_features - cart_full | ROC-AUC (satır) | 0.616 | 0.616 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| cart_rule_features - cart_full | ROC-AUC (kaza) | 0.618 | 0.618 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| cart_rule_features - cart_full | yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.372 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| cart_rule_features - cart_full | yakalama @ %30 yanlış alarm (kaza) | 0.502 | 0.502 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| cart_rule_features - cart_full | yaprak sayısı | 8.900 | 8.900 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| cart_restricted - cart_full | ROC-AUC (satır) | 0.616 | 0.610 | -0.0064 ± 0.0068 | 4/10 (0 eşit) |
| cart_restricted - cart_full | ROC-AUC (kaza) | 0.618 | 0.616 | -0.0021 ± 0.0045 | 4/10 (0 eşit) |
| cart_restricted - cart_full | yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.364 | -0.0081 ± 0.0066 | 3/10 (1 eşit) |
| cart_restricted - cart_full | yakalama @ %30 yanlış alarm (kaza) | 0.502 | 0.502 | -0.0001 ± 0.0082 | 6/10 (0 eşit) |
| cart_restricted - cart_full | yaprak sayısı | 8.900 | 15.000 | +6.1000 ± 1.7540 * | 1/10 (1 eşit) |
| cart_random - cart_full | ROC-AUC (satır) | 0.616 | 0.549 | -0.0673 ± 0.0094 * | 0/10 (0 eşit) |
| cart_random - cart_full | ROC-AUC (kaza) | 0.618 | 0.545 | -0.0727 ± 0.0098 * | 0/10 (0 eşit) |
| cart_random - cart_full | yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.270 | -0.1019 ± 0.0132 * | 0/10 (0 eşit) |
| cart_random - cart_full | yakalama @ %30 yanlış alarm (kaza) | 0.502 | 0.380 | -0.1222 ± 0.0165 * | 0/10 (0 eşit) |
| cart_random - cart_full | yaprak sayısı | 8.900 | 5.860 | -3.0400 ± 0.9022 * | 8/10 (0 eşit) |
| cart_restricted - cart_random | ROC-AUC (satır) | 0.549 | 0.610 | +0.0609 ± 0.0068 * | 10/10 (0 eşit) |
| cart_restricted - cart_random | ROC-AUC (kaza) | 0.545 | 0.616 | +0.0706 ± 0.0079 * | 10/10 (0 eşit) |
| cart_restricted - cart_random | yakalama @ %20 yanlış alarm (kaza) | 0.270 | 0.364 | +0.0938 ± 0.0109 * | 10/10 (0 eşit) |
| cart_restricted - cart_random | yakalama @ %30 yanlış alarm (kaza) | 0.380 | 0.502 | +0.1221 ± 0.0141 * | 10/10 (0 eşit) |
| cart_restricted - cart_random | yaprak sayısı | 5.860 | 15.000 | +9.1400 ± 1.8309 * | 1/10 (0 eşit) |
| c45_path - c45_full | ROC-AUC (satır) | 0.595 | 0.593 | -0.0018 ± 0.0044 | 2/10 (0 eşit) |
| c45_path - c45_full | ROC-AUC (kaza) | 0.612 | 0.610 | -0.0017 ± 0.0016 | 2/10 (0 eşit) |
| c45_path - c45_full | yakalama @ %20 yanlış alarm (kaza) | 0.369 | 0.367 | -0.0018 ± 0.0042 | 5/10 (0 eşit) |
| c45_path - c45_full | yakalama @ %30 yanlış alarm (kaza) | 0.506 | 0.505 | -0.0016 ± 0.0023 | 3/10 (2 eşit) |
| c45_path - c45_full | yaprak sayısı | 27.500 | 22.500 | -5.0000 ± 1.9720 * | 7/10 (0 eşit) |

`*` = fark iki standart hatadan büyük.

## 4. Ağaç yapısının kararlılığı

Seçilen modelin her fold'da kullandığı alanlar; ortalama ikili Jaccard benzerliği (1 = her fold'da aynı alanlar).

| Kol | Jaccard | Kullanılan farklı alan | Alanlar (kaç fold'da) |
|---|---|---|---|
| CART, tüm değişkenler | 0.82 | 8 | Weather_conditions (10), Age_band_of_driver (10), Number_of_vehicles_involved (10), Time_period (9), Light_conditions (9), Day_of_week (9), Types_of_Junction (3), Type_of_vehicle (1) |
| CART + kural değişkenleri (0/1) | 0.82 | 8 | Weather_conditions (10), Age_band_of_driver (10), Number_of_vehicles_involved (10), Time_period (9), Light_conditions (9), Day_of_week (9), Types_of_Junction (3), Type_of_vehicle (1) |
| CART, sadece kural alanları | 0.55 | 12 | Light_conditions (10), Number_of_vehicles_involved (10), Time_period (9), Day_of_week (8), Age_band_of_driver (7), Weather_conditions (7), Vehicle_driver_relation (5), Area_accident_occured (5), Types_of_Junction (4), Road_surface_conditions (2), Type_of_vehicle (2), Vehicle_movement (1) |
| CART, aynı sayıda rastgele alan | 0.19 | 17 | Age_band_of_driver (20), Weather_conditions (20), Light_conditions (20), Type_of_vehicle (18), Day_of_week (17), Time_period (16), Types_of_Junction (16), Number_of_vehicles_involved (16), Area_accident_occured (13), Cause_of_accident (5), Road_surface_conditions (4), Type_of_collision (2), Defect_of_vehicle (2), Educational_level (1), Vehicle_movement (1), Lanes_or_Medians (1), Vehicle_driver_relation (1) |
| C4.5, kısıtsız | 0.75 | 9 | Time_period (10), Light_conditions (10), Vehicle_driver_relation (10), Number_of_vehicles_involved (10), Day_of_week (9), Weather_conditions (8), Sex_of_driver (6), Road_surface_conditions (6), Types_of_Junction (6) |
| C4.5, yol kısıtlı | 0.72 | 8 | Time_period (10), Number_of_vehicles_involved (10), Light_conditions (9), Vehicle_driver_relation (9), Day_of_week (8), Weather_conditions (5), Types_of_Junction (2), Road_surface_conditions (1) |

## 5. Seçim ayrıntısı

| Kol | En iyi aday | 1-SE eşiği | Seçilen |
|---|---|---|---|
| CART, tüm değişkenler | `ccp_0p0015` | 0.6082 | `ccp_0p0015` |
| CART + kural değişkenleri (0/1) | `ccp_0p0015` | 0.6082 | `ccp_0p0015` |
| CART, sadece kural alanları | `ccp_0p001` | 0.6042 | `ccp_0p001` |
| CART, aynı sayıda rastgele alan | `ccp_0p001` | 0.5446 | `ccp_0p001` |
| C4.5, kısıtsız | `cf_0p01` | 0.5888 | `cf_0p01` |
| C4.5, yol kısıtlı | `cf_0p05` | 0.5904 | `cf_0p01` |

## Yeniden üretme

```
python experiments/azra_rule_restricted_tree.py --run-name azra_rule_restricted_v1
```
