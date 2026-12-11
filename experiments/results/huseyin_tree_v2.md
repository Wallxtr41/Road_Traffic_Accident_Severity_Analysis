# Karar ağacı seçimi, split v2 (satır bazlı ve kaza bazlı)

Split v2 development: 9,853 satır, 5,204 kaza. Holdout kullanılmadı. CV: split v2'nin 10 inner fold'u, kazalar bölünmeden. Önişleme her fold'da sadece eğitim satırlarından.

Aday ızgarası Azra'nınki (28 aday, `azra_final_selection.candidate_grid`). 1-SE kuralı da aynı: en iyi ortalamanın bir standart hatası (std/√k) içindeki adaylardan, development'ın tamamında eğitilince en az yaprağı olan seçilir.

- **row**: her satır bir örnek, hedef satırın şiddeti.
- **accident**: her kaza bir örnek, hedef = en az bir satırı ciddi. Kaza düzeyi sütunlar olduğu gibi, diğerleri "kazanın en az bir satırında bu değer var mı" 0/1 sütunları.
- **accident_nomiss**: accident ile aynı, ama "Missing" (kayıtsız) değerlerinin 0/1 sütunları yok. Duyarlılık kolu; nedeni aşağıdaki yaş notunda.

Her kol iki birimde de ölçüldü: row kolunun kaza skoru = kazanın satırlarının en yüksek P(ciddi)'si; kaza kollarının satır skoru = kazanın skoru. Seçim her kolun kendi biriminde ROC-AUC ile.

## Seçilen modeller

| Kol | Seçilen (1-SE) | Yaprak | ROC-AUC satır | ROC-AUC kaza | Ciddi yakalama @ %30 yanlış alarm (kaza) | En riskli grup (kaza): yanlış alarm / yakalama |
|---|---|---|---|---|---|---|
| row | `CART_gini_ccp_0p0015` | 10 | 0.616 ± 0.026 | 0.618 ± 0.019 | 0.502 ± 0.036 | 19% / 35% |
| accident | `CART_gini_ccp_0p002` | 3 | 0.607 ± 0.027 | 0.622 ± 0.019 | 0.498 ± 0.029 | 21% / 39% |
| accident_nomiss | `CART_entropy_ccp_0p005` | 2 | 0.581 ± 0.018 | 0.605 ± 0.016 | 0.493 ± 0.028 | 24% / 45% |

Ortalama ± std, 10 fold. Yaprak: development'ın tamamında eğitilen ağaç.

- **@ %30 yanlış alarm:** yanlış alarm oranı tam %30 iken yakalanan ciddi kaza oranı. Ağaçların az yaprağı olduğu için ROC noktaları arasında doğrusal ara değer alındı (sınırdaki yaprağın kazalarının bir kısmını işaretlemek demek).
- **En riskli grup:** ağacın en yüksek skorlu yaprağı (ya da yaprakları) tek başına işaretlenince yanlış alarm ve yakalama oranı. Bu grubun yanlış alarm oranı zaten %10–%20 civarında ya da üstünde olduğu için %10 ve %20'deki değerler sadece bu noktanın doğrusal ara değeri; kolları ayırt etmiyor, bu yüzden tabloda yok.
- **PR-AUC** de tabloda yok: az yapraklı ağaçlarda skorlar çok sayıda eşitlik içeriyor ve PR-AUC'nin hesaplanma biçimi eşitliklere duyarlı. Değerler `comparison.csv` içinde duruyor.

## Kollar aynı fold'larda (eşleştirilmiş karşılaştırma)

Seçilen modeller, aynı 10 test fold'unda. Fark = ikinci kol − birinci kol.

| Karşılaştırma | Metrik | Ortalama fark ± standart hata | İkinci kolun daha iyi olduğu fold |
|---|---|---|---|
| accident − row | ROC-AUC (kaza) | +0.0042 ± 0.0043 | 6/10 |
| accident − row | ROC-AUC (satır) | -0.0094 ± 0.0059 | 4/10 |
| accident − row | yakalama @ %30 yanlış alarm (kaza) | -0.0040 ± 0.0047 | 4/10 |
| accident_nomiss − accident | ROC-AUC (kaza) | -0.0176 ± 0.0035 | 0/10 |
| accident_nomiss − accident | ROC-AUC (satır) | -0.0260 ± 0.0052 | 0/10 |
| accident_nomiss − accident | yakalama @ %30 yanlış alarm (kaza) | -0.0046 ± 0.0008 | 0/10 |

Fark iki standart hatadan küçükse kollar bu veriyle ayırt edilemiyor demektir.

## row: aileler (satır ROC-AUC ile)

Genel 1-SE eşiği: 0.608 (en iyi: `CART_entropy_ccp_0p002`, 0.617, 14 yaprak). Her ailede eşiği geçen adaylardan en az yapraklısı; eşiği geçen yoksa ailenin en iyisi (✗ ile). Seçilen model kalın.

| Aile | Aday | Eşik | Yaprak | ROC-AUC (satır) | ROC-AUC (kaza) | Recall@0,5 (kendi birimi) |
|---|---|---|---|---|---|---|
| C4.5 + pessimistic pruning | C45_cf_0p01 | ✗ | 32 | 0.595 ± 0.019 | 0.612 ± 0.014 | 0.368 ± 0.040 |
| C4.5 unpruned (config) | C45_unpruned_depth_5 | ✗ | 108 | 0.592 ± 0.024 | 0.614 ± 0.023 | 0.354 ± 0.041 |
| CART entropy + ccp_alpha | CART_entropy_ccp_0p002 | ✓ | 14 | 0.617 ± 0.027 | 0.621 ± 0.022 | 0.453 ± 0.145 |
| CART gini + ccp_alpha | **CART_gini_ccp_0p0015** | ✓ | 10 | 0.616 ± 0.026 | 0.618 ± 0.019 | 0.392 ± 0.068 |
| CART gini + max_depth | CART_gini_depth_6 | ✓ | 36 | 0.612 ± 0.024 | 0.612 ± 0.020 | 0.398 ± 0.073 |

Development'ın tamamında eğitilen `CART_gini_ccp_0p0015`: 10 yaprak, derinlik 6, 9,853 örnek (satır), ciddi oranı 15.4%.

En riskli yapraklar (destek ≥ 30):

```
1. IF Number_of_vehicles_involved = 1
   THEN ciddi oranı = 28.4% (n = 1607, lift = 1.84)
2. IF Number_of_vehicles_involved not in {1, 2} AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Day_of_week != Monday AND Time_period != Afternoon (12-18)
   THEN ciddi oranı = 23.3% (n = 557, lift = 1.51)
3. IF Number_of_vehicles_involved = 2 AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Day_of_week != Monday AND Time_period != Afternoon (12-18)
   THEN ciddi oranı = 14.8% (n = 2535, lift = 0.96)
4. IF Number_of_vehicles_involved = 2 AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Day_of_week != Monday AND Time_period = Afternoon (12-18)
   THEN ciddi oranı = 14.2% (n = 1640, lift = 0.92)
5. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver != Missing AND Weather_conditions = Normal AND Day_of_week = Monday AND Light_conditions = Daylight
   THEN ciddi oranı = 12.5% (n = 599, lift = 0.81)
6. IF Number_of_vehicles_involved != 1 AND Age_band_of_driver != Missing AND Weather_conditions != Normal AND Day_of_week != Saturday
   THEN ciddi oranı = 11.3% (n = 1135, lift = 0.73)
```

Değişken önemi (sıfırdan büyük): Number_of_vehicles_involved 0.679, Day_of_week 0.086, Age_band_of_driver 0.075, Light_conditions 0.073, Weather_conditions 0.048, Time_period 0.038

## accident: aileler (kaza ROC-AUC ile)

Genel 1-SE eşiği: 0.618 (en iyi: `CART_gini_depth_2`, 0.625, 4 yaprak). Her ailede eşiği geçen adaylardan en az yapraklısı; eşiği geçen yoksa ailenin en iyisi (✗ ile). Seçilen model kalın.

| Aile | Aday | Eşik | Yaprak | ROC-AUC (satır) | ROC-AUC (kaza) | Recall@0,5 (kendi birimi) |
|---|---|---|---|---|---|---|
| C4.5 + pessimistic pruning | C45_cf_0p01 | ✗ | 7 | 0.575 ± 0.038 | 0.593 ± 0.029 | 0.458 ± 0.033 |
| C4.5 unpruned (config) | C45_unpruned_depth_5 | ✗ | 30 | 0.593 ± 0.033 | 0.606 ± 0.025 | 0.453 ± 0.038 |
| CART entropy + ccp_alpha | CART_entropy_ccp_0p003 | ✓ | 4 | 0.603 ± 0.025 | 0.621 ± 0.019 | 0.451 ± 0.031 |
| CART gini + ccp_alpha | **CART_gini_ccp_0p002** | ✓ | 3 | 0.607 ± 0.027 | 0.622 ± 0.019 | 0.452 ± 0.032 |
| CART gini + max_depth | CART_gini_depth_2 | ✓ | 4 | 0.608 ± 0.027 | 0.625 ± 0.020 | 0.452 ± 0.032 |

Development'ın tamamında eğitilen `CART_gini_ccp_0p002`: 3 yaprak, derinlik 2, 5,204 örnek (kaza), ciddi oranı 17.1%.

En riskli yapraklar (destek ≥ 30):

```
1. IF Number_of_vehicles_involved = 1
   THEN ciddi oranı = 27.8% (n = 1448, lift = 1.62)
2. IF Number_of_vehicles_involved != 1 AND [hiçbir satırda Age_band_of_driver=Missing değil]
   THEN ciddi oranı = 14.3% (n = 2882, lift = 0.83)
3. IF Number_of_vehicles_involved != 1 AND [en az bir satırda Age_band_of_driver=Missing]
   THEN ciddi oranı = 8.8% (n = 874, lift = 0.52)
```

Değişken önemi (sıfırdan büyük): Number_of_vehicles_involved 0.874, Age_band_of_driver=Missing 0.126

## accident_nomiss: aileler (kaza ROC-AUC ile)

Genel 1-SE eşiği: 0.599 (en iyi: `CART_gini_depth_6`, 0.608, 37 yaprak). Her ailede eşiği geçen adaylardan en az yapraklısı; eşiği geçen yoksa ailenin en iyisi (✗ ile). Seçilen model kalın.

| Aile | Aday | Eşik | Yaprak | ROC-AUC (satır) | ROC-AUC (kaza) | Recall@0,5 (kendi birimi) |
|---|---|---|---|---|---|---|
| C4.5 + pessimistic pruning | C45_cf_0p1 | ✗ | 29 | 0.579 ± 0.037 | 0.596 ± 0.030 | 0.492 ± 0.048 |
| C4.5 unpruned (config) | C45_unpruned_depth_5 | ✗ | 27 | 0.579 ± 0.035 | 0.595 ± 0.024 | 0.455 ± 0.035 |
| CART entropy + ccp_alpha | **CART_entropy_ccp_0p005** | ✓ | 2 | 0.581 ± 0.018 | 0.605 ± 0.016 | 0.452 ± 0.032 |
| CART gini + ccp_alpha | CART_gini_ccp_0p002 | ✓ | 2 | 0.577 ± 0.019 | 0.602 ± 0.017 | 0.453 ± 0.033 |
| CART gini + max_depth | CART_gini_depth_2 | ✓ | 4 | 0.580 ± 0.024 | 0.607 ± 0.019 | 0.455 ± 0.028 |

Development'ın tamamında eğitilen `CART_entropy_ccp_0p005`: 2 yaprak, derinlik 1, 5,204 örnek (kaza), ciddi oranı 17.1%.

En riskli yapraklar (destek ≥ 30):

```
1. IF Number_of_vehicles_involved = 1
   THEN ciddi oranı = 27.8% (n = 1448, lift = 1.62)
2. IF Number_of_vehicles_involved != 1
   THEN ciddi oranı = 13.0% (n = 3756, lift = 0.76)
```

Değişken önemi (sıfırdan büyük): Number_of_vehicles_involved 1.000

## Not: sürücü yaşı "Missing" bölünmesi bir kayıt izi olabilir

Kaza kolunun ağacında "yaşı kayıtsız sürücü" bölünmesi var. Development satırlarında:
- Yaş kayıtsız oranı 13%; kadın sürücülerde 80%, diğerlerinde 9%.
- Ham dosya sırasıyla 10 bloğa bölününce kayıtsız oranı bloktan bloğa 4% ile 21% arasında değişiyor: kayıtsızlık dosyanın belirli kısımlarında yoğun.
- Ciddi oranı yaş kayıtsızsa 10.7%, kayıtlıysa 16.1% (fark -5.4 puan). Aynı blok içinde (Mantel-Haenszel) -4.1 puan, aynı blok ve cinsiyet içinde -5.5 puan.

Yani kayıtsızlık rastgele değil (cinsiyete ve dosya konumuna bağlı), ama şiddetle ilişkisini dosya konumu ya da cinsiyet tek başına açıklamıyor. Bölünme gerçek bir sinyal de olabilir, kayıt düzeninin bir izi de. Bu yüzden **accident_nomiss** kolu "Missing" göstergeleri olmadan aynı seçimi yapıyor; eşleştirilmiş tabloda iki kaza kolu arasındaki fark bu bölünmenin performansa katkısını gösteriyor.

Sonuç: göstergeler çıkarılınca kaza ROC-AUC -0.018 değişiyor ve ikinci kol 0/10 fold'da daha iyi. Yani "Missing" bu veride tahmine katkı sağlıyor; katkının kayıt düzeninden gelmesi mümkün ve başka biçimde kaydedilmiş bir veride tutmayabilir. Göstergeler olmadan seçilen ağaç (`CART_entropy_ccp_0p005`, 2 yaprak) sadece "tek araç mı" sorusundan oluşuyor; temkinli bir karşılaştırma temeli olarak kullanılabilir.

## Notlar

- Azra'nın v1 seçimi (`CART_gini_ccp_0p001`): satır ROC-AUC 0.609 ± 0.031, 11 yaprak. O seçim satırları rastgele bölen fold'larla yapıldı (aynı kaza eğitimde ve testte) ve v1'in development satırlarıyla; bu yüzden fark tek başına sızıntının etkisi değil.
- Eşik 0,5 (class_weight=balanced). Recall@0,5 bu eşikte; ROC-AUC ve yanlış alarm sütunları eşikten bağımsız.
- Holdout açılmadı. Sonraki adım: association kurallarını fold içinde eğitim kazalarından çıkarıp ağaca 0/1 değişken olarak eklemek ve aynı fold'larda karşılaştırmak.
