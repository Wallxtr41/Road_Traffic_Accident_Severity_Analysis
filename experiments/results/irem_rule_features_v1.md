# Association kuralları ağaca 0/1 değişken olarak: katkı var mı? (split v2)

Split v2 development: 9,853 satır, 5,204 kaza. Holdout kullanılmadı. CV: split v2'nin 10 inner fold'u (`huseyin_tree_v2` ile aynı fold'lar ve aynı önişleme).

**Tasarım.** Her fold'da kurallar sadece o fold'un eğitim kazalarından çıkarıldı (`huseyin_association_rules.mine_targets`, kaza sayan hali, `config.ASSOCIATION` ayarları, hedef Serious). Her kural bir 0/1 sütun oldu: satır kolunda "satır kuralın bütün koşullarını taşıyor mu", kaza kollarında "kazanın en az bir satırı taşıyor mu". Ağaç bu sütunlarla ve onlarsız, aynı fold'larda eğitildi. Karşılaştırma eşikten bağımsız metriklerle (ROC-AUC ve aynı yanlış alarm oranında yakalama), yani eşik seçiminden gelen yanılgı yok.

**Hangi kurallar sütun oldu.** Birincil analizde en az 2 koşullu kurallar (etkileşimler). Tek koşullu bir kural (ör. "tek araç") ağacın one-hot kodlamasında zaten olan sütunun birebir kopyası; ağaca yeni bilgi vermez, sadece iki özdeş sütundan hangisinin seçileceğini değiştirir ve "ağaç kuralı kullandı" sayımını şişirir. Tüm kurallarla (tek koşullular dahil) sonuç duyarlılık sütununda.

## 1. Fold kuralları

Fold başına kural sayısı: ortalama 19.9 (en az 16, en çok 28); bunların ortalama 18.7 tanesi en az 2 koşullu. Toplam 46 farklı kural; 5 kural 10 fold'un hepsinde bulundu.

- Kuralların **88%**'i "Number_of_vehicles_involved = 1" (tek araç) koşulunu içeriyor; "tek araç" tek başına da 10/10 fold'da kural. Ağacın ilk ve en güçlü bölünmesi de bu. Yani kurallar çoğunlukla ağacın zaten kurduğu "tek araç" grubunun alt kırılımları.
- Test fold'unda (kural çıkarmaya girmeyen kazalar) lift > 1 olan kural oranı 83%; medyan lift eğitimde 1.96, testte 1.65.
- "Tek araç" içermeyen kurallar (23 (fold, kural) çifti, 12 farklı kural) test fold'unda tutmuyor: birleşik test lift'i 0.69 (239 eşleşmede 28 ciddi), "tek araç" içerenlerde 1.72. Bu kurallara test fold'unda uyan kaza sayısı küçük (medyan 4); tek tek değil, toplu olarak okunmalı. Birleşik sayımda örtüşen kurallar aynı kazayı birden çok kez sayabilir.

En sık bulunan kurallar:

| Kural | Bulunduğu fold | Medyan lift (eğitim → test) |
|---|---|---|
| Number_of_vehicles_involved=1 AND Time_period=Evening (18-24) AND Vehicle_driver_relation=Employee | 10/10 | 2.08 → 1.94 |
| Area_accident_occured=Residential areas AND Number_of_vehicles_involved=1 | 10/10 | 2.06 → 1.86 |
| Light_conditions=Darkness - lights lit AND Number_of_vehicles_involved=1 | 10/10 | 1.88 → 1.82 |
| Number_of_vehicles_involved=1 AND Time_period=Evening (18-24) | 10/10 | 1.87 → 1.92 |
| Number_of_vehicles_involved=1 | 10/10 | 1.62 → 1.61 |
| Day_of_week=Saturday AND Number_of_vehicles_involved=1 | 9/10 | 2.23 → 2.12 |
| Light_conditions=Darkness - lights lit AND Number_of_vehicles_involved=1 AND Vehicle_driver_relation=Employee | 9/10 | 2.02 → 1.98 |
| Number_of_vehicles_involved=1 AND Time_period=Night (00-06) | 9/10 | 1.93 → 1.83 |

## 2. Ağaç, kurallarla ve kurallarsız (v2'de seçilen aday sabit)

Her kolun v2'de seçilen ağacı (aynı hiperparametreler), aynı 10 test fold'unda. Fark = kurallarla − kurallarsız (ortalama ± standart hata). `*` = fark iki standart hatadan büyük. Son sütun: tek koşullular dahil tüm kurallarla aynı fark.

### row (`CART_gini_ccp_0p0015`)

Kontrol: kurallarsız skorlar v2 ile aynı (en büyük fark 5.0e-06, 30 metrik × 10 fold).

| Metrik | Kurallarsız | ≥2 koşullu kurallarla | Fark ± SH | Kurallı halin daha iyi olduğu fold | Tüm kurallarla fark |
|---|---|---|---|---|---|
| ROC-AUC (kaza) | 0.618 | 0.618 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |
| ROC-AUC (satır) | 0.616 | 0.616 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |
| yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.372 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |
| yakalama @ %30 yanlış alarm (kaza) | 0.502 | 0.502 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |

≥2 koşullu kural sütunlarını ağaç 1/10 fold'da kullandı (ortalama önem payı 0%). Ortalama yaprak: kurallarsız 8.9, kurallarla 8.9.

Kullanılan kural sütunları: Light_conditions=Darkness - no lighting AND Number_of_vehicles_involved=1 (1 fold)

### accident (`CART_gini_ccp_0p002`)

Kontrol: kurallarsız skorlar v2 ile aynı (en büyük fark 5.0e-06, 30 metrik × 10 fold).

| Metrik | Kurallarsız | ≥2 koşullu kurallarla | Fark ± SH | Kurallı halin daha iyi olduğu fold | Tüm kurallarla fark |
|---|---|---|---|---|---|
| ROC-AUC (kaza) | 0.622 | 0.622 | -0.0006 ± 0.0006 | 0/10 (8 eşit) | -0.0006 |
| ROC-AUC (satır) | 0.607 | 0.607 | -0.0003 ± 0.0003 | 0/10 (8 eşit) | -0.0003 |
| yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.372 | -0.0003 ± 0.0002 | 0/10 (8 eşit) | -0.0003 |
| yakalama @ %30 yanlış alarm (kaza) | 0.498 | 0.497 | -0.0009 ± 0.0009 | 0/10 (9 eşit) | -0.0009 |

≥2 koşullu kural sütunlarını ağaç 2/10 fold'da kullandı (ortalama önem payı 1%). Ortalama yaprak: kurallarsız 3.2, kurallarla 3.5.

Kullanılan kural sütunları: Light_conditions=Darkness - no lighting AND Owner_of_vehicle=Owner AND Vehicle_movement=Going straight (1 fold); Day_of_week=Saturday AND Number_of_vehicles_involved=1 AND Owner_of_vehicle=Owner (1 fold)

### accident_nomiss (`CART_entropy_ccp_0p005`)

Kontrol: kurallarsız skorlar v2 ile aynı (en büyük fark 5.0e-06, 30 metrik × 10 fold).

| Metrik | Kurallarsız | ≥2 koşullu kurallarla | Fark ± SH | Kurallı halin daha iyi olduğu fold | Tüm kurallarla fark |
|---|---|---|---|---|---|
| ROC-AUC (kaza) | 0.605 | 0.605 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |
| ROC-AUC (satır) | 0.581 | 0.581 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |
| yakalama @ %20 yanlış alarm (kaza) | 0.373 | 0.373 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |
| yakalama @ %30 yanlış alarm (kaza) | 0.493 | 0.493 | +0.0000 ± 0.0000 | 0/10 (10 eşit) | +0.0000 |

≥2 koşullu kural sütunlarını ağaç 0/10 fold'da kullandı (ortalama önem payı 0%). Ortalama yaprak: kurallarsız 2.0, kurallarla 2.0.

## 3. Kurallarla yeniden seçim (28 aday, 1-SE)

Kural sütunları ağacın doğru karmaşıklığını değiştirebileceği için ≥2 koşullu kurallı veride Azra'nın ızgarası ve 1-SE kuralı yeniden uygulandı. Kurallarsız taraf v2'nin seçtiği model.

| Kol | v2 seçimi (kurallarsız) | Kurallarla seçilen | Yaprak (tüm development) | Ağaç kural kullanıyor mu (tüm development) |
|---|---|---|---|---|
| row | `CART_gini_ccp_0p0015` | `CART_gini_ccp_0p0015` | 10 | hayır |
| accident | `CART_gini_ccp_0p002` | `CART_gini_ccp_0p002` | 3 | hayır |
| accident_nomiss | `CART_entropy_ccp_0p005` | `CART_entropy_ccp_0p005` | 2 | hayır |

| Kol | Metrik | v2 seçimi | Kurallarla seçilen | Fark ± SH | Kurallı seçimin daha iyi olduğu fold |
|---|---|---|---|---|---|
| row | ROC-AUC (kaza) | 0.618 | 0.618 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| row | ROC-AUC (satır) | 0.616 | 0.616 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| row | yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.372 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| row | yakalama @ %30 yanlış alarm (kaza) | 0.502 | 0.502 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| accident | ROC-AUC (kaza) | 0.622 | 0.622 | -0.0006 ± 0.0006 | 0/10 (8 eşit) |
| accident | ROC-AUC (satır) | 0.607 | 0.607 | -0.0003 ± 0.0003 | 0/10 (8 eşit) |
| accident | yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.372 | -0.0003 ± 0.0002 | 0/10 (8 eşit) |
| accident | yakalama @ %30 yanlış alarm (kaza) | 0.498 | 0.497 | -0.0009 ± 0.0009 | 0/10 (9 eşit) |
| accident_nomiss | ROC-AUC (kaza) | 0.605 | 0.605 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| accident_nomiss | ROC-AUC (satır) | 0.581 | 0.581 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| accident_nomiss | yakalama @ %20 yanlış alarm (kaza) | 0.373 | 0.373 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |
| accident_nomiss | yakalama @ %30 yanlış alarm (kaza) | 0.493 | 0.493 | +0.0000 ± 0.0000 | 0/10 (10 eşit) |

`row`, kurallarla seçilen ağacın en riskli yaprakları (tüm development, destek ≥ 30):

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
```

`accident`, kurallarla seçilen ağacın en riskli yaprakları (tüm development, destek ≥ 30):

```
1. IF Number_of_vehicles_involved = 1
   THEN ciddi oranı = 27.8% (n = 1448, lift = 1.62)
2. IF Number_of_vehicles_involved != 1 AND [hiçbir satırda Age_band_of_driver=Missing değil]
   THEN ciddi oranı = 14.3% (n = 2882, lift = 0.83)
3. IF Number_of_vehicles_involved != 1 AND [en az bir satırda Age_band_of_driver=Missing]
   THEN ciddi oranı = 8.8% (n = 874, lift = 0.52)
```

`accident_nomiss`, kurallarla seçilen ağacın en riskli yaprakları (tüm development, destek ≥ 30):

```
1. IF Number_of_vehicles_involved = 1
   THEN ciddi oranı = 27.8% (n = 1448, lift = 1.62)
2. IF Number_of_vehicles_involved != 1
   THEN ciddi oranı = 13.0% (n = 3756, lift = 0.76)
```

## 4. Ağaç ve kurallar aynı kazaları mı yakalıyor? (4 grup)

10 fold'un test kazaları birleşik (5,204 kaza). Ağaç: kurallarsız sabit aday, eşik 0.5 (class_weight=balanced). Kural: kaza, kendi fold'unun ≥2 koşullu kurallarından en az birine uyuyor.

**row**

| Grup | Kaza | Ciddi | Ciddi oranı | Tüm ciddilerin payı |
|---|---|---|---|---|
| ikisi de ciddi diyor | 1,326 | 367 | 27.7% | 41% |
| sadece ağaç | 513 | 92 | 17.9% | 10% |
| sadece kural | 131 | 13 | 9.9% | 1% |
| ikisi de demiyor | 3,234 | 418 | 12.9% | 47% |
| toplam | 5,204 | 890 | 17.1% | 100% |

**accident**

| Grup | Kaza | Ciddi | Ciddi oranı | Tüm ciddilerin payı |
|---|---|---|---|---|
| ikisi de ciddi diyor | 1,319 | 366 | 27.7% | 41% |
| sadece ağaç | 129 | 36 | 27.9% | 4% |
| sadece kural | 138 | 14 | 10.1% | 2% |
| ikisi de demiyor | 3,618 | 474 | 13.1% | 53% |
| toplam | 5,204 | 890 | 17.1% | 100% |

**accident_nomiss**

| Grup | Kaza | Ciddi | Ciddi oranı | Tüm ciddilerin payı |
|---|---|---|---|---|
| ikisi de ciddi diyor | 1,319 | 366 | 27.7% | 41% |
| sadece ağaç | 129 | 36 | 27.9% | 4% |
| sadece kural | 138 | 14 | 10.1% | 2% |
| ikisi de demiyor | 3,618 | 474 | 13.1% | 53% |
| toplam | 5,204 | 890 | 17.1% | 100% |

## Sonuç

- **row:** ≥2 koşullu kurallar eklenince kaza ROC-AUC +0.0000 ± 0.0000 (0/10 fold'da daha iyi), %30 yanlış alarmda yakalama +0.0 puan. Fark iki standart hatanın içinde: ayırt edilemiyor.
  Kurallarla yeniden seçimde (`CART_gini_ccp_0p0015`) kaza ROC-AUC farkı +0.0000 ± 0.0000.
- **accident:** ≥2 koşullu kurallar eklenince kaza ROC-AUC -0.0006 ± 0.0006 (0/10 fold'da daha iyi), %30 yanlış alarmda yakalama -0.1 puan. Fark iki standart hatanın içinde: ayırt edilemiyor.
  Kurallarla yeniden seçimde (`CART_gini_ccp_0p002`) kaza ROC-AUC farkı -0.0006 ± 0.0006.
- **accident_nomiss:** ≥2 koşullu kurallar eklenince kaza ROC-AUC +0.0000 ± 0.0000 (0/10 fold'da daha iyi), %30 yanlış alarmda yakalama +0.0 puan. Fark iki standart hatanın içinde: ayırt edilemiyor.
  Kurallarla yeniden seçimde (`CART_entropy_ccp_0p005`) kaza ROC-AUC farkı +0.0000 ± 0.0000.

Kurallar ağaca ölçülebilir bir katkı sağlamıyor. Neden: kuralların büyük çoğunluğu "tek araç" koşulunu içeriyor, yani ağacın zaten ilk bölünmesiyle yakaladığı grubun içinde; "tek araç" dışındaki kurallar ise test fold'larında tekrar etmiyor. Raporlanacak bulgu: iki yöntem aynı ana risk faktörünü (tek araçlı kaza) buluyor; kuralların eklediği alt kırılımlar ağacın sıralamasını değiştirmiyor.

## Notlar

- Kural ayarları Hüseyin'in referans ayarı (`config.ASSOCIATION`, MMS). Kurallar her fold'da yeniden çıkarıldığı için fold'dan fold'a liste değişiyor; sütun adları (`RULE_01`...) fold içinde lift sırası, fold'lar arasında aynı ad aynı kural demek değil (`fold_rules.csv`'de `rule_key`).
- "@ %X yanlış alarm" v2'deki gibi ROC noktaları arasında doğrusal ara değer; iki hal aynı yanlış alarm oranında karşılaştırılıyor.
- Fatal kuralları fold başına 0–5 tane ve fold'lar arasında tekrar etmiyor (Hüseyin'in v2 raporu); bu yüzden değişken yapılmadı.
- Holdout açılmadı.
