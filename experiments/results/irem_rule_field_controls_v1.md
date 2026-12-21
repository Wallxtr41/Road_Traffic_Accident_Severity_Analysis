# Kural alanları basit bir filtreden daha iyi değişken mi seçiyor? (split v2)

Split v2 development, satır kolu, 10 inner fold. Holdout kullanılmadı. `azra_rule_restricted_tree.py`'nin "CART, sadece kural alanları" kolu için iki ek kontrol.

**Soru.** Azra'nın raporunda ağaç sadece kurallarda geçen değişkenlerle (F) sınırlanınca ROC-AUC 0,610, aynı sayıda rastgele değişkenle 0,549. Bu fark kuralların değişken seçmede iyi olduğunu mu gösteriyor, yoksa rastgele çekilişte en güçlü değişken olan araç sayısı (ağacın ilk sorusu) bazen dışarıda kaldığı için mi?

**Yeni kollar** (ikisi de F ile aynı sayıda değişken, fold'da sadece eğitim verisiyle):
- *Araç sayısı + rastgele:* araç sayısı her zaman var, kalan |F| − 1 değişken rastgele (fold başına 5 çekiliş).
- *Filtre:* eğitim satırlarında hedefle en ilişkili |F| değişken (Cramér's V). Kural çıkarmadan, tek değişkenli, en basit seçim.
Tüm kollar CART Gini, aynı `ccp_alpha` ızgarası, satır ROC-AUC + 1-SE ile seçim (Azra ile aynı).

**Kontrol:**
- Fold kural alanları (F) 10/10 fold'da Azra'nınkiyle aynı.
- `cart_full`: 8 aday × 10 fold skorları ve 1-SE seçimi Azra'nınkiyle aynı (en büyük fark 5e-06).
- `cart_restricted`: 8 aday × 10 fold skorları ve 1-SE seçimi Azra'nınkiyle aynı (en büyük fark 5e-06).
- `cart_random`: 8 aday × 10 fold skorları ve 1-SE seçimi Azra'nınkiyle aynı (en büyük fark 5e-06).

## 1. Sonuçlar

|F| fold başına ortalama 9.7 (en az 7, en çok 12).

| Değişken seti | Seçilen (1-SE) | ROC-AUC satır | ROC-AUC kaza | Yakalama @ %30 yanlış alarm (kaza) | Ort. yaprak |
|---|---|---|---|---|---|
| Tüm değişkenler (23) | `ccp_0p0015` | 0.616 ± 0.026 | 0.618 ± 0.019 | 0.502 | 8.9 |
| Kural alanları F | `ccp_0p001` | 0.610 ± 0.018 | 0.616 ± 0.013 | 0.502 | 15.0 |
| Rastgele |F| değişken | `ccp_0p001` | 0.549 ± 0.014 | 0.545 ± 0.019 | 0.380 | 5.9 |
| Araç sayısı + rastgele (|F| − 1) | `ccp_0p001` | 0.597 ± 0.020 | 0.612 ± 0.017 | 0.495 | 8.0 |
| Filtre: hedefle en ilişkili |F| değişken | `ccp_0p0015` | 0.607 ± 0.026 | 0.612 ± 0.019 | 0.496 | 7.2 |

Ortalama ± std (10 fold). Rastgele kollarda her fold'un skoru 5 çekilişin ortalaması.

## 2. Eşleştirilmiş karşılaştırmalar (aynı fold'lar, seçilen adaylar)

Fark = kural alanları − kontrol. `*` = fark iki standart hatadan büyük. Yaprak sayısında "kural alanları daha iyi" = daha az yaprak.

| Kontrol | Metrik | Kontrol | Kural alanları | Fark ± SH | Kural alanlarının daha iyi olduğu fold |
|---|---|---|---|---|---|
| Rastgele |F| değişken | ROC-AUC (satır) | 0.549 | 0.610 | +0.0609 ± 0.0068 * | 10/10 |
| Rastgele |F| değişken | ROC-AUC (kaza) | 0.545 | 0.616 | +0.0706 ± 0.0079 * | 10/10 |
| Rastgele |F| değişken | yakalama @ %20 yanlış alarm (kaza) | 0.270 | 0.364 | +0.0938 ± 0.0109 * | 10/10 |
| Rastgele |F| değişken | yakalama @ %30 yanlış alarm (kaza) | 0.380 | 0.502 | +0.1221 ± 0.0141 * | 10/10 |
| Rastgele |F| değişken | yaprak sayısı | 5.860 | 15.000 | +9.1400 ± 1.8309 * | 1/10 |
| Araç sayısı + rastgele (|F| − 1) | ROC-AUC (satır) | 0.597 | 0.610 | +0.0128 ± 0.0067 | 9/10 |
| Araç sayısı + rastgele (|F| − 1) | ROC-AUC (kaza) | 0.612 | 0.616 | +0.0039 ± 0.0042 | 7/10 |
| Araç sayısı + rastgele (|F| − 1) | yakalama @ %20 yanlış alarm (kaza) | 0.370 | 0.364 | -0.0053 ± 0.0066 | 5/10 |
| Araç sayısı + rastgele (|F| − 1) | yakalama @ %30 yanlış alarm (kaza) | 0.495 | 0.502 | +0.0069 ± 0.0055 | 6/10 |
| Araç sayısı + rastgele (|F| − 1) | yaprak sayısı | 7.960 | 15.000 | +7.0400 ± 2.0365 * | 2/10 |
| Filtre: hedefle en ilişkili |F| değişken | ROC-AUC (satır) | 0.607 | 0.610 | +0.0034 ± 0.0071 | 6/10 |
| Filtre: hedefle en ilişkili |F| değişken | ROC-AUC (kaza) | 0.612 | 0.616 | +0.0037 ± 0.0049 | 6/10 |
| Filtre: hedefle en ilişkili |F| değişken | yakalama @ %20 yanlış alarm (kaza) | 0.372 | 0.364 | -0.0081 ± 0.0066 | 3/10 (1 eşit) |
| Filtre: hedefle en ilişkili |F| değişken | yakalama @ %30 yanlış alarm (kaza) | 0.496 | 0.502 | +0.0056 ± 0.0069 | 5/10 |
| Filtre: hedefle en ilişkili |F| değişken | yaprak sayısı | 7.200 | 15.000 | +7.8000 ± 1.1333 * | 0/10 |

## 3. Hangi değişkenler seçiliyor?

- Azra'nın rastgele kolunda araç sayısı 50 çekilişten 16 tanesinde (%32) sette vardı. Kural alanlarında ve filtrede her fold'da var.
- Kural alanları ile filtre fold başına ortalama 6.2 / 9.7 değişkende örtüşüyor.
- Filtrenin seçip kuralların (neredeyse) hiç seçmediği değişkenler: Type_of_vehicle (10/10 fold), Cause_of_accident (10/10 fold).
- Kuralların seçip filtrenin (neredeyse) hiç seçmediği değişkenler: Vehicle_driver_relation (9/10 fold), Driving_experience (7/10 fold).

Filtrenin en güçlü bulduğu değişkenler (fold 1'de Cramér's V): Number_of_vehicles_involved 0.156, Age_band_of_driver 0.072, Type_of_vehicle 0.069, Cause_of_accident 0.058, Time_period 0.058, Area_accident_occured 0.050.

## Sonuç

- **Rastgele kontrolle aradaki farkın çoğu araç sayısından geliyor.** Kural alanları − rastgele: +0.061 (satır ROC-AUC). Araç sayısı rastgele sete hep konunca fark +0.013 ± 0.007 (9/10 fold); fark sınırda (1.9 standart hata): kural alanları biraz önde ama ayırt etmek için yeterli değil.
- **Basit filtre kurallar kadar iyi.** Kural alanları − filtre: satır ROC-AUC +0.0034 ± 0.0071 (6/10 fold), kaza ROC-AUC +0.0037 ± 0.0049. İkisi ayırt edilemiyor. Filtre bu skora daha küçük ağaçla ulaşıyor: ortalama 7.2 yaprak, kural alanlarında 15.0.

Kurallar doğru değişkenleri buluyor, ama kural çıkarmadan yapılan tek değişkenli bir filtreden daha iyisini yapmıyor. Bu, ekibin genel bulgusuyla uyumlu: birliktelik kuralları yorum için değerli (hangi koşullar birlikte riskli), ama karar ağacına tahmin açısından yeni bilgi katmıyor.

## Notlar

- Kurallar, F ve Azra'nın rastgele çekilişleri `azra_rule_restricted_tree.py`'nin fonksiyonlarıyla, aynı tohumlarla yeniden üretildi; yukarıdaki kontrol bunu doğruluyor.
- Filtre tek değişkenli (her değişken hedefle ayrı ayrı); kurallar ise koşul birleşimleri arıyor. Filtrenin kurallar kadar iyi olması, değişken seçimi için birleşimlerin gerekmediğini gösterir.
- Cramér's V çok kategorili değişkenleri (ör. Cause_of_accident) hafif kayırabilir; bu yüzden filtre "en iyi olası seçim" değil, en basit makul seçim.
- Holdout açılmadı.
