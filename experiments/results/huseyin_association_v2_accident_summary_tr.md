# Birliktelik kuralları: kaza düzeyinde sayım ve ilginç birliktelikler (huseyin_association_v2_accident)

Ayrıntılı anlatım: `experiments/results/huseyin_association_v2_accident_explainer.html` · Tüm tablolar: `experiments/results/huseyin_association_v2_accident.md`. Bu dosya `huseyin_association_accident_explainer.py` ile üretildi.

## Ne değişti?

- Sayım birimi satırdan kazaya geçti: 9.853 development satırı = 5.204 kaza. Kaza X'i içerir ⇔ en az bir satırı X'in bütün koşullarını taşır; kaza ciddi ⇔ en az bir satırı ciddi. Support, lift, Fisher + BH, productive testi, çapraz tekrar ve permütasyon hepsi kaza sayıyor. Holdout kullanılmadı.
- Ciddi kaza taban oranı satırda %15,4, kazada %17,1: çok araçlı (çoğu hafif) kazalar satır sayımında birden fazla kez sayılıyordu. Tek araç kuralının lift'i 1,84 → 1,62.

## Satır vs kaza sayımı

- Kural: 21 → 22; güçlü (productive + ≥4/5 tekrar): 9 → 9; ortak kural sadece 5.
- Görülmemiş parçada lift > 1 (her biri kendi biriminde): %64 → %84; medyan lift 1,87 → 1,20 yerine 2,01 → 1,61.
- İki kural kümesi aynı parçalarda iki birimle de ölçüldü: kaza sayımıyla seçilenler %84, satır sayımıyla seçilenler %63 tutuyor. Fark seçimden geliyor; çapraz tekrarda seçilen tek araçlı kuralların hepsi görülmemiş kazalarda lift > 1 verdi.
- Sahte kural deneyi (kaza düzeyinde karıştırma): bizim ayar 0, filtresiz 76,5 sahte kural.
- Fatal: tek kural (lambalı karanlık + tek araç, lift 3,47, 3/5 tekrar).

## İlginç birliktelikler (keşif)

- Karanlık tek araçlı kazalarda tehlikeli, çok araçlıda etkisi görülmüyor: karanlık OR tek araçta 1,59, çok araçta 0,95; etkileşim OR 1,68 (p = 0,002), 5/5 fold. Saat değil ışık. Keşif bulgusu: 164 çiftlik taramada BH sonrası q = 0,08.
- Şiddet basamağı: tek araç ciddiyeti artırıyor (OR 2,57) ama ciddi kazanın ölümlü olma payını değil (OR 1,01); lambalı karanlık ölümlü payını artırıyor (OR 2,36).
- 18 yaş altı sürücü: ham OR 1,22 (anlamsız), araç sayısına göre düzeltilmiş 1,50 (5/5 fold). Kamyon türleri zıt yönde; birleştirince etki kayboluyor.
- Sistematik tarama (62.437 alt grup): 16 sağlam risk grubu (seçime duyarlı tekrar), bunlardan 14 tanesi tek araç içeriyor; koruyucu gruplar zayıf tekrar ediyor.
- Gizli sinerji yok: 164 bağlam çiftinde BH sonrası anlamlı etkileşim 0.
- Veri kalitesi: aynı kazanın satırlarında kaza bölgesi, şerit, çarpışma türü neredeyse rastgele değişiyor; tek araçlı satırlarda "araç–araç çarpışması" payı %72; yaş ile deneyim bağımsız.

## Dikkat

- Keşif bölümündeki soruların bir kısmı development verisine bakıldıktan sonra soruldu; fold tutarlılığı doğrulama değil.
- Ayarlar (config.ASSOCIATION) satır sayımı için seçilmişti; değiştirilmedi.
- Kurallar birlikte görülmeyi gösterir, nedensellik değil. Holdout bütün kararlar dondurulduktan sonra bir kez açılmalı.
