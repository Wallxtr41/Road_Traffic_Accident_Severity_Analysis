# Birliktelik kuralları: kısa özet (huseyin_association_v1)

Ayrıntılı anlatım: `experiments/results/huseyin_association_v1_explainer.html` · Tüm tablolar: `experiments/results/huseyin_association_v1.md`. Bu dosya `huseyin_association_explainer.py` ile üretildi.

## Ne yaptık?

- Ekibin ortak split'inin **sadece development setinde** (9.852 satır) `X → Serious` ve `X → Fatal` kuralları arandı; holdout kullanılmadı.
- Yöntem: kendi yazdığımız Apriori + multiple minimum support (MIS = max(0.1 × support, 0.003)), lift ≥ 1,2, koşul ≥ 30 satır, improvement ≥ 0,02, Fisher exact + Benjamini–Hochberg.
- Eklenenler: productive testi (her koşul katkı yapıyor mu), kaza bazlı 5 parçalı çapraz tekrar, 19 ayarlı duyarlılık analizi, sahte kural (permütasyon) deneyi, karar ağacı ile karşılaştırma, 10 otomatik kontrol.

## Ne bulduk?

- Serious için **19 kural**. Productive: 12; hem productive hem en az 4/5 tekrarda yeniden bulunan: 11.
- En güçlü güvenilir kural: **Karanlık, aydınlatma yok + Hava normal** → ciddi kaza oranı %33,7 (genel %15,4), lift 2,18, 95 satır ≈ 51 kaza.
- Tutarlı risk faktörleri: aydınlatmasız karanlık, tek araçlı kaza, kavşak olmayan yer, gece 00–06, 18 yaş altı sürücü.
- Görülmemiş veride riski artırmaya devam eden kural oranı %79; medyan lift 1,75 → 1,36 (seçim etkisi).
- Çoklu test: hedef rastgele karıştırılınca filtresiz yöntem ortalama 17,3 sahte kural buluyor, bizim ayarımız 0,0.
- Fatal: tek kural (**Karanlık, lambalar yanıyor + Tek araç**, lift 3,71). Filtre gevşetilince 73 kural çıkıyor ama görülmemiş veride riski artıranların oranı sadece %58, anlamlı olanların %14; veri çok az (118 satır ≈ 69 kaza).
- Karar ağacı ile ortak nokta tek araçlı kaza; ağacın en riskli yaprağı (tek araç + 18 yaş altı) MMS eşiğine takılıyor, kuralların bulduğu karanlık / kavşak etkisi ağaçta yok. İki yöntem birbirini tamamlıyor.

## Dikkat

- Bir satır bir kaza değil (kaza başına ≈1,7 satır). Çapraz tekrar bunu hesaba katıyor; ekibin ortak split'i ise satır bazlı. Bu, ileride ekipçe ele alınmalı.
- Kurallar birlikte görülmeyi gösterir, nedensellik değil.
