# Birliktelik kuralları: kısa özet (huseyin_association_v2, kaza bazlı split v2)

Ayrıntılı anlatım: `experiments/results/huseyin_association_v2_explainer.html` · Tüm tablolar: `experiments/results/huseyin_association_v2.md`. Bu dosya `huseyin_association_explainer.py` ile üretildi.

## Ne yaptık?

- Kaza bazlı split v2'nin **sadece development setinde** (9.853 satır ≈ 5.204 kaza) `X → Serious` ve `X → Fatal` kuralları arandı; holdout kullanılmadı. Bir kazanın bütün satırları aynı tarafta.
- Yöntem: kendi yazdığımız Apriori + multiple minimum support (MIS = max(0.1 × support, 0.003)), lift ≥ 1,2, koşul ≥ 30 satır, improvement ≥ 0,02, Fisher exact + Benjamini–Hochberg.
- Eklenenler: productive testi, kaza bazlı 5 parçalı çapraz tekrar (satır bazlı fold'larla kıyaslı), 19 ayarlı duyarlılık analizi, sahte kural (permütasyon) deneyi, 10 otomatik kontrol.

## Ne bulduk?

- Serious için **21 kural**. Productive: 18; hem productive hem en az 4/5 tekrarda yeniden bulunan: 9.
- En sağlam bulgu tek araçlı kaza: lift 1,84 (1.607 satır, 5/5 tekrar); kavşak olmayan yerde 2,10.
- En yüksek lift: **Karanlık, aydınlatma yok + Tek araç** → ciddi kaza oranı %70,5 (genel %15,4), lift 4,56; ama 44 satır ≈ 33 kaza ve 3/5 tekrar.
- Tutarlı risk faktörleri: tek araçlı kaza, karanlık (aydınlatmasız ve lambalı), kavşak olmayan yer, gece 00–06, 18 yaş altı sürücü.
- Görülmemiş kazalarda riski artırmaya devam eden kural oranı %64; medyan lift 1,87 → 1,20. Kazaları bölen satır bazlı fold'lar %78 gösteriyor (sızıntının iyimserliği).
- Çoklu test: hedef rastgele karıştırılınca filtresiz yöntem ortalama 18,5 sahte kural buluyor, bizim ayarımız 0.
- Fatal (127 satır ≈ 66 kaza): tek kural (**Karanlık, lambalar yanıyor + Tek araç**, lift 3,63, 4/5 tekrar). Fold'larda çıkan diğer 10 Fatal kuralından sadece 2 tanesi görülmemiş kazalarda lift > 1 veriyor.
- Karar ağacı karşılaştırması bu sürümde yok: final ağaç eski split'te eğitildi; v2'de yeniden seçilince otomatik yapılacak.

## Dikkat

- Support, Fisher testi ve permütasyon hâlâ satır sayıyor; sıradaki adım kaza düzeyinde sayım.
- v2 holdout'unun 1.964 / 2.463 satırı v1'de development'taydı: v1'de verilen kararlar holdout açılmadan önce v2'de yeniden verilmeli.
- Kurallar birlikte görülmeyi gösterir, nedensellik değil.
