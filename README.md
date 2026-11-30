# Road Accident Severity Analysis – DS 581 Data Mining Projesi

Addis Ababa trafik kazası verisi (12.316 kayıt, 2017–2020) üzerinde **önişleme**, **karar ağaçları**
ve **birliktelik kuralları** uygulayan modüler Python kodu. (Kümeleme kodu repoda duruyor ama final analize dahil değil.)

> **Final sonuçlar için doğrudan [Final sonuçlar](#final-sonuçlar) bölümüne bakın.** Bölüm 6'daki tablo,
> ekip deneylerinden önceki ilk keşif (baseline) çalıştırmasıdır; final model değildir.

Kodun amacı sadece sonuç üretmek değil, **parametreleri değiştirip sonuçları karşılaştırmak ve yorumlamak**.
Bu yüzden tüm ayarlar tek bir dosyada (`config.py`) toplanmıştır ve her deneyin çıktısı ayrı bir klasöre yazılır.

---

## Final sonuçlar

Ekip iş akışı: ortak split → sadece development verisiyle model ve eşik seçimi → holdout'ta **tek** değerlendirme.
Hedef: Slight (0) vs Serious + Fatal (1). Pozitif sınıf oranı %15,4.

| Adım | Kim | Dosyalar |
|---|---|---|
| Ortak split (9.852 development / 2.464 holdout, stratified 10-fold) ve değerlendirme | Ece | `experiments/ece_evaluation.py`, `outputs/ece_shared_split_v1/` |
| EDA (development verisi) | Ece | `experiments/ece_eda.py`, `outputs/ece_threshold_refinement_v1/ece_eda_report.md` |
| Karar ağacı seçimi (28 aday, ROC-AUC, 1-SE kuralı) | Azra | `experiments/azra_final_selection.py`, `experiments/results/azra_tree_selection.md` |
| Sınıf dengesizliği + eşik deneyleri | İrem | `experiments/irem_imbalance_threshold.py`, `experiments/results/irem_imbalance_threshold_v2.md` |
| Eşik ince ayarı (0.400–0.600) | Ece | `experiments/ece_threshold_refinement.py`, `outputs/ece_threshold_refinement_v1/report.md` |
| Birliktelik kuralları (MMS, kaza bazlı cross-fit) | Hüseyin | `experiments/huseyin_association_rules.py`, `experiments/results/huseyin_association_v1.md` |
| Final holdout değerlendirmesi (Ece'nin scriptiyle) | İrem | `outputs/ece_final_holdout_v1/` |

**Final model:** CART (Gini), `ccp_alpha = 0.001`, `class_weight = "balanced"`, 11 yaprak (`experiments/azra_final_candidate.json`).
En yüksek ortalama ROC-AUC 118 yapraklı C4.5 ağacındaydı (0,612); fark anlamlı değil (p = 0,73), bu yüzden 1-SE kuralıyla en basit ağaç seçildi.

**Sınıf dengesizliği (development CV, eşik 0,5):** Ağırlıksız model %84,5 accuracy alıyor ama Serious recall sadece %1,4
(accuracy paradox). Balanced ağırlıkla recall %46,6, ROC-AUC 0,577 → 0,609. Under/oversampling benzer F1 verdi (~0,30);
balanced hiç satır atmadığı ve kopya üretmediği için seçildi.

**Eşik:** 0,5. Pooled F1 0,400–0,600 aralığında 0,286–0,301 arasında kalıyor, bu fark fold'lar arası oynamanın (±0,03) içinde.

**Sonuçlar:**

| | ROC-AUC | Recall (Serious) | Precision (Serious) | F1 (Serious) | Accuracy |
|---|---|---|---|---|---|
| Development 10-fold CV (ortalama ± std) | 0,609 ± 0,031 | 0,466 ± 0,124 | 0,223 ± 0,031 | 0,294 ± 0,028 | 0,657 |
| **Holdout (tek değerlendirme)** | **0,621** | **0,326** (124/380) | **0,279** | **0,301** | **0,766** |
| Holdout, majority baseline | 0,500 | 0,000 | 0,000 | 0,000 | 0,846 |

**En güçlü ağaç kuralı:** Tek araç + 18 yaş altı sürücü → %51,9 Serious + Fatal (n = 77, lift 3,4).
**En güçlü birliktelik kuralı:** Aydınlatmasız karanlık + normal hava → %33,7 Serious + Fatal (95 satır, lift 2,18; 5 cross-fit çalışmasının 5'inde tekrar bulundu).

**Önemli sınırlama:** Satırlar kaza değil. Ardışık ve aynı koşullara sahip satırlar büyük olasılıkla aynı kazaya ait
(development'ta tahminen 9.852 satır ≈ 5.951 kaza). Ortak split satır bazlı olduğu için aynı kazanın satırları hem
development hem holdout'ta olabilir; bu yüzden CV ve holdout skorları biraz iyimser olabilir.

Holdout'u tekrar üretmek için (çıktı klasörü zaten varsa farklı bir `--run-name` verin):

```bash
python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 --split-file outputs/ece_shared_split_v1/splits.csv --candidates experiments/azra_final_candidate.json
```

Not: GitHub ZIP'i CSV'yi farklı satır sonlarıyla (LF) indirebilir; bu durumda split hash kontrolü hata verir. İçerik aynıdır.

---

## İçindekiler
0. [Final sonuçlar](#final-sonuçlar)
1. [Kurulum](#1-kurulum)
2. [Hızlı başlangıç](#2-hızlı-başlangıç)
3. [Klasör yapısı](#3-klasör-yapısı)
4. [Modülerlik ve parametreler (özellik seçimi dahil)](#4-modülerlik-ve-parametreler)
5. [Adım adım: ne yapılıyor, ne üretiliyor, nasıl yorumlanır](#5-adım-adım)
6. [İlk sonuçlar (baseline çalıştırması)](#6-ilk-sonuçlar-baseline)
7. [Yorumlama için önerilen deneyler](#7-yorumlama-için-önerilen-deneyler)
8. [Sınırlamalar ve dürüst notlar](#8-sınırlamalar-ve-dürüst-notlar)
9. [Kaynaklar](#9-kaynaklar)

---

## 1. Kurulum

Python 3.9 veya üstü gerekir. Terminali (veya Anaconda Prompt'u) açıp **`rta_project` klasörüne geçin**;
bu README'deki tüm komutlar bu klasörün içinden çalıştırılır:

```bash
cd yol/rta_project
pip install -r requirements.txt
```

Windows'ta `python` komutu bulunamazsa `py main.py` şeklinde deneyin.

Orijinal dataset `data/RTA Dataset.csv` olarak klasörde hazır
(kaynak: Bedane, 2020, Mendeley Data, doi:10.17632/xytv86278f). Ham dosyaya **hiç dokunulmaz**;
tüm temizlik kod içinde yapılır.

## 2. Hızlı başlangıç

```bash
python main.py                                   # tüm adımlar (~1.5 dakika)
python main.py --steps classify                  # SADECE karar ağaçları (~10 sn)
python main.py --steps cluster                   # SADECE kümeleme (~45 sn)
python main.py --steps rules                     # SADECE birliktelik kuralları (~5 sn)
python main.py --steps classify --run-name deneme1
python main.py --compare                         # hiçbir şey çalıştırmadan tüm deneyleri karşılaştır
```

Adımlar: `eda`, `preprocess`, `classify`, `cluster`, `rules`.

**Üç yöntem birbirinden bağımsız çalışır.** Her adım ham veriyi okuyup önişlemeyi hafızada
yeniden yapar (1–2 saniye), bu yüzden birini çalıştırmak için diğerlerini çalıştırmanız gerekmez.
Tek bağlantı şudur: `rules` adımındaki *küme bazlı kurallar* için K-modes kümeleri gerekir.
`rules`'u tek başına çalıştırırsanız aynı `RUN_NAME`'deki önceki `cluster` sonucunu kullanır;
o yoksa ya da farklı önişleme ayarlarıyla üretildiyse küme bazlı kısım atlanır, gerisi normal çalışır.

### Sonuçları görüntüleme

Her çalıştırmanın sonunda iki HTML sayfası otomatik oluşur. **Çift tıklayıp tarayıcıda açın:**

| Dosya | Ne gösterir |
|---|---|
| `outputs/<RUN_NAME>/report.html` | O deneyin **tüm sonuçları tek sayfada**: her adımın ayarları (açılır kutuda), ana tablolar, grafikler ve kurallar |
| `outputs/runs_comparison.html` | **Tüm deneyler yan yana**: her satır bir deney + model, sütunlarda ayarlar ve skorlar (CSV versiyonları da var) |

Her adım klasöründe ayrıca `step_config.json` bulunur: o adım **hangi ayarlarla ve ne zaman**
çalıştıysa tam kaydı. Adımları farklı zamanlarda ayrı ayrı çalıştırsanız bile her sonucun
ayarı kendi klasöründe kalır. Aynı `RUN_NAME` içinde adımlar farklı önişleme ayarlarıyla
çalıştırıldıysa `report.html` sarı bir uyarı gösterir.

Jupyter veya Python içinden, `config.py`'yi değiştirmeden parametre denemek için:

```python
from main import run

run(steps=["classify"], run_name="no_imbalance",
    overrides={"CLASSIFICATION": {"imbalance_method": "none"}})
```

## 3. Klasör yapısı

```
rta_project/
├── config.py               <- TÜM PARAMETRELER BURADA ([PARAM] ve [YORUM] etiketleri)
├── main.py                 <- Adımları sırayla çalıştırır
├── requirements.txt
├── data/
│   └── RTA Dataset.csv     <- Orijinal (ham) veri
├── src/
│   ├── data_loader.py      <- Ham veriyi okur
│   ├── eda.py              <- Tanımlayıcı istatistikler (sınıf dağılımı, eksikler, Cramér's V)
│   ├── preprocessing.py    <- Önişleme adımları
│   ├── trees.py            <- Karar ağacı modelleri (CART, C4.5 tarzı, baseline)
│   ├── classification.py   <- CV, metrikler, eşik analizi, overfitting, kurallar
│   ├── clustering.py       <- K-modes + hiyerarşik kümeleme, silhouette, profiller
│   ├── association.py      <- Apriori, multiple minimum support, Fisher testi
│   ├── reporting.py        <- report.html, step_config.json, runs_comparison.html
│   └── utils.py            <- Ortak yardımcılar (grafik stili, Cramér's V, BH düzeltmesi)
└── outputs/
    ├── runs_comparison.html  <- TÜM deneylerin karşılaştırması (+ 3 CSV)
    └── <RUN_NAME>/
        ├── report.html       <- BU deneyin tüm sonuçları tek sayfada
        ├── 01_eda/              (her adım klasöründe: step_config.json + tablolar + figures/)
        ├── 02_preprocessing/
        ├── 03_classification/
        ├── 04_clustering/
        └── 05_association/
```

Her modül bağımsızdır: `config.py`'yi doğrudan okumaz, ayarları `main.py`'den parametre olarak alır.
Yani bir modülü değiştirmek diğerlerini bozmaz.

## 4. Modülerlik ve parametreler

### 4.1 Kod nasıl modüler?

Kod üç katmandan oluşur:

```
config.py  ──>  main.py  ──>  src/<modül>.py
(ne yapılsın)   (sırayla çağırır)  (nasıl yapılsın)
```

- **`config.py`:** Bütün kararlar burada. Hangi özellikler, hangi modeller, hangi eşikler...
  Kod dosyalarına dokunmadan her şeyi buradan değiştirirsiniz.
- **`main.py`:** Ayarları okur ve her adıma sadece kendi ayar bölümünü verir. `overrides=` ile ayarlar
  dosyayı değiştirmeden de ezilebilir.
- **`src/` modülleri:** Her yöntem ayrı bir dosyada. Modüller `config.py`'yi doğrudan okumaz, ayarları
  parametre olarak alır. Böylece bir modülü değiştirmek diğerlerini etkilemez, ve her modül
  Jupyter'de tek başına da çağrılabilir.

### 4.2 Özellik (feature) seçimi – 4 seviye

| Seviye | Parametre | Ne yapar | İsimler |
|---|---|---|---|
| 1. Veri | `PREPROCESSING["include_columns"]` | Sadece bu ham sütunlarla başla (`None` = hepsi) | Ham isimler (`Time`) |
| 1. Veri | `PREPROCESSING["drop_columns"]` | Bu sütunları her durumda çıkar | Ham isimler |
| 1. Veri | `PREPROCESSING["category_mapping"]` | Kategorileri elle birleştir (örn. 3 karanlık türü → "Darkness") | Ham isimler |
| 2. Yöntem | `CLASSIFICATION["features"]` | Tüm ağaçların kullanacağı özellikler | İşlenmiş isimler (`Time_period`) |
| 2. Yöntem | `CLUSTERING["features"]` | Kümelemenin kullanacağı özellikler | İşlenmiş isimler |
| 2. Yöntem | `ASSOCIATION["features"]` | Kuralların sol tarafında (X) kullanılabilecek özellikler | İşlenmiş isimler |
| 3. Model | `models["<ad>"]["features"]` | Tek bir ağaç modeline özel özellik seti | İşlenmiş isimler |

Her `features` ayarı aynı formattadır: `{"include": None veya [liste], "exclude": [liste]}`.
`config.py`'deki **`FEATURE_GROUPS`** sözlüğü hazır gruplar içerir (`time`, `driver`, `vehicle`, `road`,
`environment`, `accident`, `outcome_like`). Bunları birleştirerek kullanabilirsiniz:

```python
# config.py içinde, örnek: sürücü bilgisi olmadan yol + çevre + zaman ile kümeleme
CLUSTERING = {
    "features": {"include": FEATURE_GROUPS["road"] + FEATURE_GROUPS["environment"] + FEATURE_GROUPS["time"]},
    ...
}

# Aynı algoritmayı farklı özellik gruplarıyla karşılaştırmak:
"models": {
    "C45_all":         {"algorithm": "c45", "max_depth": 5},
    "C45_driver_only": {"algorithm": "c45", "max_depth": 5, "features": {"include": FEATURE_GROUPS["driver"]}},
    "C45_road_env":    {"algorithm": "c45", "max_depth": 5,
                        "features": {"include": FEATURE_GROUPS["road"] + FEATURE_GROUPS["environment"]}},
}
```

Yanlış yazılmış ya da önişlemede çıkarılmış bir özellik adı verirseniz kod durur ve
**kullanılabilir özelliklerin listesini** yazdırır. Her modelin kullandığı özellikler
`03_classification/features_used_per_model.csv` dosyasına kaydedilir.

### 4.3 Yöntem parametreleri

`config.py` içinde **`[PARAM]`** etiketli satırlar değiştirilebilir parametrelerdir. **`[YORUM]`** etiketli
satırlar, o parametreyi değiştirince sonuçlarda neye bakmanız gerektiğini anlatır.

| Bölüm | Parametre | Ne işe yarar |
|---|---|---|
| Hedef | `TARGET_MODE` | `"binary"` (Serious vs Slight) veya `"multiclass"` (Fatal / Serious / Slight) |
| Önişleme | `hidden_missing_tokens`, `treat_other_as_missing` | Hangi değerler "eksik" sayılsın |
| Önişleme | `missing_drop_threshold`, `missing_strategy`, `missing_strategy_per_column` | Eksik veri politikası |
| Önişleme | `time_bins`, `numeric_bins` | Ayrıklaştırma aralıkları |
| Önişleme | `rare_category_min_count` | Nadir kategorileri "Rare" altında birleştirme eşiği |
| Önişleme | `drop_casualty_columns`, `drop_outcome_like_columns` | Kazazede / sonuç bilgisi kullanılsın mı |
| Ağaç | `models` | Model ekle/çıkar; `criterion`, `max_depth`, `min_samples_leaf`, `min_samples_split`, `ccp_alpha`, `min_gain_ratio` |
| Ağaç | `imbalance_method`, `class_weight`, `sampling_ratio` | Dengesizlik yöntemi; `class_weight` elle de verilebilir (`{"Serious": 3, "Slight": 1}`) |
| Ağaç | `decision_threshold`, `threshold_grid` | Karar eşiği ve eşik analizi |
| Ağaç | `param_sweep` | Herhangi bir parametreyi (max_depth, min_samples_leaf, ccp_alpha...) tarayıp overfitting grafiği çizer |
| Ağaç | `cv_folds` | Cross-validation fold sayısı |
| Kümeleme | `k_range`, `k_final`, `min_cluster_share` | Küme sayısı seçimi |
| Kümeleme | `kmodes` | `init` (Huang / Cao), `n_init` |
| Kümeleme | `hierarchical.variants`, `sample_size` | Benzerlik (Jaccard / SMC / Euclidean) ve linkage (average / complete / single / ward) |
| Kurallar | `targets`, `max_antecedent_len` | Hangi hedef için, en fazla kaç koşullu kural |
| Kurallar | `use_multiple_min_support`, `min_support`, `mis_beta`, `mis_floor`, `mis_overrides` | Support eşikleri |
| Kurallar | `min_confidence`, `min_lift`, `min_antecedent_count`, `min_improvement` | Kural filtreleri |
| Kurallar | `alpha`, `only_significant` | İstatistiksel anlamlılık filtresi |
| Kurallar | `per_cluster` | Küme bazlı kurallar |

### 4.4 Önerilen çalışma şekli

1. `RUN_NAME`'i değiştirin (örn. `"depth_4"`).
2. Bir parametreyi değiştirin (örn. `max_depth: 4`).
3. `python main.py --steps classify` çalıştırın.
4. `outputs/runs_comparison.html`'i açın: `baseline` ve `depth_4` satırları yan yana görünür.

---

## 5. Adım adım

### 5.1 EDA – `01_eda/`  (`src/eda.py`)
**Ham veri** üzerinde çalışır; raporun "Dataset" bölümünün tabloları buradan gelir.

| Dosya | İçerik |
|---|---|
| `class_distribution.csv/png` | Hafif %84,6, Ağır %14,2, Ölümlü %1,3 (dengesizlik oranı 66:1) |
| `missing_values_raw.csv` | Her sütunda NaN + gizli eksik ("Unknown", "na") oranı |
| `feature_association_cramers_v.csv/png` | Her özelliğin şiddetle ilişkisi (Cramér's V + chi-square p) |
| `numeric_summary.csv`, `numeric_by_class.csv` | İki sayısal değişkenin ortalama ± std'si |
| `severity_by_time_period.csv` | Gün dilimine göre şiddet oranları |

**Yorum ipucu:** En güçlü ilişki bile Cramér's V = 0,12. Tek bir değişken şiddeti açıklamıyor,
bu yüzden **değişken kombinasyonlarına** (ağaç dalları, Apriori kuralları) bakıyoruz.

### 5.2 Önişleme – `02_preprocessing/`  (`src/preprocessing.py`)
Sırayla uygulanan adımlar (hepsi `config.PREPROCESSING` ile kontrol edilir):

1. **Yazım hataları:** Baş/son boşluklar (`" Church areas"`), veri girişindeki bul-değiştir hatası
   (`"statioNot a Pedestrianry"` → `"stationary"`), `"NormalNormal"` vb.
   Ardından, ayarlandıysa, `include_columns` (sadece seçilen sütunlar) ve `category_mapping`
   (elle kategori birleştirme) uygulanır. Varsayılan ayarlarda ikisi de kapalı.
2. **Hedef:** Binary modda Fatal + Serious → **Serious** (%15,4). Ham 3 sınıf `severity_original` sütununda saklanır.
3. **Saat → gün dilimi** (ayrıklaştırma): 1.074 farklı saat değeri → 4 dilim.
4. **Sayısal sütunlar → aralıklar:** `Number_of_vehicles_involved` ve `Number_of_casualties` → `1, 2, 3, 4+`.
5. **Gizli eksikler → NaN:** 23.529 hücre.
6. **Sütun çıkarma:** 6 kazazede (casualty) sütunu. Bunlar kazanın değil, tek bir kazazedenin bilgisi
   ve %36'sı "na".
7. **Eksik oranı yüksek sütunlar:** `Service_year_of_vehicle` (%55) çıkarılır.
8. **Kalan eksikler:** Varsayılan olarak "Missing" adlı ayrı bir kategori olur.
   Polis kaydında bir bilginin boş bırakılması da bilgi taşıyabilir.
9. **Nadir kategoriler:** 20'den az görülenler "Rare" altında birleştirilir.

Sonuç: **12.316 satır, 24 kategorik özellik**. `processed_data.csv` dosyası temizlenmiş veridir;
`preprocessing_steps.csv` her adımdan sonraki satır ve sütun sayısını gösterir (raporda tablo olarak kullanılabilir).

**Yorum ipucu:** `missing_strategy: "drop_rows"` ile çalıştırırsanız veri 12.316 satırdan **1.820 satıra**
düşer. Bu, "neden satır silmedik?" sorusunun en net cevabıdır.

### 5.3 Sınıflandırma – `03_classification/`  (`src/classification.py`, `src/trees.py`)

**Modeller** (`config.CLASSIFICATION["models"]`):
- `CART_gini`, `CART_entropy`: scikit-learn CART. Kategoriler one-hot kodlanır, her düğüm **ikiye** bölünür.
- `C45_gain_ratio`: Bu proje için yazılmış C4.5 tarzı ağaç (`src/trees.py` → `C45Model`).
  **Gain Ratio** kullanır ve kategorik değişkende **çok yollu** bölme yapar (her kategori ayrı dal).
  C4.5'teki gibi önce ortalamanın üstünde Information Gain'e sahip değişkenler seçilir,
  aralarından en yüksek Gain Ratio kazanır.
- `Baseline_majority`: Herkese "Slight" diyen referans model. Diğer modeller bunu geçmeli.

**Değerlendirme akışı:**
1. Stratified 10-fold CV (her fold'da Serious oranı %15,4 kalır).
2. Dengesizlik yöntemi **sadece eğitim fold'larına** uygulanır. Test fold'una dokunulmaz, yani veri sızıntısı (leakage) olmaz.
3. Metrikler fold bazında hesaplanır ve **ortalama ± std** olarak raporlanır.

| Dosya | İçerik ve yorum |
|---|---|
| `cv_summary_readable.csv` | Ana sonuç tablosu: macro F1, recall/precision (Serious), ROC-AUC, PR-AUC, accuracy |
| `cv_per_fold_metrics.csv` | Her fold'un skorları (std'nin kaynağı) |
| `model_comparison_paired_ttest.csv` | En iyi model diğerlerinden **istatistiksel olarak** anlamlı şekilde iyi mi? (eşleştirilmiş t-testi) |
| `threshold_analysis.csv`, `figures/threshold_tradeoff.png` | Eşik düşünce recall artar, precision düşer |
| `param_sweep_max_depth.csv`, `figures/param_sweep_max_depth.png` | **Overfitting analizi:** eğitim skoru artarken CV skoru düşüyor (`param_sweep` ile başka parametreler de taranabilir) |
| `features_used_per_model.csv` | Her modelin kullandığı özellikler |
| `figures/roc_pr_curves.png` | ROC ve Precision-Recall eğrileri |
| `rules/top_rules_<model>.txt` | En riskli yapraklar, okunabilir "IF ... THEN" kuralları |
| `feature_importance/`, `figures/feature_importance_*.png` | Değişken önemleri |
| `figures/tree_CART_*.png` | Ağacın ilk 3 seviyesi |
| `reports/` | Her modelin classification report'u ve confusion matrix'i |

**Ağaç görselini okurken:** CART one-hot kodlama kullandığı için `Light_conditions=Daylight <= 0.5`
düğümünde **True** dalı "Daylight DEĞİL", **False** dalı "Daylight" demektir. `value` değerleri
`class_weight="balanced"` nedeniyle **ağırlıklı** oranlardır. Gerçek oranlar `rules/` klasöründeki
dosyalardadır; o dosyalardaki oranlar her zaman orijinal veri üzerinden hesaplanır.

**Not:** ROC grafiğindeki AUC, tüm out-of-fold tahminler birleştirilerek hesaplanır.
`cv_summary`'deki AUC ise fold'ların ortalamasıdır. İkisi arasında küçük farklar olması normaldir.

### 5.4 Kümeleme – `04_clustering/`  (`src/clustering.py`)

> **Not:** Kümeleme final analize dahil edilmedi; kod ve `outputs/baseline/04_clustering/` sadece kayıt için duruyor.
Kümeleme **etiketsiz** yapılır; şiddet sadece sonradan, kümeleri yorumlamak için kullanılır.

- **K-modes** (tüm veri): Merkez = her değişkenin en sık değeri, mesafe = farklı değişken sayısı.
- **Hiyerarşik** (3.000 satırlık örneklem, O(n²) bellek nedeniyle). `variants` listesindeki her kombinasyon ayrı çalışır:
  - Jaccard + average: ortak 0'ları saymaz.
  - SMC + average: ortak 0'ları da sayar.
  - Euclidean + Ward: one-hot veride Öklid mesafesinin karesi = 2 × (farklı değişken sayısı).
- **k seçimi:** En yüksek silhouette. Ancak en küçük kümesi verinin %5'inden küçük olan k değerleri
  elenir (`min_cluster_share`).

| Dosya | İçerik |
|---|---|
| `silhouette_by_k.csv`, `figures/silhouette_by_k.png` | Her yöntem ve k için silhouette ve küme boyutları |
| `figures/kmodes_elbow.png` | K-modes maliyet eğrisi (elbow) |
| `cluster_profiles_*.csv`, `clustering_summary.txt` | Her kümenin boyutu, Serious oranı, lift'i ve ayırt edici özellikleri |
| `cluster_validity.csv` | Küme × şiddet chi-square testi, Cramér's V, purity/entropy, iki yöntemin uyumu (ARI) |
| `figures/dendrogram_*.png` | Dendrogramlar |
| `cluster_labels_kmodes.csv` | Her satırın K-modes kümesi (birliktelik adımı kullanır) |

**Yorum ipucu:** `figures/silhouette_by_k.png`'de içi boş işaretler dejenere çözümleri gösterir.
Average linkage "1 dev küme + birkaç tekil nokta" üretir; silhouette'i yüksek görünse de bu anlamsızdır.
Bu, derste gördüğünüz outlier hassasiyetinin güzel bir örneği.

### 5.5 Birliktelik kuralları – `05_association/`  (`src/association.py`)
Her kaza bir "sepet", her `Özellik=Değer` bir "item". Aranan kurallar **X → Serious** ve **X → Fatal**.

- **Apriori kendimiz yazdık** (`_apriori_with_target` fonksiyonu). Seviye seviye ilerler;
  JOIN ve PRUNE adımları kodda yorum satırlarıyla işaretli. Prune adımı
  "nadir bir itemset'in üst kümesi de nadirdir" prensibini uygular.
- **Multiple minimum support:** `MIS(item) = max(beta × support(item), mis_floor)`.
  Bir kuralın eşiği, içindeki item'ların MIS değerlerinin en küçüğüdür. Fatal için elle 0,002 verildi.
- **Filtreler:** lift ≥ 1,2; koşul en az 30 kazada görülmeli; uzun kural, alt kurallarından en az
  2 puan daha yüksek confidence'a sahip olmalı (gereksiz koşulları eler).
- **İstatistiksel test:** Her kural için tek yönlü Fisher exact testi ve Benjamini-Hochberg düzeltmesi.
  Binlerce kural test edildiğinde bir kısmı tesadüfen iyi görünür.
- **Küme bazlı kurallar** (Kumar & Toshniwal, 2015): Her K-modes kümesinde ayrı kural çıkarılır.
  Tüm veride görünmeyen kurallar `[NEW]` olarak işaretlenir.

| Dosya | İçerik |
|---|---|
| `association_summary.txt` | Okunabilir özet: en iyi kurallar, tek eşik ile MMS karşılaştırması |
| `rules_target_Serious.csv`, `rules_severity_original_Fatal_injury.csv` | Filtrelenmiş kurallar ve tüm ölçüler |
| `all_candidate_rules_*.csv` | Filtre öncesi tüm adaylar (kendi filtrelerinizi Excel'de deneyebilirsiniz) |
| `rules_per_cluster.csv` | Küme bazlı kurallar |
| `figures/top_rules_*.png` | En yüksek lift'li kurallar |

---

## 6. İlk sonuçlar (baseline)

> **Not:** Bu bölüm ekip deneylerinden önceki ilk keşif çalıştırmasıdır (tüm veri, satır bazlı CV, eski ayarlar).
> Final model ve sonuçlar için en üstteki [Final sonuçlar](#final-sonuçlar) bölümüne bakın.

Varsayılan `config.py` ile `python main.py` çalıştırıldığında elde edilen sonuçlar:

**Sınıflandırma** (10-fold CV, ortalama ± std, binary hedef, class_weight):

| Model | Macro F1 | Recall (Serious) | Precision (Serious) | ROC-AUC | Accuracy |
|---|---|---|---|---|---|
| Baseline (herkese "Slight") | 0,458 | 0,000 | 0,000 | 0,500 | **0,846** |
| CART (Gini) | 0,577 ± 0,020 | 0,360 | 0,270 | 0,622 | 0,748 |
| CART (Entropy) | 0,570 ± 0,023 | 0,364 | 0,261 | 0,620 | 0,738 |
| C4.5 (Gain Ratio) | **0,586 ± 0,017** | 0,386 | 0,281 | **0,630** | 0,752 |

- Accuracy'de en yüksek skoru "hiçbir şey öğrenmeyen" baseline alıyor (**accuracy paradox**).
- Ağaçlar baseline'ı istatistiksel olarak anlamlı şekilde geçiyor, ancak AUC ~0,62–0,63 ile
  tahmin gücü sınırlı. EDA'daki zayıf Cramér's V değerleriyle tutarlı bir sonuç.
- Derinlik taraması: CV macro F1 derinlik 1–6 arasında ~0,577'de sabit; derinlik 8'de 0,544'e,
  sınırsız derinlikte 0,514'e düşüyor. Aynı sürede eğitim ROC-AUC'si 0,82'ye çıkıyor.
  Bu, klasik bir overfitting örneği.
- En güçlü kural (C4.5): **Tek araç + aydınlatmasız karanlık yol → %70 ciddi** (n = 47, lift 4,5).

**Kümeleme:** K-modes k = 3 seçti. Kümeler zaman ve ışığa göre ayrışıyor (öğleden sonra/gündüz,
akşam/karanlık, sabah/kavşaksız). Ancak silhouette ~0,03, yani güçlü bir küme yapısı yok.
Kümeler şiddetle anlamlı şekilde ilişkili değil (chi-square p = 0,15). Bu da kendi başına bir bulgu:
kazalar doğal gruplara ayrılmıyor ve şiddet, genel kaza profilinden çok belirli koşul kombinasyonlarına bağlı.

**Birliktelik kuralları:**
- Serious için 19 anlamlı kural bulundu. En güçlüleri karanlık yol ve tek araç içeren kurallar (lift 2,1–2,4).
- Fatal için MMS ile 8 kural bulundu; tek eşik (min_support = 0,01) ile **0** kural çıkıyor.
  Bu, multiple minimum support'un neden gerekli olduğunu doğrudan gösteriyor.
- Fatal kurallarında `Number_of_casualties=4+` baskın. Bu değişken bir "sonuç" bilgisi olduğu için
  `drop_outcome_like_columns: True` ile tekrar çalıştırıp karşılaştırmak iyi bir tartışma konusu olur.

> Bu rakamlar `RANDOM_STATE = 42` ile elde edildi. Parametreleri değiştirdiğinizde
> güncel değerler `outputs/<RUN_NAME>/` altındaki dosyalardadır.

**Klasörde hazır iki örnek deney** (sadece `classify` adımı; `outputs/runs_comparison.html`'de baseline ile yan yana):
- `no_imbalance`: Dengesizlik yöntemi kapalı (`imbalance_method: "none"`). Serious recall 0,36'dan
  ~0,06'ya düşüyor, accuracy ise 0,85'e çıkıyor. Accuracy paradox'unun doğrudan kanıtı.
- `cost_3to1`: Elle sınıf ağırlığı (`class_weight: {"Serious": 3, "Slight": 1}`). Recall, "balanced"
  ayara göre daha düşük ama precision daha yüksek; C4.5'in macro F1'i 0,591 ile en yüksek değerde.

---

## 7. Yorumlama için önerilen deneyler

Her satır: `RUN_NAME`'i değiştir → parametreyi değiştir → ilgili adımı çalıştır → `outputs/runs_comparison.html`'de baseline ile karşılaştır.

| # | Deney | Değişiklik | Neye bakmalı |
|---|---|---|---|
| 1 | Dengesizlik etkisi | `imbalance_method: "none"` | Serious recall ~0,06'ya düşer, accuracy 0,85'e çıkar (baseline ile aynı) |
| 2 | Under vs oversampling | `"undersample"` / `"oversample"` | Recall–precision dengesi nasıl değişiyor? |
| 3 | Karar eşiği | `threshold_analysis.csv` | Hangi eşikte recall ≥ 0,5 olur, precision ne kadar düşer? |
| 4 | Pruning | `param_sweep` ile `max_depth`, `min_samples_leaf` veya `ccp_alpha` | Overfitting grafiği, yaprak sayısı, kural okunabilirliği |
| 5 | Gini vs Entropy vs Gain Ratio | `models` | Paired t-test: fark anlamlı mı? |
| 6 | Sonuç bilgisi sızıntısı | `drop_outcome_like_columns: True` | Ağaç skorları ve Fatal kuralları ne kadar değişiyor? |
| 7 | 3 sınıf | `TARGET_MODE: "multiclass"` | Fatal recall: 158 kayıtla öğrenmek ne kadar zor? |
| 8 | Eksik veri stratejisi | `missing_strategy: "mode"` / `"drop_rows"` | Satır kaybı ve skor değişimi |
| 9 | Jaccard vs SMC | `hierarchical.variants` | Küme boyutları ve silhouette |
| 10 | Tek eşik vs MMS | `use_multiple_min_support: False` | Fatal kurallarının kaybolması |
| 11 | Çoklu test | `only_significant: False` | Kaç kural tesadüfen "iyi" görünüyor? |
| 12 | Hangi faktör grubu daha önemli? | Modellere farklı `FEATURE_GROUPS` ile `features` verin | Sürücü mü, yol mu, çevre mi? ROC-AUC karşılaştırması |
| 13 | Kategori birleştirme | `category_mapping` (örn. tüm karanlık türleri → "Darkness") | Kurallar daha genel ama daha az detaylı mı oluyor? |
| 14 | Maliyet duyarlı öğrenme | `class_weight: {"Serious": 3, "Slight": 1}` ve 1:10 | Recall / precision dengesi nasıl kayıyor? |
| 15 | Kümelemede özellik seçimi | `CLUSTERING["features"]` ile az sayıda özellik | Silhouette artıyor mu, kümeler daha net mi? |

Birden fazla deneyi tek seferde çalıştırmak için:

```python
from main import run

for depth in [3, 5, 8, None]:
    run(steps=["classify"], run_name=f"depth_{depth}",
        overrides={"CLASSIFICATION": {"models": {"CART_gini": {"max_depth": depth}},
                                      "param_sweep": {"enabled": False}}})
```

---

## 8. Sınırlamalar ve dürüst notlar

- **C5.0:** `C45Model` C5.0'ın temel fikrini (gain ratio, çok yollu bölme) uygular. Gerçek C5.0'daki
  boosting, winnowing ve pessimistic post-pruning yoktur; bunlar R'daki `C50` paketindedir.
  Raporda "C4.5-style tree" demek en doğrusu olur.
- **Paired t-test:** CV fold'ları eğitim verisini paylaştığı için bağımsız değildir ve p-değerleri
  biraz iyimserdir. Kod çıktısında da bu not yer alıyor.
- **Hiyerarşik kümeleme** örneklem üzerinde yapılır; farklı `RANDOM_STATE` ile sonuçlar biraz değişebilir.
- **Kazazede sütunları** varsayılan olarak çıkarıldı. Bir satırın tam olarak neyi (kaza mı, sürücü mü)
  temsil ettiği veri setinde net belgelenmemiş; bu raporda bir kısıt olarak belirtilmeli.
- **Satır ≠ kaza:** Ortak split satır bazlıdır; aynı kazaya ait satırlar development ve holdout arasında bölünebilir.
  Final skorlar bu yüzden biraz iyimser olabilir (ayrıntı: `experiments/results/huseyin_association_v1.md`).
- **Eski deneme klasörleri:** `outputs/pre_casualties_included/`, `outputs/pre_missing_mode/`, `outputs/no_imbalance/`,
  `outputs/cost_3to1/` ve `outputs/azra_draft_tuning/` keşif amaçlı ilk denemelerdir; final sonuçlar değildir.
- **Ölümlü sınıf** sadece 158 kayıt içeriyor. Bu sınıfla ilgili kurallar küçük sayılara dayanıyor,
  temkinli yorumlanmalı.

## 9. Kaynaklar

- Bedane, T. T. (2020). *Road Traffic Accident Dataset of Addis Ababa City*. Mendeley Data. doi:10.17632/xytv86278f
- Kumar, S., & Toshniwal, D. (2015). A data mining framework to analyze road accident data. *Journal of Big Data*, 2(26).
- Liu, B., Hsu, W., & Ma, Y. (1999). Mining association rules with multiple minimum supports. *Proc. ACM SIGKDD*.
- Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan Kaufmann.
- Huang, Z. (1998). Extensions to the k-means algorithm for clustering large data sets with categorical values. *Data Mining and Knowledge Discovery*, 2(3).
- Tan, P.-N., Steinbach, M., Karpatne, A., & Kumar, V. (2019). *Introduction to Data Mining* (2nd ed.). Pearson.
