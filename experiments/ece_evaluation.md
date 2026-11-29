# Ece — Holdout, CV ve ROC değerlendirmesi

Bu ek, mevcut `src/trees.py` modellerini ve `src/classification.py` metriklerini kullanır.
`config.py`, `requirements.txt`, ham veri, baseline ve başka kişilerin çıktıları değişmez.
Kod `experiments/` altında, sonuçlar yalnızca yeni `outputs/ece_.../` klasörlerindedir.
Kümeleme veya association çalıştırılmaz. İrem'in imbalance/threshold deneyleri bu ortak ayrımı kullanabilir.

## İlk yapılacak: ortak veri ayrımını paylaşmak

```bash
python experiments/ece_evaluation.py --mode prepare --run-name ece_shared_split_v1
```

Bu komut model eğitmez. Rastgelelik tohumu `config.RANDOM_STATE` (42).
Sınıf oranını koruyan %80 geliştirme / %20 final holdout ayrımı oluşturur.
Geliştirme kümesinde `config.CLASSIFICATION["cv_folds"]` kadar iç fold (şu an 10)
ve isteğe bağlı nested CV için 5 dış fold hazırlar.

Azra ve İrem'e şu iki dosyayı birlikte verin:

- `outputs/ece_shared_split_v1/splits.csv`
- `outputs/ece_shared_split_v1/splits.json`

`row_id`, değişmemiş ham CSV'deki **sıfırdan başlayan satır pozisyonudur** (Excel satır numarası değil).
`partition=holdout` olan satırlar final testtir; geliştirme ve ayar seçimine girmez.
`partition=development` olan satırların `inner_fold` değeri 0–9'dur.
İç fold `f` için doğrulama = `inner_fold == f`, eğitim = diğer geliştirme satırları.
Holdout satırlarının iki fold alanı da -1'dir.

```python
from pathlib import Path
from experiments.ece_evaluation import load_settings, load_plan
from src.data_loader import load_raw

settings = load_settings()
raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"]).reset_index(drop=True)
plan = load_plan(Path("outputs/ece_shared_split_v1/splits.csv"), raw, settings)
development = raw.iloc[plan.loc[plan.partition == "development", "row_id"]]
holdout = raw.iloc[plan.loc[plan.partition == "holdout", "row_id"]]
```

Doğrulama ham dosyanın SHA-256 özetini, satır sırasını, hedef eşlemesini ve ön işleme ayarını kontrol eder.
Bu nedenle farklı ham veri sürümleri veya değiştirilmiş ayrımlar sessizce kullanılamaz.
Yeni veri sürümü varsa ekipçe yeni split kararı alınmalıdır; mevcut split'in hash'i elle değiştirilmemelidir.

## Model bitmeden yapılabilen: geliştirme CV

```bash
python experiments/ece_evaluation.py --mode cv --run-name ece_development_cv_v1 --split-file outputs/ece_shared_split_v1/splits.csv
```

Bu mod yalnızca geliştirme kümesinde çalışır; final holdout'ta tahmin/ölçüm yapmaz.
Varsayılan adaylar güncel config'teki CART Gini, CART Entropy ve C4.5-style ağaçtır.
Kod sonradan Azra'nın güncel `src/trees.py` sürümünü kullanmaya devam eder.
Her adayın her fold'daki precision, recall, F1, macro F1, ROC-AUC, average precision
(mevcut metrik adı `pr_auc`), accuracy ve balanced accuracy değerlerini kaydeder.

Seçim ölçütü **ortalama macro F1**'dır. Tam eşitlikte aday adına göre alfabetik sıralama kullanılır.
Seçim ölçütü holdout görülmeden sabitlenir; test skoruna göre aday/eşik seçilmez.
Bu kod threshold araması yapmaz; config'teki karar eşiğini kullanır (şu an 0.5).
Binary etikette `Serious`, **Serious Injury + Fatal injury** anlamına gelir;
`Slight` negatif sınıftır. Olasılık sütunu ada göre hizalanır, alfabetik sıraya güvenilmez.

Başlıca çıktılar:

| Dosya | İçerik |
|---|---|
| `development_cv_scores.csv` | Her model/fold için metrikler |
| `development_cv_summary.csv` | Fold ortalaması ve örnek standart sapması |
| `development_oof_predictions.csv` | Aday, satır kimliği, gerçek sınıf ve ciddi kaza olasılığı |
| `selected_candidate.json` | Yalnızca geliştirme CV ile seçilen aday ve ayarları |
| `development_oof/` | Seçilen adayın geliştirme OOF confusion matrix, ROC/PR grafikleri ve noktaları |
| `evaluation_config.json` | Ayarlar, adaylar, sürümler ve kaynak dosya hash'leri |

Birleştirilmiş OOF AUC ile fold AUC ortalaması farklı hesaplamalardır, tam aynı olmak zorunda değildir.
Aynı CV ile model seçildiğinde seçilen modelin geliştirme OOF sonucu iyimser olabilir;
bu tablo final performans iddiası değildir. Nested CV ve ayrılmış final holdout bunun için vardır.

## Nested CV (isteğe bağlı, daha uzun sürer)

```bash
python experiments/ece_evaluation.py --mode nested --run-name ece_nested_cv_v1 --split-file outputs/ece_shared_split_v1/splits.csv
```

**Yalnızca geliştirme verisi** kullanılır. Her dış fold'un eğitim kısmında iç CV ile aday seçilir;
seçilen aday dış doğrulama kısmında ölçülür. Final holdout burada da kullanılmaz.
İç fold üyelikleri, aday skorları, seçilen adaylar ve dış fold skorları kaydedilir.
Pooled dış tahminlerin grafikleri `pooled/` altındadır. Fold std bir güven aralığı değildir.

Azra derinlik / `ccp_alpha` seçeneklerini dışarıda tüm veride seçmemeli: seçenekleri tam model
spec'leri olarak bir JSON'a yazıp `--candidates experiments/azra_candidates.json` ile bu akışa verebilir.
JSON biçimi: `{ "aday_adi": { "algorithm": "cart", "criterion": "gini", "max_depth": 6, "ccp_alpha": 0.001, "min_samples_leaf": 20 } }`.
Yeni isimler kullanılabilir; `algorithm` cart veya c45 olmalıdır. Her adayın tam spec'ini yazın.
Sabit adaylarla nested CV, yalnızca bu adaylar arasındaki seçim prosedürünü değerlendirir;
ayrı yapılan veya önceden tüm veriden öğrenilen bir tuning kararını geriye dönük olarak temizlemez.

## Ön işleme neden fold içinde?

Mevcut `main.run()` bütün veriyi CV'den önce ön işler. Nadir kategori üyeliği ve eksik oranına
göre sütun seçimi de veriden öğrenildiği için bu deney bunları her eğitim fold'unda öğrenir.
`FoldPreprocessor`, mevcut `preprocess()` fonksiyonunu eğitim kısmında çalıştırır;
aynı deterministik dönüşümleri ve eğitimde öğrenilen sütun/rare/imputation durumunu doğrulamaya uygular.
Eğitim dönüşümünün mevcut `preprocess()` sonucu ile birebir aynı olduğu kodda doğrulanır.

**Ön işleme politikası değişmez:** eksikler Missing, Number_of_casualties ve casualty sütunları hariç,
aynı zaman ve sayısal aralıkları, aynı eksik oranı ve nadir kategori eşikleri.
Sadece bu kararların öğrenildiği kayıtlar eğitimle sınırlıdır. Bu nedenle eski baseline skorları
ile yeni deneyin sayıları birebir aynı olmak zorunda değildir; baseline yeniden üretilmez.
Mevcut OneHotEncoder da sadece eğitimde fit edilir. Görülmemiş kategoriler modelin mevcut
unknown-category davranışına bırakılır. Resampling varsa yalnızca eğitimde uygulanır.

## Final test — ekip model ve eşik kararlarını bitirdikten sonra

```bash
python experiments/ece_evaluation.py --mode final --run-name ece_final_holdout_v1 --split-file outputs/ece_shared_split_v1/splits.csv
```

Bu mod geliştirme CV seçimini tekrarlar, seçilen modeli tüm geliştirme verisinde fit eder ve
**yalnızca seçilen aday + çoğunluk baseline'ını** final holdout'ta değerlendirir.
`holdout/` ve `holdout_baseline/` altında gerçek/tahmin edilen sınıf, P(Serious),
ROC-AUC, precision/recall/F1, macro F1, confusion matrix ve grafikler çıkar.
`y_true_binary=1`, Serious+Fatal anlamına gelir.
Final sonuç görüldükten sonra o test skoruna göre model veya eşik değiştirmeyin.
Kod farklı run adına izin verir; bu teknik izin, test setini tekrar tekrar tuning için kullanma izni değildir.

İrem threshold'u geliştirme validation/OOF verisinde seçerse, final çağrısına dosyayı değiştirmeden
aynı önceden sabitlenmiş eşiği verebilir:

```python
from experiments.ece_evaluation import run
run(run_name="ece_final_agreed_threshold", mode="final",
    split_file="outputs/ece_shared_split_v1/splits.csv",
    overrides={"CLASSIFICATION": {"decision_threshold": 0.4}})
```

0.4 burada yalnızca kullanım örneğidir; önerilmiş veya seçilmiş sonuç değildir.
`run(..., overrides=...)` yalnızca CLASSIFICATION ayarlarını kabul eder. Başka bölümler reddedilir.
Bu deney, yeni bir değerlendirme akışı olduğu için `main.run()` yerine kendi `run()` fonksiyonunu
kullanır; ana program ve diğer kişilerin modülleri değişmez, ortak runs_comparison dosyaları yazılmaz.

## Güvenli çıktı ve testler

- Run adı `ece_` ile başlamalıdır; `baseline`, yol içeren veya başkasına ait adlar reddedilir.
- Var olan bir run klasörü üzerine yazılmaz; yeni deneme için yeni ad gerekir.
- Yeni bağımlılık yoktur. `requirements.txt` sürümleri aynen kullanılır.
- Checks: `python experiments/ece_evaluation_checks.py`
- Sentetik kontroller: split tekrarlanabilirliği, satır çakışması, eğitimde öğrenilen preprocessing,
  pozitif sınıf/metrik doğruluğu, dosya hash kontrolü, CV/nested içinde holdout'a erişilmemesi,
  final akışının çalışması ve mevcut çıktılara yazma engeli.

Bu dosyalar yüklenen kaynak snapshot'ına göre hazırlanmıştır. Azra'nın yeni model sürümünü aldıktan
sonra checks ve geliştirme CV'yi yeni `ece_...` run adıyla yeniden çalıştırın.

## Bu teslimde doğrulananlar (29 Kasım 2026)

5 sentetik kontrol grubu geçti. Kurulum, `requirements.txt` içindeki tüm sabit sürümlerle yapıldı;
requirements dosyası değiştirilmedi. Python test ortamı 3.12'dir (ekibin notundaki 3.11 değildir).
Ham veri, bu konuşmada daha önce yüklenen `RTA Dataset.csv.xls` dosyasının CSV içeriğidir;
repodaki ham dosyayla aynı olduğuna ilişkin varsayım split'in SHA-256 kontrolüyle doğrulanmalıdır.
Repo dosyası farklıysa mevcut split'i zorla kullanmayın; ekipçe gerçek repo verisiyle yeniden hazırlayın.

Hazırlanan split: geliştirme **9.852** kayıt (1.521 Serious, 8.331 Slight),
holdout **2.464** kayıt (380 Serious, 2.084 Slight).
Mevcut config modelleriyle yalnızca geliştirme üzerinde 10-fold CV çalıştırıldı:

| Aday | Macro F1 (fold ort.) | Recall Serious | Precision Serious | ROC-AUC (fold ort.) |
|---|---:|---:|---:|---:|
| CART Gini | 0.5332 | 0.4064 | 0.2163 | 0.5891 |
| CART Entropy | 0.5369 | 0.4037 | 0.2214 | 0.5893 |
| C4.5-style Gain Ratio | 0.5723 | 0.3728 | 0.2591 | 0.6125 |

Bunlar Azra'nın henüz tamamlanmamış modelleri için **ön geliştirme sonuçlarıdır**.
Gerçek verinin final holdout değerlendirmesi çalıştırılmadı. Nested CV / final akışları sentetik
veride kontrol edildi; gerçek veride tam nested CV bu teslimde çalıştırılmadı.
