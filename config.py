"""
config.py - Projenin TUM ayarlanabilir parametreleri bu dosyadadir.
=====================================================================

Nasil kullanilir?
  * Degistirebileceginiz her satirin sonunda  [PARAM]  etiketi vardir.
  * [YORUM] etiketli satirlar, o parametreyi degistirince sonuclarda neye
    bakmaniz gerektigini anlatir (raporda yorumlama icin ipuclari).
  * Bir parametreyi degistirdikten sonra RUN_NAME'i de degistirin; boylece
    her deneyin ciktisi ayri bir klasore yazilir ve sonuclari yan yana
    karsilastirabilirsiniz (outputs/<RUN_NAME>/...).

Kod tarafinda hicbir modul bu dosyayi dogrudan import etmez; main.py bu
ayarlari okuyup ilgili modullere parametre olarak verir. Yani sadece bu
dosyayi (veya main.run(overrides=...)) degistirmeniz yeterli.
"""
from pathlib import Path

# =============================================================================
# 1. GENEL AYARLAR
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "data" / "RTA Dataset.csv"   # [PARAM] Orijinal (ham) dataset
OUTPUT_DIR = PROJECT_ROOT / "outputs"                   # Tum ciktilarin ana klasoru

RUN_NAME = "baseline"   # [PARAM] Deney adi. Ciktilar outputs/<RUN_NAME>/ altina yazilir.
RANDOM_STATE = 42       # [PARAM] Tekrarlanabilirlik icin rastgelelik tohumu.

TARGET_COLUMN = "Accident_severity"   # Ham veride hedef degisken (degistirmeyin)


# =============================================================================
# 1b. OZELLIK (FEATURE) GRUPLARI - kopyala/yapistir icin hazir listeler
# =============================================================================
# Asagidaki isimler ONISLENMIS veri icindir (Time -> Time_period olur).
# Siniflandirma / kumeleme / birliktelik bolumlerindeki "features" ayarlarinda
# bu gruplari dogrudan kullanabilirsiniz, orn:
#     "features": {"include": FEATURE_GROUPS["road"] + FEATURE_GROUPS["environment"]}
FEATURE_GROUPS = {
    "time": ["Time_period", "Day_of_week"],
    "driver": ["Age_band_of_driver", "Sex_of_driver", "Educational_level",
               "Vehicle_driver_relation", "Driving_experience"],
    "vehicle": ["Type_of_vehicle", "Owner_of_vehicle", "Defect_of_vehicle"],   # Service_year_of_vehicle %55 eksik -> varsayilan olarak cikar
    "road": ["Area_accident_occured", "Lanes_or_Medians", "Road_allignment", "Types_of_Junction",
             "Road_surface_type", "Road_surface_conditions"],
    "environment": ["Light_conditions", "Weather_conditions"],
    "accident": ["Type_of_collision", "Number_of_vehicles_involved", "Vehicle_movement",
                 "Pedestrian_movement", "Cause_of_accident"],
    "outcome_like": ["Number_of_casualties"],   # kaza SONRASI bilinen bilgi
}
# Ham veride ayrica 6 kazazede (casualty) sutunu ve Service_year_of_vehicle vardir;
# bunlar varsayilan ayarlarla onislemede cikarilir (bkz. PREPROCESSING).


# =============================================================================
# 2. HEDEF DEGISKEN (TARGET)
# =============================================================================
TARGET_MODE = "binary"   # [PARAM] "binary"  -> Serious (Fatal+Serious) vs Slight
                         #         "multiclass" -> Fatal / Serious / Slight (3 sinif)
# [YORUM] "multiclass" modunda Fatal sinifinin recall degerine bakin: 158 kayitla
#         modelin bu sinifi ogrenmesinin ne kadar zor oldugunu gosterir.

TARGET_MAPPING = {
    "binary": {
        "Slight Injury": "Slight",
        "Serious Injury": "Serious",
        "Fatal injury": "Serious",      # Fatal + Serious birlestiriliyor (KSI yaklasimi)
    },
    "multiclass": {
        "Slight Injury": "Slight",
        "Serious Injury": "Serious",
        "Fatal injury": "Fatal",
    },
}
POSITIVE_CLASS = "Serious"   # Binary modda "pozitif" sinif (recall/precision bu sinif icin)


# =============================================================================
# 3. ONISLEME (PREPROCESSING)
# =============================================================================
PREPROCESSING = {
    # --- 3.0 Ozellik secimi ve kategori birlestirme (HAM sutun adlariyla) -------
    "include_columns": None,   # [PARAM] None -> tum ham sutunlar. Liste verirseniz SADECE bunlar kullanilir.
    # Ornek:
    # "include_columns": ["Time", "Day_of_week", "Age_band_of_driver", "Driving_experience",
    #                     "Light_conditions", "Weather_conditions", "Road_surface_conditions",
    #                     "Type_of_collision", "Number_of_vehicles_involved", "Cause_of_accident"],
    # Not: Burada elle secilen sutunlar casualty / outcome-like toggle'larindan etkilenmez,
    #      ama eksik orani missing_drop_threshold'u asarsa yine cikarilir.

    "category_mapping": {},    # [PARAM] Kategorileri elle birlestirme / yeniden adlandirma (chap2: aggregation)
    # Ornek: 3 karanlik kategorisini tek "Darkness" yapmak, hava durumunu sadelestirmek:
    # "category_mapping": {
    #     "Light_conditions": {"Darkness - lights lit": "Darkness", "Darkness - no lighting": "Darkness",
    #                          "Darkness - lights unlit": "Darkness"},
    #     "Weather_conditions": {"Raining and Windy": "Raining", "Cloudy": "Other", "Windy": "Other",
    #                            "Fog or mist": "Other", "Snow": "Other"},
    # },
    # [YORUM] Birlestirme kurallari daha genel ve guvenilir yapar ama detay kaybettirir:
    #         "Darkness - no lighting" (%28 ciddi) ile "lights lit" (%17) farki kaybolur.

    # --- 3.1 Gizli eksik degerler ----------------------------------------------
    # Veride bazi eksikler bos degil, asagidaki metinlerle yazilmis. Bunlar NaN yapilir.
    "hidden_missing_tokens": ["Unknown", "unknown", "na", "NA", "Unknown or other"],  # [PARAM]
    "treat_other_as_missing": False,   # [PARAM] True: "Other"/"other" da eksik sayilir.
    # [YORUM] "Other" gercek bir kategori mi, yoksa "bilinmiyor" mu? True yapip
    #         Area_accident_occured (%31 "Other") gibi degiskenlerin dusup dusmedigine bakin.

    # --- 3.2 Yazim hatalarini duzeltme -----------------------------------------
    "fix_typos": True,   # [PARAM] Bas/son bosluklar, "NormalNormal", "statioNot a Pedestrianry" vb.

    # --- 3.3 Cikarilacak sutunlar ----------------------------------------------
    "drop_columns": [],  # [PARAM] Her durumda cikarilacak sutunlar, orn. ["Owner_of_vehicle"]

    # Kazazede (casualty) sutunlari: kazanin degil, tek bir kazazedenin bilgisi.
    # %36'si "na" ve kaza kosullarini anlatmiyor -> varsayilan olarak cikariliyor.
    "casualty_columns": [
        "Casualty_class", "Sex_of_casualty", "Age_band_of_casualty",
        "Casualty_severity", "Work_of_casuality", "Fitness_of_casuality",
    ],
    "drop_casualty_columns": True,   # [PARAM]

    # Sonuca yakin (outcome-like) sutunlar: kaza OLDUKTAN sonra bilinen bilgiler.
    # Number_of_casualties hedefle en guclu iliskili degisken (Cramer's V = 0.12),
    # ama "kosul" degil "sonuc" bilgisi sayilabilir.
    "outcome_like_columns": ["Number_of_casualties"],
    "drop_outcome_like_columns": True,    # [PARAM] Ana ayar: True (sonuc bilgisi modele girmez, leakage yok)
    # [YORUM] False ile calistirilan hali experiments/preprocessing_sensitivity.py icinde
    #         "pre_casualties_included" deneyidir. Fark buyukse, modelin basarisinin buyuk kismi
    #         bu "sonuc" bilgisinden geliyor demektir.

    # --- 3.4 Eksik deger stratejisi --------------------------------------------
    "missing_drop_threshold": 0.40,   # [PARAM] Eksik orani bunun USTUNDE olan sutun cikarilir.
    # [YORUM] 0.40 ile Service_year_of_vehicle (~%55) cikar, Defect_of_vehicle (~%36) kalir.
    #         0.30 yaparsaniz Defect_of_vehicle da cikar.

    "missing_strategy": "category",   # [PARAM] Kalan eksikler icin:
                                      #   "category"  -> "Missing" adli ayri bir kategori
                                      #   "mode"      -> en sik deger ile doldur
                                      #   "drop_rows" -> eksik iceren satirlari sil (dikkat: veri kaybi)
    "missing_strategy_per_column": {},  # [PARAM] Sutun bazli istisna, orn. {"Driving_experience": "mode"}
    "missing_label": "Missing",

    # --- 3.5 Saat -> gun dilimi (ayriklastirma / discretization) ---------------
    # (baslangic_saati, bitis_saati) -> baslangic dahil, bitis haric
    "time_bins": {                      # [PARAM] None yaparsaniz Time sutunu tamamen cikarilir.
        "Night (00-06)": (0, 6),
        "Morning (06-12)": (6, 12),
        "Afternoon (12-18)": (12, 18),
        "Evening (18-24)": (18, 24),
    },

    # --- 3.6 Sayisal sutunlar ----------------------------------------------------
    # Iki sayisal sutun da az degerli; kategorik araliklara cevriliyor (Apriori ve
    # K-modes kategorik veri istiyor). Sinirlar: (a, b] araliklari.
    "numeric_bins": {                   # [PARAM]
        "Number_of_vehicles_involved": ([0, 1, 2, 3, float("inf")], ["1", "2", "3", "4+"]),
        "Number_of_casualties":        ([0, 1, 2, 3, float("inf")], ["1", "2", "3", "4+"]),
    },

    # --- 3.7 Nadir kategoriler -------------------------------------------------
    "rare_category_min_count": 20,   # [PARAM] Bundan az gorulen kategoriler "Rare" altinda birlesir.
                                     #         0 yaparsaniz kapali.
    "rare_label": "Rare",
    # [YORUM] Cok nadir kategoriler agacta asiri ogrenmeye (overfitting), Apriori'de
    #         guvenilmez kurallara yol acar. 50 gibi bir degerle sonuclarin nasil degistigine bakin.
}


# =============================================================================
# 4. TANIMLAYICI ISTATISTIK (EDA)
# =============================================================================
EDA = {
    "top_n_cramers_v": 15,   # [PARAM] Grafikte gosterilecek en iliskili degisken sayisi
}


# =============================================================================
# 5. SINIFLANDIRMA - KARAR AGACLARI (chap3)
# =============================================================================
CLASSIFICATION = {
    # Tum modellerin varsayilan ozellik secimi (onislenmis isimlerle; FEATURE_GROUPS kullanilabilir)
    "features": {"include": None, "exclude": []},   # [PARAM] include=None -> tum ozellikler

    # Karsilastirilacak modeller. Istediginiz kadar model ekleyip cikarabilirsiniz.
    #   algorithm = "cart" -> scikit-learn CART (ikili bolme, one-hot kodlama)
    #   algorithm = "c45"  -> projeye ozel C4.5 tarzi agac (Gain Ratio, cok yollu bolme)
    # Her modele ayrica "features": {"include": [...], "exclude": [...]} verebilirsiniz;
    # verilirse yukaridaki genel "features" ayarinin yerine gecer.
    "models": {
        # FINAL MODEL (split v2, kaza bazli): 28 aday arasindan ROC-AUC + 1-SE ile secildi
        # (experiments/huseyin_tree_v2.py), holdout'ta bir kez degerlendirildi (experiments/azra_final_holdout_v2.py).
        # Tam agac + cost-complexity post-pruning; 10 yaprak. Esik: decision_threshold = 0.5.
        "CART_gini_final": {
            "algorithm": "cart",
            "criterion": "gini",
            "max_depth": None,          # budamayi ccp_alpha yapar
            "min_samples_leaf": 1,
            "ccp_alpha": 0.0015,
        },
        # Asagidaki uc model ilk kesif (outputs/baseline) icin kullanilan referans modellerdir.
        "CART_gini": {
            "algorithm": "cart",
            "criterion": "gini",        # [PARAM] "gini" veya "entropy"
            "max_depth": 6,             # [PARAM] Pre-pruning: maksimum derinlik (None = sinirsiz)
                                        #         (ilk kesif ayari; final model icin yukariya bakin)
            "min_samples_leaf": 20,     # [PARAM] Pre-pruning: bir yaprakta en az kayit
            "min_samples_split": 2,     # [PARAM] Pre-pruning: bolunmek icin dugumde en az kayit
            "ccp_alpha": 0.0,           # [PARAM] Post-pruning (cost-complexity). Orn. 0.0005
        },
        "CART_entropy": {
            "algorithm": "cart",
            "criterion": "entropy",
            "max_depth": 6,
            "min_samples_leaf": 20,
            "ccp_alpha": 0.0,
        },
        "C45_gain_ratio": {
            "algorithm": "c45",
            "max_depth": 5,             # [PARAM] Cok yollu bolme oldugu icin daha sig tutulur
            "min_samples_leaf": 20,     # [PARAM]
            "min_gain_ratio": 0.01,     # [PARAM] Bundan dusuk Gain Ratio'lu bolme yapilmaz
        },
        # Ornek: sadece yol ve cevre kosullarini kullanan bir model (yorumu acmak icin kaldirin):
        # "C45_road_environment_only": {
        #     "algorithm": "c45", "max_depth": 5, "min_samples_leaf": 20, "min_gain_ratio": 0.01,
        #     "features": {"include": FEATURE_GROUPS["road"] + FEATURE_GROUPS["environment"]},
        # },
        # [YORUM] Ayni algoritmayi farkli ozellik gruplariyla calistirip ROC-AUC'yi karsilastirin:
        #         "Siddeti en cok surucu mu, yol mu, cevre kosullari mi acikliyor?"
    },
    "include_baseline": True,   # Her kaza icin cogunluk sinifini tahmin eden referans model

    # --- Dengesizlik (class imbalance) - SADECE egitim fold'larina uygulanir ---
    "imbalance_method": "class_weight",   # [PARAM] "none" | "class_weight" | "undersample" | "oversample"
    "class_weight": "balanced",   # [PARAM] imbalance_method="class_weight" iken: "balanced" veya elle
                                  #         {"Serious": 3, "Slight": 1} (cost-sensitive, chap3)
    "sampling_ratio": 1.0,    # [PARAM] Under/oversample sonrasi azinlik/cogunluk orani (1.0 = esit)
    # [YORUM] "none" ile calistirip Serious recall'un neredeyse 0'a dustugunu gorun
    #         (accuracy paradox). Sonra class_weight / undersample ile karsilastirin.

    # --- Degerlendirme ---
    "cv_folds": 10,               # [PARAM] Stratified k-fold
    "selection_metric": "roc_auc",  # [PARAM] Model / parametre secimi (esikten bagimsiz). 1-SE kurali ile kullanilir.
    "decision_threshold": 0.5,    # [PARAM] Binary: P(Serious) >= esik ise "Serious" tahmin et
    # [YORUM] Esigi dusurmek recall'u artirir, precision'i dusurur. threshold_analysis
    #         tablosu farkli esiklerin etkisini gosterir.
    "threshold_grid": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],

    # --- Overfitting analizi: parametre taramasi ---
    # Secilen modelin TEK bir parametresi farkli degerlerle denenir; egitim ve CV skorlari cizilir.
    "param_sweep": {
        "enabled": True,                                   # [PARAM]
        "model": "CART_gini",                              # [PARAM] Hangi model taransin
        "param": "max_depth",                              # [PARAM] orn. "min_samples_leaf", "ccp_alpha"
        "values": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None],  # [PARAM]
        # Ornekler:
        #   "param": "min_samples_leaf", "values": [1, 5, 10, 20, 50, 100, 200]
        #   "param": "ccp_alpha",        "values": [0.0, 0.0002, 0.0005, 0.001, 0.002, 0.005]
    },
    # [YORUM] Egitim skoru surekli artarken CV skoru bir noktadan sonra duser:
    #         bu nokta overfitting'in basladigi yerdir (chap3 overfitting slaytlari).

    # --- Raporlama ---
    "n_rules_to_report": 15,   # [PARAM] Her model icin raporlanacak en riskli kural sayisi
    "min_rule_support": 30,    # [PARAM] Kural raporunda yapraktaki en az kayit sayisi
    "plot_tree_depth": 3,      # Agac gorselinde gosterilecek derinlik
}


# =============================================================================
# 6. KUMELEME (chap5)
# =============================================================================
CLUSTERING = {
    "features": {"include": None, "exclude": []},   # [PARAM] Kumelemede kullanilacak ozellikler
    # Ornek: kazalari sadece zaman ve cevre kosullarina gore gruplamak:
    #   "features": {"include": FEATURE_GROUPS["time"] + FEATURE_GROUPS["environment"] + FEATURE_GROUPS["road"]}
    # [YORUM] Az ve anlamli ozellikle kumeler genelde daha net ayrisir (silhouette artar).
    #         Hedef degisken (siddet) hicbir zaman kumelemeye girmez.
    "k_range": [2, 3, 4, 5, 6, 7, 8],   # [PARAM] Denenecek kume sayilari
    "k_final": None,          # [PARAM] None -> en yuksek silhouette'e gore otomatik secilir.
                              #         Sayi verirseniz (orn. 4) o k kullanilir.
    "min_cluster_share": 0.05,  # [PARAM] Otomatik k seciminde, en kucuk kumesi verinin %5'inden
                                #         kucuk olan k degerleri elenir (dejenere kumeler).
    # [YORUM] Silhouette, "1 dev kume + birkac tekil nokta" gibi anlamsiz cozumlere de
    #         yuksek skor verebilir. Bu yuzden silhouette_by_k.csv'deki kume boyutlarina bakin.

    "kmodes": {
        "init": "Huang",      # [PARAM] "Huang" veya "Cao"
        "n_init": 5,          # [PARAM] Farkli baslangiclarla kac kez calissin
        "max_iter": 100,
    },
    "hierarchical": {
        "enabled": True,          # [PARAM]
        "sample_size": 3000,      # [PARAM] Hiyerarsik kumeleme O(n^2) bellek ister -> orneklem
        # Karsilastirilacak varyantlar: (benzerlik olcusu, birlestirme yontemi)
        #   similarity: "jaccard" (ortak 0'lari saymaz) | "smc" (sayar)
        #               | "euclidean" (one-hot uzerinde; Ward icin zorunlu)
        #   linkage   : "average" | "complete" | "single" | "ward"
        "variants": [                                         # [PARAM]
            {"similarity": "jaccard", "linkage": "average"},
            {"similarity": "smc", "linkage": "average"},
            {"similarity": "euclidean", "linkage": "ward"},
        ],
        # [YORUM] Bu veride "average" linkage tek dev kume + tekil noktalar uretir (outlier'lar
        #         ayri kume olur). Ward daha dengeli kumeler verir. One-hot veride Oklid mesafesinin
        #         karesi = 2 x (farkli degisken sayisi), yani Ward da K-modes ile ayni "uyusmazlik"
        #         mantigina dayanir. Jaccard vs SMC farki icin README'ye bakin.
    },
    "silhouette_sample_size": 3000,   # [PARAM] Silhouette hesabi icin orneklem (hiz icin)
    "n_profile_features": 6,          # [PARAM] Kume profilinde gosterilecek ayirt edici ozellik sayisi
}


# =============================================================================
# 7. BIRLIKTELIK KURALLARI - APRIORI (chap4 & chap7)
# =============================================================================
ASSOCIATION = {
    # Kuralin sol tarafinda (X) kullanilabilecek ozellikler
    "features": {"include": None, "exclude": []},   # [PARAM]
    # Ornek: sonuc bilgisini kurallardan cikarmak: "features": {"include": None, "exclude": ["Number_of_casualties"]}

    # Kurallar "X -> hedef" seklinde aranir. Her hedef: (sutun, deger)
    #   "target"             -> TARGET_MODE'a gore olusan hedef (Serious / Slight ...)
    #   "severity_original"  -> ham 3 sinifli siddet (Fatal injury / Serious Injury / Slight Injury)
    "targets": [                                  # [PARAM]
        ("target", "Serious"),
        ("severity_original", "Fatal injury"),
    ],
    "max_antecedent_len": 3,     # [PARAM] Kuralin sol tarafinda en fazla kac kosul

    # --- Support esigi ---
    "use_multiple_min_support": True,   # [PARAM] False -> tek bir min_support kullanilir
    "min_support": 0.01,                # [PARAM] Tek esik (use_multiple_min_support=False iken)
    # Multiple Minimum Support (Liu vd., 1999):
    #   MIS(item) = max(beta * support(item), mis_floor)
    #   Bir itemset'in esigi = icindeki item'larin MIS degerlerinin EN KUCUGU
    "mis_beta": 0.1,                    # [PARAM] 0-1 arasi. Buyudukce sik item'larin esigi yukselir.
    "mis_floor": 0.003,                 # [PARAM] En dusuk izin verilen esik (12316 * 0.003 = ~37 kaza)
    "mis_overrides": {                  # [PARAM] Belirli item'lar icin elle esik
        "severity_original=Fatal injury": 0.002,
    },
    # [YORUM] use_multiple_min_support=False ve min_support=0.01 ile calistirin:
    #         Fatal kurallarinin neredeyse tamamen kayboldugunu gorursunuz.

    # --- Kural filtreleri ---
    "min_confidence": 0.0,      # [PARAM] Hedef nadir oldugu icin confidence dusuk kalir; asil filtre lift
    "min_lift": 1.2,            # [PARAM] Lift >= 1.2: kosul riski en az %20 artiriyor
    "min_antecedent_count": 30, # [PARAM] Kosulun (X) en az kac kazada gorulmesi gerektigi.
                                #         Kucuk orneklemde %100 confidence'li ama guvenilmez kurallari eler.
    "min_improvement": 0.02,    # [PARAM] Uzun kural, alt kurallarindan en az bu kadar daha yuksek
                                #         confidence'a sahip olmali. Orn. "Karanlik" kuralina
                                #         "Sex=Male" eklemek confidence'i 1-2 puan artiriyorsa elenir.
    "alpha": 0.05,              # [PARAM] Fisher exact testi icin anlamlilik duzeyi (BH duzeltmeli)
    "only_significant": True,   # [PARAM] True -> sadece BH duzeltmesinden sonra anlamli kurallar
    # [YORUM] False yapip kural sayisinin ne kadar arttigina bakin: binlerce kural test edildiginde
    #         bir kismi tesadufen "iyi" gorunur (multiple testing problemi).
    "exclude_missing_items": True,   # "X=Missing" ve "X=Rare" item'lari kurala girmesin
    "sort_by": "lift",          # [PARAM] "lift" | "confidence" | "support"
    "top_n": 30,                # [PARAM] Raporlanacak kural sayisi

    # --- Kume bazli kurallar (Kumar & Toshniwal, 2015) ---
    "per_cluster": True,        # [PARAM] K-modes kumelerinin her birinde ayri kural cikar
    "per_cluster_top_n": 10,
}
