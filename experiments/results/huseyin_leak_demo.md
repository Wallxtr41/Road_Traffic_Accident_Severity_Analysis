# Eski satir bazli split'teki sizinti: sayilar ve gercek bir ornek

Script uretir: `experiments/huseyin_leak_demo.py`. Model secimi yok; skor karsilastirmasi sadece v2 development'ta.

## Kazalar nasil bulundu

Ham dosyada, orijinal sirada, su 7 sutunun hepsi bir onceki satirla ayni ise satir ayni kazaya ait sayilir: Time, Day_of_week, Number_of_vehicles_involved, Number_of_casualties, Light_conditions, Weather_conditions, Road_surface_conditions. Siddet (etiket) kullanilmaz. Satir silinmez/birlestirilmez; her satira bir accident_id verilir.

- 12,316 satir -> 6,506 kaza (kaza basina 1.89 satir).
- Kaza boyutu: 1 satir: 2,207, 2 satir: 3,280, 3 satir: 682, 4 satir: 244, 5 satir: 46, 6 satir: 34, 7 satir: 11, 8 satir: 2.
- Ayni kazanin ardisik satirlari siddeti %99.6 paylasiyor (diger ardisik ciftlerde %74.5).
- Siddeti karisik kaza: 19 / 6,506.
- Satir sayisi arac sayisindan fazla olan kaza: %12 (gruplama cikarimdir, kusursuz degil).

## Eski split (v1, satir bazli 80/20)

- 1,593 kaza hem development hem holdout tarafina dusmus.
- v1 holdout satirlarinin 1,749 / 2,464 tanesinin (%71.0) ayni kazadan bir satiri development'ta.
- Ciddi holdout satirlari: 226 / 380.
- Bu satirlarda development'taki ikizin etiketini kopyalamak %99.4 dogru (ROC-AUC 0.988).

## Ornek: ham satir 592 ve 593 (ayni kaza)

v1'de: satir 592 = holdout, satir 593 = development. v2'de ikisi de ayni tarafta.

| sutun | satir 592 | satir 593 |
|---|---|---|
| Time | 23:35:00 | 23:35:00 |
| Day_of_week | Wednesday | Wednesday |
| Number_of_vehicles_involved | 2 | 2 |
| Number_of_casualties | 1 | 1 |
| Light_conditions | Darkness - lights lit | Darkness - lights lit |
| Weather_conditions | Normal | Normal |
| Road_surface_conditions | Dry | Dry |
| Age_band_of_driver | 31-50 | 31-50 |
| Sex_of_driver | Male | Male |
| Driving_experience | Above 10yr | Below 1yr |
| Type_of_vehicle | Automobile | Pick up upto 10Q |
| Vehicle_driver_relation | Employee | Employee |
| Educational_level | Above high school | High school |
| Accident_severity | Serious Injury | Serious Injury |

## Sizintinin skora etkisi (sadece v2 development, ayni satirlar)

| model | fold'lama | fold'lara bolunen kaza | ROC-AUC |
|---|---|--:|--|
| final row tree (CART_gini_ccp_0p0015) | row-level StratifiedKFold(10) | 3,185 | 0.623 ± 0.024 |
| unpruned CART | row-level StratifiedKFold(10) | 3,185 | 0.554 ± 0.019 |
| final row tree (CART_gini_ccp_0p0015) | accident-grouped (split v2 inner_fold) | 0 | 0.616 ± 0.026 |
| unpruned CART | accident-grouped (split v2 inner_fold) | 0 | 0.540 ± 0.023 |

Satir bazli fold'lar skoru biraz sisiriyor; budanmis kucuk agac tek tek kazalari ezberleyemedigi icin fark kucuk, ama satir bazli sayilara guvenilemez.
