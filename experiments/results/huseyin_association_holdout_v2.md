# Birliktelik kurallari: holdout'ta tek seferlik dogrulama (split v2, kaza bazli)

Script uretir: `experiments/huseyin_association_holdout_v2.py`. Kurallar development'ta bulunup donduruldu (`outputs/huseyin_association_v2_accident/`); holdout'ta sadece olculdu, hicbir kural degistirilmedi ve bu sonuca gore hicbir secim yapilmayacak.

Holdout: 2.463 satir / 1.302 kaza; ciddi (Serious+Fatal) kaza orani 0.170 (221 kaza).

## Kisaca

- **Serious kurallari (22):** holdout lift'i 1'in ustunde olan kural 21/22 (%95). Medyan lift: development 1.97 -> development held-out fold'lari 1.81 -> holdout 1.68.
- **Guclu kurallar (9):** 8/9 kuralda holdout lift'i > 1; medyan lift development 2.02 -> holdout 1.80.
- **%95 guven araligi 1'in tamamen ustunde:** 22 kuralin 11 tanesinde (guclu 9 kuralin 7 tanesinde). Holdout kucuk: kurallar 3-353 kazaya dayaniyor.
- **Tek arac (Number_of_vehicles_involved=1) tek basina:** holdout'ta 353 kaza, ciddi orani 0.266, lift 1.57 (%95 GA 1.36-1.79). Diger 21 kuralin 11 tanesinde ciddi orani bundan yuksek, 10 tanesinde degil. Holdout'ta net tekrar eden sinyal tek arac kazasi; ek kosullarin katkisi holdout'ta acik degil.
- **Fatal kurali** (Light_conditions=Darkness - lights lit AND Number_of_vehicles_involved=1): development lift 3.47, holdout'ta 95 kazanin 5 tanesi olumlu (holdout'ta toplam 15 olumlu kaza), lift 4.57 (%95 GA 1.31-8.17). Yon ayni ama sayi cok kucuk; guclu bir yorum yapilamaz.

## Kural bazinda (sadece kayit icin; toplu okunmali)

| kural | guclu | dev kaza n(X) | dev lift | holdout n(X) | holdout ciddi | holdout lift | %95 GA |
|---|:-:|--:|--:|--:|--:|--:|--|
| Sex_of_driver=Male AND Light_conditions=Darkness - no lighting AND Number_of_vehicles_involved=1 -> Serious |  | 30 | 4.09 | 3 | 2 | 3.93 | 0.00-6.38 |
| Owner_of_vehicle=Owner AND Light_conditions=Darkness - no lighting AND Number_of_vehicles_involved=1 -> Serious |  | 31 | 3.96 | 3 | 2 | 3.93 | 0.00-6.38 |
| Light_conditions=Darkness - no lighting AND Number_of_vehicles_involved=1 -> Serious |  | 33 | 3.72 | 3 | 2 | 3.93 | 0.00-6.38 |
| Sex_of_driver=Male AND Light_conditions=Darkness - no lighting AND Weather_conditions=Normal -> Serious |  | 41 | 2.28 | 10 | 5 | 2.95 | 1.11-4.83 |
| Day_of_week=Saturday AND Number_of_vehicles_involved=1 -> Serious | evet | 187 | 2.22 | 53 | 18 | 2.00 | 1.27-2.74 |
| Weather_conditions=Normal AND Number_of_vehicles_involved=1 AND Time_period=Night (00-06) -> Serious | evet | 74 | 2.21 | 10 | 5 | 2.95 | 1.05-4.96 |
| Vehicle_driver_relation=Employee AND Number_of_vehicles_involved=1 AND Time_period=Evening (18-24) -> Serious | evet | 285 | 2.07 | 66 | 17 | 1.52 | 0.94-2.19 |
| Area_accident_occured=Residential areas AND Number_of_vehicles_involved=1 -> Serious | evet | 276 | 2.03 | 54 | 9 | 0.98 | 0.42-1.60 |
| Number_of_vehicles_involved=1 AND Vehicle_movement=Going straight AND Time_period=Evening (18-24) -> Serious |  | 259 | 2.03 | 67 | 17 | 1.49 | 0.88-2.13 |
| Vehicle_driver_relation=Employee AND Light_conditions=Darkness - lights lit AND Number_of_vehicles_involved=1 -> Serious | evet | 325 | 2.02 | 73 | 25 | 2.02 | 1.40-2.63 |
| Owner_of_vehicle=Owner AND Number_of_vehicles_involved=1 AND Time_period=Evening (18-24) -> Serious |  | 319 | 2.00 | 73 | 17 | 1.37 | 0.81-1.97 |
| Age_band_of_driver=18-30 AND Educational_level=Junior high school AND Number_of_vehicles_involved=1 -> Serious |  | 267 | 1.95 | 64 | 16 | 1.47 | 0.85-2.11 |
| Number_of_vehicles_involved=1 AND Time_period=Night (00-06) -> Serious |  | 98 | 1.91 | 17 | 8 | 2.77 | 1.38-4.19 |
| Number_of_vehicles_involved=1 AND Time_period=Evening (18-24) -> Serious | evet | 377 | 1.88 | 88 | 23 | 1.54 | 1.02-2.09 |
| Light_conditions=Darkness - lights lit AND Number_of_vehicles_involved=1 -> Serious | evet | 409 | 1.87 | 95 | 29 | 1.80 | 1.29-2.31 |
| Type_of_vehicle=Automobile AND Weather_conditions=Normal AND Number_of_vehicles_involved=1 -> Serious |  | 331 | 1.80 | 75 | 19 | 1.49 | 0.96-2.09 |
| Age_band_of_driver=18-30 AND Number_of_vehicles_involved=1 -> Serious |  | 453 | 1.78 | 96 | 24 | 1.47 | 0.97-1.97 |
| Types_of_Junction=No junction AND Number_of_vehicles_involved=1 -> Serious | evet | 568 | 1.77 | 114 | 35 | 1.81 | 1.33-2.27 |
| Road_surface_conditions=Wet or damp AND Number_of_vehicles_involved=1 -> Serious |  | 348 | 1.76 | 85 | 19 | 1.32 | 0.84-1.83 |
| Driving_experience=2-5yr AND Number_of_vehicles_involved=1 -> Serious |  | 327 | 1.75 | 85 | 22 | 1.52 | 1.00-2.05 |
| Defect_of_vehicle=No defect AND Lanes_or_Medians=Two-way (divided with broken lines road marking) AND Number_of_vehicles_involved=1 -> Serious |  | 345 | 1.75 | 79 | 27 | 2.01 | 1.47-2.63 |
| Number_of_vehicles_involved=1 -> Serious | evet | 1448 | 1.62 | 353 | 94 | 1.57 | 1.36-1.79 |
| Light_conditions=Darkness - lights lit AND Number_of_vehicles_involved=1 -> Fatal injury |  | 409 | 3.47 | 95 | 5 | 4.57 | 1.31-8.17 |

Not: kurallar birbiriyle cok ortusur (neredeyse hepsi tek arac kazalarini kapsar); 22 kural 22 bagimsiz kanit degildir. Guven araliklari kaza bootstrap'iyla (2.000 tekrar) hesaplandi.
