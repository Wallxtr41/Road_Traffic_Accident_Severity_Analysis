"""huseyin_dataset_explainer.py - Veri setini tanitan Turkce sayfa (HTML) + tablolar
==================================================================================
Ne yapar (sadece development satirlari; holdout okunmaz, analiz edilmez):
  1. Sutun sutun profil: her ham sutunun anlami, degerleri, kac farkli degeri / araligi, eksikleri
     (bos hucre + "Unknown" / "na" gibi gizli eksikler) ve her degerin Serious orani.
     Veri "hafif temizlenmis" haliyle anlatilir: yazim hatalari duzeltilmis, gizli eksikler eksik sayilmis.
     Ayrica on islemenin (src/preprocessing.py) her sutuna ne yaptigi yazilir.
  2. Ozellikler arasi iliski: yanliligi duzeltilmis Cramer's V matrisi, en guclu ciftler, hedefle iliski.
  3. Kaza bazliya cevirme: kazayi nasil tanidik, kanitlar, kaza basina satir, neyin degistigi.
  4. Veri celiskileri: ayni kazanin satirlari arasinda degisen sutunlar, birbiriyle celisen sutunlar.

Calistirma (proje klasorunden):
    python experiments/huseyin_dataset_explainer.py

Ciktilar:
    outputs/huseyin_dataset_profile/*.csv, facts.json        -> tablolar
    experiments/results/huseyin_dataset_explainer.html        -> sayfa (tek dosya, her tarayicida acilir)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import config as C  # noqa: E402
import experiments.huseyin_association_rules as H  # noqa: E402
from experiments.accident_split_v2 import ACCIDENT_KEY  # noqa: E402
from experiments.huseyin_association_explainer import CSS, esc, n_, num, pct, table  # noqa: E402
from src.preprocessing import fix_typos  # noqa: E402

OUT = ROOT / "outputs" / "huseyin_dataset_profile"
HTML_OUT = ROOT / "experiments" / "results" / "huseyin_dataset_explainer.html"
TARGET = C.TARGET_COLUMN
MISSING = "(eksik)"
HIDDEN = list(C.PREPROCESSING["hidden_missing_tokens"])
MIN_N_RATE = 30   # bir degerin Serious orani yorumlanacaksa en az bu kadar satir

GROUPS = {
    "Zaman": ["Time", "Day_of_week"],
    "Sürücü": ["Age_band_of_driver", "Sex_of_driver", "Educational_level", "Vehicle_driver_relation",
               "Driving_experience"],
    "Araç": ["Type_of_vehicle", "Owner_of_vehicle", "Service_year_of_vehicle", "Defect_of_vehicle", "Vehicle_movement"],
    "Yol ve çevre": ["Area_accident_occured", "Lanes_or_Medians", "Road_allignment", "Types_of_Junction",
                     "Road_surface_type", "Road_surface_conditions", "Light_conditions", "Weather_conditions"],
    "Kazanın kendisi": ["Type_of_collision", "Number_of_vehicles_involved", "Number_of_casualties",
                        "Cause_of_accident", "Pedestrian_movement"],
    "Kazazede (yaralanan kişi)": ["Casualty_class", "Sex_of_casualty", "Age_band_of_casualty", "Casualty_severity",
                                  "Work_of_casuality", "Fitness_of_casuality"],
    "Hedef": [TARGET],
}
TR = {   # Turkce ad + kisa anlam
    "Time": ("Saat", "Kazanın saati (ss:dd:ss). Modelde saat yerine dört gün dilimi kullanılıyor."),
    "Day_of_week": ("Haftanın günü", "Kazanın olduğu gün."),
    "Age_band_of_driver": ("Sürücü yaş grubu", "Bu satırdaki sürücünün yaş aralığı."),
    "Sex_of_driver": ("Sürücü cinsiyeti", "Bu satırdaki sürücünün cinsiyeti."),
    "Educational_level": ("Sürücü eğitim düzeyi", "Sürücünün en yüksek eğitim düzeyi."),
    "Vehicle_driver_relation": ("Sürücü–araç ilişkisi", "Sürücü aracın sahibi mi, çalışan mı (işveren aracı) vb."),
    "Driving_experience": ("Sürücü deneyimi", "Sürücünün kaç yıldır araç kullandığı (ehliyetsiz dahil)."),
    "Type_of_vehicle": ("Araç türü", "Bu satırdaki aracın türü. 'q' (quintal, 100 kg) kamyonun taşıma kapasitesi; "
                        "'?' işareti ham dosyada bozulmuş bir tire karakteri (ör. 11?40Q = 11–40 q)."),
    "Owner_of_vehicle": ("Araç sahibi", "Aracın kime ait olduğu (kişi, devlet, kurum)."),
    "Service_year_of_vehicle": ("Araç yaşı", "Aracın kaç yıldır kullanıldığı."),
    "Defect_of_vehicle": ("Araç kusuru", "Araçta kusur olup olmadığı. '5' ve '7' kodlarının anlamı belgelenmemiş."),
    "Vehicle_movement": ("Araç hareketi", "Kaza anında aracın ne yaptığı (düz gidiyor, geri gidiyor, dönüyor...)."),
    "Area_accident_occured": ("Kaza bölgesi", "Kazanın olduğu yerin çevresi (ofis, yerleşim, okul, kilise...)."),
    "Lanes_or_Medians": ("Şerit / refüj", "Yolun şerit düzeni ve ortada refüj olup olmadığı."),
    "Road_allignment": ("Yol geometrisi", "Yolun düz/virajlı, düz arazi/dağlık olması."),
    "Types_of_Junction": ("Kavşak tipi", "Kaza yerindeki kavşağın şekli (Y, dört yol, kavşak yok...)."),
    "Road_surface_type": ("Yol kaplaması", "Asfalt, toprak, çakıl."),
    "Road_surface_conditions": ("Yol yüzeyi durumu", "Kuru, ıslak, karlı, su baskını."),
    "Light_conditions": ("Işık durumu", "Gün ışığı ya da karanlık (lambalar yanıyor / yanmıyor / aydınlatma yok)."),
    "Weather_conditions": ("Hava durumu", "Normal, yağmurlu, bulutlu, rüzgârlı, kar, sis."),
    "Type_of_collision": ("Çarpışma türü", "Araç–araç, yaya çarpması, yol kenarı nesnesine çarpma, devrilme..."),
    "Number_of_vehicles_involved": ("Araç sayısı", "Kazaya karışan araç sayısı (kaza için tek sayı)."),
    "Number_of_casualties": ("Yaralı sayısı", "Kazadaki kazazede (yaralanan / ölen) sayısı."),
    "Cause_of_accident": ("Kaza nedeni", "Polisin kaydettiği neden (takip mesafesi yok, şerit değiştirme...)."),
    "Pedestrian_movement": ("Yaya hareketi", "Kazada yaya varsa ne yapıyordu; yoksa 'Not a Pedestrian'."),
    "Casualty_class": ("Kazazede sınıfı", "Yaralanan kişi sürücü mü, yolcu mu, yaya mı."),
    "Sex_of_casualty": ("Kazazede cinsiyeti", "Yaralanan kişinin cinsiyeti."),
    "Age_band_of_casualty": ("Kazazede yaş grubu", "Yaralanan kişinin yaş aralığı. '5' değerinin anlamı belgelenmemiş "
                             "(büyük ihtimalle 5 yaş altı)."),
    "Casualty_severity": ("Kazazede yaralanma derecesi", "1 / 2 / 3 kodları. Kodların anlamı belgelenmemiş."),
    "Work_of_casuality": ("Kazazedenin işi", "Yaralanan kişinin mesleği."),
    "Fitness_of_casuality": ("Kazazedenin sağlık durumu", "Normal, sağır, kör..."),
    TARGET: ("Kaza şiddeti (hedef)", "Kazanın şiddeti: hafif yaralanma, ciddi yaralanma, ölüm."),
}
LEVEL = {   # bir sutun mantiken neyi anlatir
    **{c: "kaza (anahtar)" for c in ACCIDENT_KEY},
    **{c: "kaza (olmalı)" for c in ["Area_accident_occured", "Lanes_or_Medians", "Road_allignment",
                                    "Types_of_Junction", "Road_surface_type", "Type_of_collision", TARGET]},
    **{c: "araç / sürücü" for c in GROUPS["Sürücü"] + GROUPS["Araç"] + ["Cause_of_accident"]},
    **{c: "kazazede" for c in GROUPS["Kazazede (yaralanan kişi)"] + ["Pedestrian_movement"]},
}
KEY_TR = ", ".join(f"{TR[c][0]} (<code>{c}</code>)" for c in ACCIDENT_KEY)


def assert_claims(ok, msg):
    if not ok:
        raise AssertionError(f"Metindeki iddia veriyle uyusmuyor, metni guncelleyin: {msg}")


# -----------------------------------------------------------------------------
# Istatistik yardimcilari
# -----------------------------------------------------------------------------
def cramers_v_bc(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    """Yanliligi duzeltilmis Cramer's V (Bergsma 2013) + ki-kare p + kullanilan satir sayisi.
    Eksik (NaN) iceren satirlar bu cift icin atilir."""
    m = x.notna() & y.notna()
    ct = pd.crosstab(x[m], y[m]).to_numpy()
    n = ct.sum()
    r, k = ct.shape
    if r < 2 or k < 2 or n < 3:
        return np.nan, np.nan, int(n)
    chi2, p = chi2_contingency(ct, correction=False)[:2]
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    den = min(kc - 1, rc - 1)
    return (float(np.sqrt(phi2 / den)) if den > 0 else np.nan), float(p), int(n)


def strength_tr(v: float) -> str:
    if pd.isna(v):
        return "–"
    return "yok denecek kadar" if v < 0.05 else "zayıf" if v < 0.15 else "orta" if v < 0.3 else "güçlü"


# -----------------------------------------------------------------------------
# Veri
# -----------------------------------------------------------------------------
def load():
    raw_dev, dev_ids, outer, groups, info = H.load_development()
    clean = fix_typos(raw_dev)                       # yazim hatalari + bosluklar
    hidden = {c: int(clean[c].isin(HIDDEN).sum()) for c in clean.columns}
    nan_raw = {c: int(clean[c].isna().sum()) for c in clean.columns}
    light = clean.copy()
    for c in light.columns:
        if c != TARGET:
            light.loc[light[c].isin(HIDDEN), c] = np.nan   # gizli eksik -> eksik
    serious = clean[TARGET].map(C.TARGET_MAPPING[C.TARGET_MODE]).eq(C.POSITIVE_CLASS).to_numpy()
    data = H.prepare_data(raw_dev)                   # projenin on islemesi (karsilastirma icin)
    feats_assoc = H.select_features(data.feature_cols, H.association_settings().get("features"), where="ASSOCIATION")
    return dict(raw_dev=raw_dev, clean=clean, light=light, hidden=hidden, nan_raw=nan_raw, serious=serious,
                groups=np.asarray(groups), info=info, data=data, feats_assoc=feats_assoc)


def hour_of(time: pd.Series) -> pd.Series:
    return pd.to_datetime(time, format="%H:%M:%S", errors="coerce").dt.hour


def time_period(time: pd.Series) -> pd.Series:
    h = hour_of(time)
    out = pd.Series(np.nan, index=time.index, dtype=object)
    for lab, (a, b) in C.PREPROCESSING["time_bins"].items():
        out[(h >= a) & (h < b)] = lab
    return out


def analysis_view(light: pd.DataFrame) -> pd.DataFrame:
    """Iliski analizi icin: saat -> gun dilimi, sayilar 1/2/3/4+ (on islemedeki gibi), eksikler NaN."""
    v = light.drop(columns=[TARGET]).copy()
    v["Time"] = time_period(v["Time"])
    for c, (edges, labels) in C.PREPROCESSING["numeric_bins"].items():
        v[c] = pd.cut(v[c], bins=edges, labels=labels).astype(object)
    return v


# -----------------------------------------------------------------------------
# 1. Sutun profili
# -----------------------------------------------------------------------------
def preprocessing_fate(col: str, D: dict) -> str:
    rep = D["data"].report
    dropped = rep["dropped_columns"]
    final = D["data"].df
    if col == TARGET:
        return ("Hedefe çevrildi: Fatal + Serious → <b>Serious</b>, Slight → <b>Slight</b> (ikili hedef). "
                "Üç sınıflı hali <code>severity_original</code> olarak saklanıyor (Fatal kuralları için).")
    if col in dropped:
        why = dropped[col]
        if why == "casualty column":
            return ("<b>Çıkarıldı</b>: kazazede sütunu. Kazanın koşulunu değil, yaralanan tek bir kişiyi anlatıyor; "
                    "kayıtların büyük kısmında 'na'.")
        if why == "outcome-like column":
            return ("<b>Çıkarıldı</b>: sonuç bilgisi. Yaralı sayısı kaza olduktan sonra belli oluyor ve şiddetin bir "
                    "parçası; özellik olarak girerse sonucu sonuçla açıklamış oluruz. Ama kaza anahtarında kullanılıyor.")
        return f"<b>Çıkarıldı</b>: eksik oranı eşiğin üstünde ({esc(why)})."
    parts = []
    if col == "Time":
        parts.append("Saat dört gün dilimine çevrildi: <code>Time_period</code> (Gece 00–06, Sabah 06–12, "
                     "Öğleden sonra 12–18, Akşam 18–24).")
        col_f = "Time_period"
    else:
        col_f = col
    if col in C.PREPROCESSING["numeric_bins"]:
        parts.append("Sayı kategoriye çevrildi: 1 / 2 / 3 / 4+.")
    if D["hidden"].get(col):
        parts.append(f"{n_(D['hidden'][col])} gizli eksik ('Unknown', 'na' vb.) eksik sayıldı.")
    vc = final[col_f].value_counts()
    if "Missing" in vc.index:
        parts.append(f"Eksikler ayrı bir <code>Missing</code> kategorisi oldu ({n_(vc['Missing'])} satır).")
    rare = rep["rare_categories_grouped"].get(col_f, {})
    if rare:
        parts.append(f"20 satırdan az görülen {len(rare)} değer <code>Rare</code> altında birleşti: "
                     + ", ".join(f"{esc(k)} ({v})" for k, v in rare.items()) + ".")
    used = col_f in D["feats_assoc"]
    parts.append(f"Sonuç: {vc.drop(['Missing', 'Rare'], errors='ignore').size} kategori. "
                 + ("Association kurallarında kullanılıyor." if used else "Association kurallarında kullanılmıyor."))
    return " ".join(parts)


def column_profiles(D: dict):
    light, ser = D["light"], D["serious"]
    base = float(ser.mean())
    view = analysis_view(light)
    summ, values = [], []
    for col in light.columns:
        s = light[col]
        n = len(s)
        miss = int(s.isna().sum())
        rec = {"column": col, "name_tr": TR[col][0], "level": LEVEL.get(col, ""), "n_rows": n,
               "n_distinct": int(s.nunique()), "missing_blank": D["nan_raw"][col],
               "missing_hidden": D["hidden"][col] if col != TARGET else 0, "missing_total": miss,
               "missing_share": miss / n}
        if col != TARGET:
            v, p, _ = cramers_v_bc(view[col], pd.Series(ser, index=view.index))
            rec.update({"cramers_v_target": v, "p_target": p})
        if pd.api.types.is_numeric_dtype(s):
            rec.update({"min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()),
                        "median": float(s.median())})
        if col == "Time":
            h = hour_of(s)
            rec.update({"min": f"{int(h.min()):02d}:00", "max": f"{int(h.max()):02d}:59",
                        "n_distinct_hours": int(h.nunique()),
                        "share_minute_multiple_of_5": float((pd.to_datetime(s, format='%H:%M:%S').dt.minute % 5 == 0).mean())})
        summ.append(rec)
        key = hour_of(s).map(lambda x: f"{int(x):02d}") if col == "Time" else s.fillna(MISSING).astype(str)
        g = pd.DataFrame({"value": key, "serious": ser}).groupby("value")["serious"].agg(["size", "mean"])
        if col == TARGET:
            g["mean"] = np.nan
        order = g.index.tolist() if col in ("Time", "Number_of_vehicles_involved", "Number_of_casualties") \
            else g.sort_values("size", ascending=False).index.tolist()
        if MISSING in order:
            order = [o for o in order if o != MISSING] + [MISSING]
        for val in order:
            values.append({"column": col, "value": val, "n": int(g.loc[val, "size"]), "share": g.loc[val, "size"] / n,
                           "serious_rate": float(g.loc[val, "mean"]), "is_hidden_missing_token": False})
    S = pd.DataFrame(summ)
    V = pd.DataFrame(values)
    return S, V, base


# -----------------------------------------------------------------------------
# 2. Iliskiler
# -----------------------------------------------------------------------------
def associations(D: dict):
    view = analysis_view(D["light"])
    cols = list(view.columns)
    M = pd.DataFrame(np.nan, index=cols, columns=cols)
    pairs = []
    for i, a in enumerate(cols):
        M.loc[a, a] = 1.0
        for b in cols[i + 1:]:
            v, p, n = cramers_v_bc(view[a], view[b])
            M.loc[a, b] = M.loc[b, a] = v
            pairs.append({"a": a, "b": b, "cramers_v": v, "p_value": p, "n_rows_used": n})
    P = pd.DataFrame(pairs).sort_values("cramers_v", ascending=False).reset_index(drop=True)
    return M, P


# -----------------------------------------------------------------------------
# 3. Kaza yapisi
# -----------------------------------------------------------------------------
def accident_structure(D: dict) -> dict:
    clean, g, ser = D["clean"], D["groups"], D["serious"]
    df = clean.assign(_g=g)
    G = int(g.max() + 1)
    first = df.groupby("_g").first()
    size = df.groupby("_g").size()
    nv, nc = first["Number_of_vehicles_involved"], first["Number_of_casualties"]
    same = g[1:] == g[:-1]
    sev = clean[TARGET].to_numpy()
    agree = sev[1:] == sev[:-1]
    keystr = first[ACCIDENT_KEY].astype(str).agg("|".join, axis=1)
    acc_serious = pd.Series(ser).groupby(g).any()
    mixed = pd.Series(sev).groupby(g).nunique() > 1
    row_base = float(ser.mean())
    by_nv = pd.DataFrame({"nv": nv.clip(upper=4).map(lambda x: "4+" if x >= 4 else str(x)), "rows": size,
                          "serious": acc_serious.to_numpy()})
    tab_nv = by_nv.groupby("nv").agg(accidents=("rows", "size"), rows=("rows", "sum"), serious_rate=("serious", "mean"))
    tab_nv["rows_per_accident"] = tab_nv["rows"] / tab_nv["accidents"]
    size_counts = size.clip(upper=6).map(lambda x: "6+" if x >= 6 else str(x)).value_counts().sort_index()
    rows_vs_nv = pd.crosstab(nv.clip(upper=4).map(lambda x: "4+" if x >= 4 else str(x)),
                             size.clip(upper=5).map(lambda x: "5+" if x >= 5 else str(x)))
    return {
        "n_rows": int(len(clean)), "n_accidents": G, "rows_per_accident": float(len(clean) / G),
        "single_row_accidents": int((size == 1).sum()), "multi_row_accidents": int((size > 1).sum()),
        "max_rows": int(size.max()),
        "size_counts": {k: int(v) for k, v in size_counts.items()},
        "adjacent_same_pairs": int(same.sum()), "adjacent_diff_pairs": int((~same).sum()),
        "severity_agree_same": float(agree[same].mean()), "severity_agree_diff": float(agree[~same].mean()),
        "distinct_keys": int(keystr.nunique()), "keys_shared_by_several_accidents": int((keystr.value_counts() > 1).sum()),
        "accidents_with_shared_key": int(keystr.map(keystr.value_counts()).gt(1).sum()),
        "rows_equal_nv": int((size == nv).sum()), "rows_more_than_nv": int((size > nv).sum()),
        "rows_less_than_nv": int((size < nv).sum()), "rows_equal_nv_or_nc": int(((size == nv) | (size == nc)).sum()),
        "mixed_label_accidents": int(mixed.sum()),
        "row_serious_rate": row_base, "accident_serious_rate": float(acc_serious.mean()),
        "tab_nv": tab_nv, "rows_vs_nv": rows_vs_nv,
    }


def within_accident_variation(D: dict) -> pd.DataFrame:
    """Birden fazla satirli kazalarda bir sutunun satirlar arasinda degisme orani; satirlar rastgele olsaydi beklenen."""
    light, g = D["light"], D["groups"]
    sizes = np.bincount(g)
    multi = sizes > 1
    rows = []
    for c in light.columns:
        v = light[c].fillna(MISSING).astype(str)
        varies = v.groupby(g).nunique().to_numpy() > 1
        p = v.value_counts(normalize=True).to_numpy()
        expected = 1 - np.mean([np.sum(p ** m) for m in sizes[multi]])
        rows.append({"column": c, "name_tr": TR[c][0], "level": LEVEL.get(c, ""),
                     "share_varying": float(varies[multi].mean()), "expected_if_random": float(expected)})
    W = pd.DataFrame(rows)
    W["ratio_to_random"] = W["share_varying"] / W["expected_if_random"]
    return W.sort_values("ratio_to_random", ascending=False).reset_index(drop=True)


# -----------------------------------------------------------------------------
# 4. Celiskiler
# -----------------------------------------------------------------------------
def conflicts(D: dict, A: dict) -> dict:
    c, g = D["clean"], D["groups"]
    nv = c["Number_of_vehicles_involved"]
    vwv = c["Type_of_collision"] == "Vehicle with vehicle collision"
    h = hour_of(c["Time"])
    dark = c["Light_conditions"].str.startswith("Darkness")
    age, exp, sex = c["Age_band_of_driver"], c["Driving_experience"], c["Sex_of_driver"]
    age_known = ~age.isin(HIDDEN) & age.notna()
    exp_known = ~exp.isin(HIDDEN) & exp.notna() & (exp != "No Licence")
    ped_mv = c["Pedestrian_movement"]
    not_ped = ped_mv == "Not a Pedestrian"
    ped_coll = c["Type_of_collision"] == "Collision with pedestrians"
    ped_known = ~ped_mv.isin(HIDDEN)
    cas_na = c["Casualty_class"] == "na"
    cas_cols = ["Casualty_class", "Sex_of_casualty", "Age_band_of_casualty", "Casualty_severity"]
    sev = c[TARGET]
    weather, surf = c["Weather_conditions"], c["Road_surface_conditions"]
    u18 = age == "Under 18"
    long_exp = exp.isin(["5-10yr", "Above 10yr"])
    f = {
        "single_vehicle_rows": int((nv == 1).sum()),
        "single_vehicle_rows_vwv": int(((nv == 1) & vwv).sum()),
        "vwv_share_single": float(vwv[nv == 1].mean()), "vwv_share_multi": float(vwv[nv > 1].mean()),
        "daylight_rows_00_05": int(((c["Light_conditions"] == "Daylight") & (h < 5)).sum()),
        "rows_00_05": int((h < 5).sum()),
        "dark_rows_09_16": int((dark & (h >= 9) & (h < 16)).sum()), "rows_09_16": int(((h >= 9) & (h < 16)).sum()),
        "ped_collision_rows": int(ped_coll.sum()),
        "ped_collision_not_a_pedestrian": int((ped_coll & not_ped).sum()),
        "pedestrian_movement_rows": int((~not_ped & ped_known).sum()),
        "pedestrian_movement_vwv": int((~not_ped & ped_known & vwv).sum()),
        "under18_known": int((u18 & exp_known).sum()), "under18_5plus": int((u18 & exp_known & long_exp).sum()),
        "all_5plus_share": float(long_exp[age_known & exp_known].mean()),
        "under18_5plus_share": float(long_exp[u18 & exp_known].mean()),
        "age_exp_v": cramers_v_bc(age.where(age_known), exp.where(exp_known))[0],
        "female_rows": int((sex == "Female").sum()), "male_rows": int((sex == "Male").sum()),
        "age_missing_female": float((~age_known)[sex == "Female"].mean()),
        "age_missing_male": float((~age_known)[sex == "Male"].mean()),
        "casualty_na_rows": int(cas_na.sum()),
        "casualty_na_all_four": bool((c.loc[cas_na, cas_cols] == "na").all().all()),
        "casualty_sev1_slight": int(((c["Casualty_severity"] == "1") & (sev == "Slight Injury")).sum()),
        "casualty_sev1_rows": int((c["Casualty_severity"] == "1").sum()),
        "casualty_sev3_fatal": int(((c["Casualty_severity"] == "3") & (sev == "Fatal injury")).sum()),
        "fatal_rows": int((sev == "Fatal injury").sum()),
        "normal_weather_wet": int(((weather == "Normal") & (surf == "Wet or damp")).sum()),
        "rain_dry": int((weather.isin(["Raining", "Raining and Windy"]) & (surf == "Dry")).sum()),
        "rain_rows": int(weather.isin(["Raining", "Raining and Windy"]).sum()),
        "snow_weather_not_snow_surface": int(((weather == "Snow") & (surf != "Snow")).sum()),
        "snow_weather_rows": int((weather == "Snow").sum()),
        "defect_codes": {k: int(v) for k, v in c["Defect_of_vehicle"].value_counts().items() if k in ("5", "7")},
        "casualty_age_5": int((c["Age_band_of_casualty"] == "5").sum()),
    }
    # tek aracli KAZA ama birden fazla satir
    first_nv = c.groupby(g)["Number_of_vehicles_involved"].first()
    size = pd.Series(g).value_counts().sort_index()
    f["single_vehicle_accidents"] = int((first_nv == 1).sum())
    f["single_vehicle_accidents_multi_row"] = int(((first_nv == 1) & (size.to_numpy() > 1)).sum())
    f["light_by_hour"] = pd.crosstab(h, c["Light_conditions"].str.startswith("Darkness").map(
        {True: "Karanlık (3 tür)", False: "Gün ışığı"}))
    f["ped_cross"] = pd.crosstab(np.where(not_ped, "Not a Pedestrian (yaya yok)",
                                          np.where(ped_known, "Yaya hareketi var", "Unknown or other")),
                                 c["Type_of_collision"].fillna(MISSING))
    f["casualty_vs_severity"] = pd.crosstab(c["Casualty_severity"], sev)
    return f


# -----------------------------------------------------------------------------
# HTML yardimcilari
# -----------------------------------------------------------------------------
EXTRA_CSS = """
.bar{position:relative;height:10px;background:var(--code);border-radius:5px;min-width:90px}
.bar>span{position:absolute;left:0;top:0;bottom:0;border-radius:5px;background:var(--accent)}
.bar.w>span{background:var(--warm)}
.rate{white-space:nowrap}
td.hm{text-align:center;padding:2px 0;font-size:11px;min-width:26px;color:var(--text)}
th.rot{writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap;font-size:11px;padding:4px 2px;
text-align:left;position:static}
th.rowh{white-space:nowrap;font-size:12px;position:static}
.hmwrap table{width:auto}
.hmwrap td,.hmwrap th{border-bottom:1px solid var(--border)}
.colcard h3{margin:0 0 4px}
.colcard .meta{color:var(--muted);font-size:14px;margin-bottom:8px}
.chip{display:inline-block;font-size:12px;padding:1px 8px;border-radius:999px;background:var(--code);
color:var(--muted);margin-right:4px}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:8px 0 10px}
.kv div{background:var(--bg);border-radius:8px;padding:6px 10px;font-size:14px}
.kv b{display:block;font-size:18px;font-variant-numeric:tabular-nums}
.small{font-size:13px;color:var(--muted)}
.legend-sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:4px}
"""


def bar(share: float, cls: str = "") -> str:
    w = max(0.0, min(1.0, float(share))) * 100
    return f"<div class='bar {cls}' title='{num(w, 1)}%'><span style='width:{w:.1f}%'></span></div>"


def rate_cell(rate: float, n: int, base: float) -> str:
    if pd.isna(rate):
        return "–"
    txt = pct(rate, 1)
    if n < MIN_N_RATE:
        return f"<span class='small' title='{n} satır: oran güvenilir değil'>{txt}*</span>"
    if rate >= base * 1.5:
        return f"<span class='rate'><b>{txt}</b> <span class='badge b-warn'>yüksek</span></span>"
    if rate <= base * 0.6:
        return f"<span class='rate'>{txt} <span class='badge b-good'>düşük</span></span>"
    return txt


def hm_color(v: float) -> str:
    if pd.isna(v):
        return "transparent"
    a = min(1.0, max(0.0, v / 0.6))
    return f"rgba(29,103,196,{0.08 + 0.82 * a:.2f})" if v >= 0.02 else "transparent"


# -----------------------------------------------------------------------------
# HTML
# -----------------------------------------------------------------------------
def build_html(D, S, V, base, M, P, A, W, F) -> str:
    info = D["info"]
    S_ = S.set_index("column")
    clean = D["clean"]
    rep = D["data"].report
    n_rows, n_acc = A["n_rows"], A["n_accidents"]
    sev_counts = clean[TARGET].value_counts()
    feat_cols = [c for c in clean.columns if c != TARGET]
    miss_cols = S[(S.column != TARGET) & (S.missing_total > 0)].sort_values("missing_share", ascending=False)
    hid_cols = [c for c, k in D["hidden"].items() if k and c != TARGET]

    split_gap = json.loads((ROOT / "outputs" / "ece_shared_split_v2" / "split_checks.json").read_text(encoding="utf-8"))["max_serious_rate_gap"]
    # --- iddialar ---------------------------------------------------------------
    assert_claims(info["n_rows_total"] == 12316 and len(clean.columns) == 32, "ham dosya 12.316 x 32")
    assert_claims(n_rows == info["n_development"] and n_acc == info["n_accidents_development"], "dev boyutu")
    assert_claims(A["severity_agree_same"] > 0.99 and A["severity_agree_diff"] < 0.8, "siddet uyumu")
    assert_claims(F["vwv_share_single"] > 0.6, "tek arac VwV")
    assert_claims(F["casualty_na_all_four"], "kazazede na hep birlikte")
    top_pair = P.iloc[0]
    tgt_rank = S[S.column != TARGET].sort_values("cramers_v_target", ascending=False).reset_index(drop=True)
    var_rank = W[W.column != TARGET]
    accident_like = var_rank[var_rank.level == "kaza (olmalı)"]
    assert_claims((accident_like.set_index("column").loc[["Area_accident_occured", "Lanes_or_Medians",
                                                          "Type_of_collision"], "ratio_to_random"] > 0.6).all(),
                  "bolge / serit / carpisma neredeyse rastgele degisiyor")
    al = accident_like.set_index("column")
    assert_claims(al.loc["Types_of_Junction", "share_varying"] < 0.05, "kavsak sabit")
    assert_claims((al.drop("Types_of_Junction").ratio_to_random > 0.8).all(), "kavsak disindaki kaza sutunlari rastgele gibi")
    pv_ = P.set_index(["a", "b"]).cramers_v
    def pair(a, b):
        return float(pv_.get((a, b), pv_.get((b, a))))
    assert_claims(pair("Type_of_collision", "Pedestrian_movement") < 0.05 and pair("Type_of_collision", "Number_of_vehicles_involved") < 0.05
                  and pair("Casualty_class", "Work_of_casuality") < 0.05, "carpisma / yaya / arac sayisi / is iliskisiz")
    assert_claims(abs(F["vwv_share_single"] - F["vwv_share_multi"]) < 0.05, "VwV payi arac sayisindan bagimsiz")
    assert_claims(abs(F["under18_5plus_share"] - F["all_5plus_share"]) < 0.05 and F["age_exp_v"] < 0.05, "yas-deneyim bagimsiz")
    assert_claims(P.iloc[0].a in ("Road_surface_conditions", "Weather_conditions") and P.iloc[1:4].a.isin(["Casualty_class", "Time"]).all(),
                  "en guclu ciftler")
    nc_v = S_.loc["Number_of_casualties", "cramers_v_target"]
    assert_claims(tgt_rank.iloc[0].column == "Number_of_vehicles_involved" and nc_v < 0.05, "hedefle iliski sirasi")

    toc = [("genel", "Genel bakış: veri ne, bir satır ne?"), ("hedef", "Hedef: kaza şiddeti"),
           ("eksik", "Eksik değerler"), ("sutunlar", "Sütun sütun bütün özellikler"),
           ("iliski", "Özellikler arası ilişki (Cramér's V)"), ("hedefle", "Hangi özellik şiddetle ilişkili?"),
           ("kaza", "Kaza bazlıya çevirme"), ("celiski", "Veri çelişkileri ve tuhaflıklar"),
           ("onisleme", "Ön işleme özeti: hangi sütun nereye gitti"), ("dosyalar", "Dosyalar")]
    h = []
    h.append(f"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Veri setini tanıyalım: Road Traffic Accident (RTA) veri seti</title>
<style>{CSS}{EXTRA_CSS}</style></head><body><main>
<header class="hero"><p class="eyebrow">DS518 · Hüseyin · veri seti rehberi</p>
<h1>Veri setini tanıyalım</h1>
<p class="lead">Ham veri sütun sütun, sütunlar arası ilişkiler, satırlardan kazalara geçiş ve verideki çelişkiler.
Bütün rakamlar <b>development</b> satırlarından ({n_(n_rows)} satır, {n_(n_acc)} kaza) hesaplandı;
holdout ({n_(info['n_holdout_not_used'])} satır) bu sayfada kullanılmadı.</p></header>
<nav class="toc"><b>İçindekiler</b><ol>{''.join(f"<li><a href='#{a}'>{t}</a></li>" for a, t in toc)}</ol></nav>
""")

    # --- 1. genel ---------------------------------------------------------------
    h.append(f"""<h2 id="genel">1. Genel bakış: veri ne, bir satır ne?</h2>
<p>Veri, Etiyopya'nın başkenti Addis Ababa'daki trafik kazalarının polis kayıtlarından derlenmiş
<b>RTA Dataset</b> (Mendeley Data). Ham dosya <code>data/RTA Dataset.csv</code>: <b>{n_(info['n_rows_total'])} satır ×
32 sütun</b>. 31 sütun açıklayıcı, 1 sütun (<code>{TARGET}</code>) hedef.</p>
<div class="stats">
<div class="stat"><div class="v">{n_(info['n_rows_total'])}</div><div class="l">ham dosyadaki satır</div></div>
<div class="stat"><div class="v">{n_(n_rows)}</div><div class="l">development satırı (bu sayfa)</div></div>
<div class="stat"><div class="v">{n_(n_acc)}</div><div class="l">development kazası</div></div>
<div class="stat"><div class="v">{num(A['rows_per_accident'], 2)}</div><div class="l">kaza başına ortalama satır</div></div>
</div>
<div class="callout info"><h3>Bir satır neyi anlatıyor?</h3>
<p>Bir satır <b>bir kaza değil</b>. Bir kazaya karışan <b>bir araç ve onun sürücüsü</b> (ve varsa bir kazazede) bir
satır. İki araçlı bir kaza veride genellikle iki satır. Bu yüzden sütunlar üç farklı düzeyde bilgi taşıyor:</p>
<ul><li><b>Kaza düzeyi</b>: saat, gün, ışık, hava, yol yüzeyi, araç sayısı, yaralı sayısı, şiddet. Aynı kazanın bütün
satırlarında aynı olmalı.</li>
<li><b>Araç / sürücü düzeyi</b>: sürücünün yaşı, cinsiyeti, deneyimi, araç türü, aracın hareketi. Her satırda farklı olabilir.</li>
<li><b>Kazazede düzeyi</b>: yaralanan kişinin sınıfı, cinsiyeti, yaşı. Satırların yaklaşık üçte birinde boş ('na').</li></ul>
<p>Veride kaza numarası yok. Hangi satırların aynı kazaya ait olduğunu biz çıkardık (<a href="#kaza">bölüm 7</a>).</p></div>
<div class="callout warn"><h3>Neden sadece development?</h3>
<p>Veri ikiye bölündü: <b>development</b> (%80, keşif ve model seçimi için) ve <b>holdout</b> (%20, en sonda bir kez
açılacak). Holdout'u keşifte görmek, sonraki kararları dolaylı olarak ona göre vermek demek. Bu sayfadaki dağılımlar
development'a ait. Bölme, Serious oranını her parçada koruyacak şekilde yapıldı (her parçanın oranı genel orandan en fazla
{num(split_gap * 100, 2)} puan sapıyor); yani holdout'un genel tablosu da büyük ölçüde aynı.</p></div>
""")

    # --- 2. hedef --------------------------------------------------------------
    tgt_rows = [[esc(k), n_(sev_counts[k]), pct(sev_counts[k] / n_rows, 1), bar(sev_counts[k] / n_rows)]
                for k in ["Slight Injury", "Serious Injury", "Fatal injury"]]
    h.append(f"""<h2 id="hedef">2. Hedef: kaza şiddeti</h2>
<p><code>{TARGET}</code> üç değer alıyor. Satırların büyük çoğunluğu hafif yaralanmalı kazalar; ölümlü kazalar çok nadir.</p>
{table(["Değer", "Satır", "Pay", ""], tgt_rows, num_cols=(1, 2))}
<p>Projede <b>ikili hedef</b> kullanıyoruz: <b>Serious</b> = ciddi + ölümlü (Fatal + Serious), <b>Slight</b> = hafif.
Development satırlarının <b>{pct(base, 1)}</b> kadarı Serious. Kaza olarak sayınca bu oran <b>{pct(A['accident_serious_rate'], 1)}</b>
(bir kazada en az bir satır Serious ise kaza Serious; bkz. <a href="#kaza">bölüm 7</a>). Bu sayfadaki "Serious oranı"
sütunları satır bazlıdır ve {pct(base, 1)} taban oranıyla karşılaştırılmalı.</p>
""")

    # --- 3. eksik --------------------------------------------------------------
    mrows = []
    for _, r in miss_cols.iterrows():
        tok = [t for t in HIDDEN if (clean[r.column] == t).any()]
        mrows.append([f"{esc(r.name_tr)}<span class='raw'>{esc(r.column)}</span>", n_(r.missing_blank),
                      n_(r.missing_hidden) + (f" <span class='small'>({', '.join(esc(t) for t in tok)})</span>" if tok else ""),
                      pct(r.missing_share, 1), bar(r.missing_share, "w")])
    dropped_hi = [c for c, why in rep["dropped_columns"].items() if why.startswith("missing")]
    h.append(f"""<h2 id="eksik">3. Eksik değerler</h2>
<p>Veride eksikler iki şekilde var:</p>
<ul><li><b>Boş hücre</b>: CSV'de değer yok.</li>
<li><b>Gizli eksik</b>: hücre dolu ama değer "bilinmiyor" demek: {', '.join(f'<code>{esc(t)}</code>' for t in HIDDEN)}.
Bunları da eksik sayıyoruz. {len(hid_cols)} sütunda gizli eksik var.</li></ul>
<p><code>Other</code> / <code>other</code> değerleri eksik sayılmadı (gerçek bir kategori olabilir); bu bir tercih ve
sütun kartlarında ayrıca görünüyor.</p>
{table(["Sütun", "Boş hücre", "Gizli eksik", "Toplam eksik", ""], mrows, num_cols=(1, 2, 3))}
<p>Ön işlemede eksik oranı <b>%40'ın üstünde</b> olan sütunlar atılıyor: {', '.join(f'<code>{c}</code>' for c in dropped_hi)}.
Diğerlerinde eksikler ayrı bir <code>Missing</code> kategorisi oluyor; satır silinmiyor. Association kurallarında
<code>Missing</code> ve <code>Rare</code> değerleri koşul olarak kullanılmıyor (bir kural "yaş bilinmiyorsa" dememeli).</p>
<p class="small">Kazazede sütunlarındaki {n_(F['casualty_na_rows'])} 'na' satırının hepsinde dört kazazede sütunu
(<code>Casualty_class</code>, <code>Sex_of_casualty</code>, <code>Age_band_of_casualty</code>, <code>Casualty_severity</code>)
birlikte 'na'. Yani bu satırlar için kazazede kaydı hiç girilmemiş.</p>
""")

    # --- 4. sutunlar ------------------------------------------------------------
    h.append(f"""<h2 id="sutunlar">4. Sütun sütun bütün özellikler</h2>
<p>Her kartta: sütunun anlamı, kaç farklı değer aldığı (eksik hariç), eksik sayısı, her değerin satır sayısı ve
payı, ve o değeri taşıyan satırların <b>Serious oranı</b>. Taban oran {pct(base, 1)}. Oranı tabanın 1,5 katından
yüksek olanlar <span class="badge b-warn">yüksek</span>, 0,6 katından düşük olanlar <span class="badge b-good">düşük</span>
işaretli. {MIN_N_RATE} satırdan az değerlerin oranı * ile gösteriliyor (güvenilir değil). Kartın altında ön işlemenin
bu sütuna ne yaptığı yazıyor.</p>
<p class="small">Hedefle ilişki: yanlılığı düzeltilmiş Cramér's V (0 = ilişki yok, 1 = tam ilişki). Satırlar aynı
kazadan gelebildiği için p-değerleri olduğundan küçük; V'nin büyüklüğüne bakın.</p>
""")
    for gname, cols in GROUPS.items():
        h.append(f"<h3>{esc(gname)}</h3>")
        for col in cols:
            r = S_.loc[col]
            vals = V[V.column == col]
            kv = [f"<div><b>{n_(r.n_distinct)}</b>farklı değer</div>",
                  f"<div><b>{n_(r.missing_total)}</b>eksik ({pct(r.missing_share, 1)})</div>"]
            if col == "Time":
                kv.append(f"<div><b>{r['min']}–{r['max']}</b>aralık ({n_(r.n_distinct)} farklı saat:dakika)</div>")
                kv.append(f"<div><b>{pct(r.share_minute_multiple_of_5, 0)}</b>dakikası 5'in katı</div>")
            elif col in ("Number_of_vehicles_involved", "Number_of_casualties"):
                kv.append(f"<div><b>{int(r['min'])}–{int(r['max'])}</b>aralık</div>")
                kv.append(f"<div><b>{num(r['mean'], 2)}</b>ortalama (medyan {int(r['median'])})</div>")
            if col != TARGET:
                kv.append(f"<div><b>{num(r.cramers_v_target, 3)}</b>hedefle Cramér's V ({strength_tr(r.cramers_v_target)})</div>")
            if col == "Time":
                head = ["Saat", "Satır", "Pay", "", "Serious oranı"]
            else:
                head = ["Değer", "Satır", "Pay", "", "Serious oranı"]
            rows = []
            for _, v in vals.iterrows():
                label = f"{v.value}:00–{v.value}:59" if col == "Time" else v.value
                hid = col != TARGET and v.value in HIDDEN
                lab = (f"<i>{esc(label)}</i> <span class='badge b-muted'>gizli eksik</span>" if hid
                       else f"<i>{esc(label)}</i>" if v.value == MISSING else esc(label))
                rows.append([lab, n_(v.n), pct(v.share, 1), bar(v.share), rate_cell(v.serious_rate, v.n, base)])
            if col == TARGET:
                head, rows = head[:4], [x[:4] for x in rows]
            notable = ""
            ok = vals[(vals.n >= 50) & (vals.value != MISSING) & ~vals.value.isin(HIDDEN)]
            if col not in (TARGET,) and len(ok) >= 2:
                hi, lo = ok.loc[ok.serious_rate.idxmax()], ok.loc[ok.serious_rate.idxmin()]
                notable = (f"<p class='small'>En az 50 satırlı değerler arasında en yüksek Serious oranı: "
                           f"<b>{esc(hi.value if col != 'Time' else hi.value + ':00')}</b> ({pct(hi.serious_rate, 1)}, {n_(hi.n)} satır); en düşük: "
                           f"<b>{esc(lo.value if col != 'Time' else lo.value + ':00')}</b> ({pct(lo.serious_rate, 1)}, {n_(lo.n)} satır).</p>")
            body = table(head, rows, num_cols=(1, 2))
            many = len(vals) > 12
            h.append(f"""<div class="card colcard" id="col-{col}"><h3>{esc(TR[col][0])} <code>{esc(col)}</code></h3>
<div class="meta"><span class="chip">{esc(LEVEL.get(col, ''))}</span>{esc(TR[col][1])}</div>
<div class="kv">{''.join(kv)}</div>{notable}
{f"<details><summary>{len(vals)} değerin tablosu</summary>{body}</details>" if many else body}
<p class="small"><b>Ön işlemede:</b> {preprocessing_fate(col, D)}</p></div>""")

    # --- 5. iliski -------------------------------------------------------------
    cols = list(M.columns)
    short = {c: TR[c][0] for c in cols}
    short["Time"] = "Gün dilimi"
    head = "<tr><th class='rowh'></th>" + "".join(f"<th class='rot' title='{esc(c)}'>{esc(short[c])}</th>" for c in cols) + "</tr>"
    body = ""
    for a in cols:
        body += f"<tr><th class='rowh' title='{esc(a)}'>{esc(short[a])}</th>"
        for b in cols:
            v = M.loc[a, b]
            if a == b:
                body += "<td class='hm' style='background:var(--code)'>·</td>"
            else:
                txt = "" if pd.isna(v) or v < 0.05 else f"{v * 100:.0f}"
                body += (f"<td class='hm' style='background:{hm_color(v)}' title='{esc(short[a])} × {esc(short[b])}: "
                         f"V = {num(v, 3) if pd.notna(v) else '–'}'>{txt}</td>")
        body += "</tr>"
    top = P.head(30)
    prow = [[f"{esc(short[r.a])}<span class='raw'>{esc(r.a)}</span>", f"{esc(short[r.b])}<span class='raw'>{esc(r.b)}</span>",
             num(r.cramers_v, 3), strength_tr(r.cramers_v), n_(r.n_rows_used)] for _, r in top.iterrows()]
    per_feat = []
    for c in cols:
        if c in ("Casualty_class", "Sex_of_casualty", "Age_band_of_casualty", "Casualty_severity", "Work_of_casuality",
                 "Fitness_of_casuality"):
            pass
        s = M[c].drop(c).sort_values(ascending=False)
        per_feat.append([f"{esc(short[c])}<span class='raw'>{esc(c)}</span>",
                         f"{esc(short[s.index[0]])} ({num(s.iloc[0], 2)})", f"{esc(short[s.index[1]])} ({num(s.iloc[1], 2)})",
                         f"{esc(short[s.index[2]])} ({num(s.iloc[2], 2)})"])
    strong = int((P.cramers_v >= 0.3).sum())
    medium = int(((P.cramers_v >= 0.15) & (P.cramers_v < 0.3)).sum())
    weak = int((P.cramers_v < 0.15).sum())
    h.append(f"""<h2 id="iliski">5. Özellikler arası ilişki (Cramér's V)</h2>
<p>Bütün sütunlar kategorik olduğu için Pearson korelasyonu yerine <b>Cramér's V</b> kullanıyoruz: iki kategorik
sütunun birlikte değişme gücü. <b>0</b> = bağımsız, <b>1</b> = biri diğerini tamamen belirliyor. Yön yok (pozitif / negatif
değil). Kaba yorum: 0,05 altı yok denecek kadar, 0,05–0,15 zayıf, 0,15–0,30 orta, 0,30 üstü güçlü.</p>
<ul class="small"><li>Çok değerli sütunlarda sıradan V şans eseri büyük çıkar; burada bu yanlılık düzeltildi (Bergsma).</li>
<li>Saat yerine gün dilimi, araç ve yaralı sayısı için 1 / 2 / 3 / 4+ kullanıldı (ön işlemedeki gibi).</li>
<li>Bir çift için, iki sütundan birinde eksik olan satırlar dışarıda kaldı. Hedef bu matriste yok (bkz. bölüm 6).</li></ul>
<div class="stats">
<div class="stat"><div class="v">{len(P)}</div><div class="l">sütun çifti</div></div>
<div class="stat"><div class="v">{strong}</div><div class="l">güçlü ilişki (V ≥ 0,30)</div></div>
<div class="stat"><div class="v">{medium}</div><div class="l">orta (0,15–0,30)</div></div>
<div class="stat"><div class="v">{weak}</div><div class="l">zayıf ya da yok (&lt; 0,15)</div></div></div>
<p>Matriste hücredeki sayı V × 100 (ör. 42 = 0,42). 0,05 altı boş bırakıldı. Koyu mavi = güçlü ilişki. Hücrenin üstüne
gelince tam değer görünür.</p>
<div class="tbl hmwrap"><table><thead>{head}</thead><tbody>{body}</tbody></table></div>
<h3>En güçlü 30 çift</h3>
{table(["Sütun A", "Sütun B", "V", "Güç", "Kullanılan satır"], prow, num_cols=(2, 4))}
<div class="callout info"><h3>Nasıl okunmalı?</h3><ul>
<li><b>Beklenen ilişkiler güçlü çıkıyor</b>: hava × yol yüzeyi (V = {num(pair('Road_surface_conditions', 'Weather_conditions'), 2)};
yağmur → ıslak yol), gün dilimi × ışık ({num(pair('Time', 'Light_conditions'), 2)}; gece → karanlık), kazazede sınıfı × yaya hareketi
({num(pair('Casualty_class', 'Pedestrian_movement'), 2)}; kazazede yayaysa yaya hareketi dolu).</li>
<li><b>Beklenen ama çıkmayan ilişkiler</b> veri kalitesi sorununa işaret ediyor: çarpışma türü × yaya hareketi
({num(pair('Type_of_collision', 'Pedestrian_movement'), 3)}), çarpışma türü × araç sayısı ({num(pair('Type_of_collision', 'Number_of_vehicles_involved'), 3)}),
sürücü yaşı × deneyim ({num(pair('Age_band_of_driver', 'Driving_experience'), 3)}), kazazede sınıfı × kazazedenin işi
({num(pair('Casualty_class', 'Work_of_casuality'), 3)}). Bunların hepsi gerçekte güçlü ilişkili olmalıydı; burada neredeyse bağımsızlar (bölüm 8).</li>
<li><b>Araç yaşı</b> (<code>Service_year_of_vehicle</code>) birçok yol sütunuyla orta düzeyde ilişkili görünüyor ama satırlarının yarısından fazlası
eksik; bu ilişkiler eksiklerin nerede toplandığını yansıtıyor olabilir. Bu sütun zaten çıkarılıyor.</li>
<li>Güçlü ilişkili iki sütun bir kuralda birlikte geçerse, kural aslında aynı şeyi iki kez söylüyor olabilir.
Association kurallarındaki "productive" testi bu tür fazlalıkları eliyor.</li></ul></div>
<details><summary>Her sütunun en çok ilişkili olduğu üç sütun</summary>
{table(["Sütun", "1.", "2.", "3."], per_feat)}</details>
""")

    # --- 6. hedefle ------------------------------------------------------------
    trow = [[str(i + 1), f"{esc(r.name_tr)}<span class='raw'>{esc(r.column)}</span>", num(r.cramers_v_target, 3),
             strength_tr(r.cramers_v_target), ("&lt; 0,001" if r.p_target < 0.001 else num(r.p_target, 3)), esc(r.level),
             "evet" if (r.column if r.column != "Time" else "Time_period") in D["feats_assoc"] else "hayır"]
            for i, r in tgt_rank.iterrows()]
    h.append(f"""<h2 id="hedefle">6. Hangi özellik şiddetle ilişkili?</h2>
<p>Her sütunun ikili hedefle (Serious / Slight) Cramér's V değeri, büyükten küçüğe. Hepsi <b>zayıf</b>: en güçlüsü
<b>{esc(tgt_rank.iloc[0].name_tr)}</b> (V = {num(tgt_rank.iloc[0].cramers_v_target, 3)}). Yani tek başına şiddeti iyi açıklayan
bir sütun yok. Bu yüzden association kurallarında birkaç koşulun <b>birlikte</b> görüldüğü durumları arıyoruz.</p>
<p>Bir sütunun V değeri <b>0</b> ise, gözlenen fark o sütunun kategori sayısıyla şans eseri beklenecek farktan büyük değil
(yanlılık düzeltmesi bu durumda değeri 0'a çekiyor). p-değeri satırları bağımsız sayıyor; aynı kazanın satırları bağımsız
olmadığı için gerçekte daha büyük.</p>
{table(["#", "Sütun", "V", "Güç", "p", "Düzey", "Kurallarda kullanılıyor mu"], trow, num_cols=(0, 2, 4))}
<p class="small">Araç sayısının en güçlü sütun olması association kurallarıyla uyumlu: kuralların neredeyse hepsi "tek araç"
içeriyor. Yaralı sayısı (V = {num(nc_v, 3)}) ve kazazede sütunları zaten özellik olarak kullanılmıyor (bkz. kartlar).</p>
""")

    # --- 7. kaza ---------------------------------------------------------------
    kw = W.set_index("column")
    size_rows = [[k, n_(v), pct(v / n_acc, 1), bar(v / n_acc)] for k, v in A["size_counts"].items()]
    nv_rows = [[k, n_(r.accidents), n_(r.rows), num(r.rows_per_accident, 2), pct(r.serious_rate, 1)]
               for k, r in A["tab_nv"].iterrows()]
    rvn = A["rows_vs_nv"]
    rvn_rows = [[k] + [n_(rvn.loc[k, c]) for c in rvn.columns] for k in rvn.index]
    key_var = [[f"{esc(TR[c][0])}<span class='raw'>{esc(c)}</span>", pct(kw.loc[c, "share_varying"], 1),
                pct(kw.loc[c, "expected_if_random"], 1)]
               for c in ["Types_of_Junction", TARGET, "Road_surface_type", "Area_accident_occured"]]
    h.append(f"""<h2 id="kaza">7. Kaza bazlıya çevirme</h2>
<h3>Sorun: aynı kaza iki tarafa düşebiliyordu</h3>
<p>İlk bölmede (v1) satırlar rastgele ikiye ayrılmıştı. İki araçlı bir kazanın bir satırı development'a, diğeri
holdout'a düşebiliyordu. Aynı kazanın satırları neredeyse hep aynı şiddet etiketini taşıdığı için model holdout'taki
satırın cevabını development'taki "ikizinden" öğrenebiliyordu (veri sızıntısı). Çözüm: önce kazaları bulmak, sonra
<b>kazaları</b> bölmek.</p>
<h3>Kazayı nasıl tanıdık?</h3>
<p>Veride kaza numarası yok. Ama bir kazanın kendisine ait bilgiler (saat, gün, ışık...) o kazanın bütün satırlarında
aynı olmalı. Kural:</p>
<div class="callout good"><p><b>Ham dosyada, orijinal sırada, art arda gelen ve şu 7 sütunun hepsinde aynı değeri taşıyan
satırlar aynı kazadır:</b> {KEY_TR}.</p>
<p class="small">Şiddet bilerek anahtara konmadı: anahtar etiketi kullanırsa, "aynı kazanın satırları aynı etiketi taşıyor"
kontrolü kendini doğrulamış olurdu. Saatin tam hali (dakikasıyla) kullanıldı, gün dilimi değil.</p></div>
<p><b>Neden "art arda"?</b> Aynı 7 değer veride farklı yerlerde de görülebiliyor: development'ta {n_(A['keys_shared_by_several_accidents'])}
anahtar birden fazla ayrı blokta geçiyor ({n_(A['accidents_with_shared_key'])} kaza). Bunlar büyük ihtimalle aynı gün ve saatte,
aynı hava ve ışık koşullarında olmuş <b>farklı</b> kazalar (yoğun saatlerde bu kolayca olur). Aynı kazanın satırları dosyada
yan yana duruyor (şiddet uyumu bunu gösteriyor), bu yüzden sadece yan yana olanları birleştirdik.</p>
<h3>Doğru mu? Kanıtlar</h3>
<div class="stats">
<div class="stat"><div class="v">{pct(A['severity_agree_same'], 1)}</div><div class="l">aynı kazadaki yan yana satır çiftlerinde şiddet aynı ({n_(A['adjacent_same_pairs'])} çift)</div></div>
<div class="stat"><div class="v">{pct(A['severity_agree_diff'], 1)}</div><div class="l">farklı kazalara ait yan yana satırlarda şiddet aynı ({n_(A['adjacent_diff_pairs'])} çift)</div></div>
<div class="stat"><div class="v">{pct(kw.loc['Types_of_Junction', 'share_varying'], 1)}</div><div class="l">çok satırlı kazalarda kavşak tipinin satırlar arasında değiştiği pay</div></div>
<div class="stat"><div class="v">{n_(A['mixed_label_accidents'])}</div><div class="l">şiddeti satırlar arasında farklı olan kaza</div></div></div>
<ul><li><b>Şiddet anahtara girmediği halde</b> aynı kazanın satırları %{num(A['severity_agree_same'] * 100, 1)} oranında aynı
şiddeti taşıyor. Yanlış gruplasaydık bu oran yan yana rastgele satırlardaki gibi %{num(A['severity_agree_diff'] * 100, 1)}
civarında olurdu (çoğu satır hafif olduğu için o da yüksek).</li>
<li>Anahtarda olmayan <b>kavşak tipi</b> de aynı kazanın satırlarında neredeyse hiç değişmiyor; satırlar rastgele
gruplansaydı çok satırlı kazaların çoğunda değişirdi. (Kaza bölgesi, yol kaplaması gibi sütunlar ise değişiyor; bu
gruplamanın değil o sütunların sorunu, bkz. bölüm 8.1.)</li></ul>
{table(["Sütun (anahtarda değil)", "Çok satırlı kazalarda değişme payı", "Satırlar rastgele olsaydı"], key_var, num_cols=(1, 2))}
<h3>Sonuç: kaç kaza, kaza başına kaç satır?</h3>
<p>Development: {n_(n_rows)} satır → <b>{n_(n_acc)} kaza</b>. {n_(A['single_row_accidents'])} kaza tek satır,
{n_(A['multi_row_accidents'])} kaza birden fazla satır; en büyük kaza {A['max_rows']} satır.</p>
{table(["Kaza başına satır", "Kaza", "Pay", ""], size_rows, num_cols=(1, 2))}
<p>Araç sayısına göre:</p>
{table(["Araç sayısı", "Kaza", "Satır", "Kaza başına satır", "Kaza Serious oranı"], nv_rows, num_cols=(1, 2, 3, 4))}
<p>Satır sayısı araç sayısıyla aynı olan kaza: {n_(A['rows_equal_nv'])} / {n_(n_acc)} ({pct(A['rows_equal_nv'] / n_acc, 0)}).
Satır araç sayısından fazla: {n_(A['rows_more_than_nv'])}; az: {n_(A['rows_less_than_nv'])}. Yani "bir satır = bir araç"
çoğunlukla doğru ama her zaman değil (satır bazen bir kazazedeyi anlatıyor olabilir, bazen bir aracın kaydı eksik).</p>
<details><summary>Araç sayısı × kaza başına satır tablosu</summary>
{table(["Araç sayısı \\ satır"] + list(rvn.columns), rvn_rows, num_cols=tuple(range(1, len(rvn.columns) + 1)))}</details>
<h3>Kaza bazlı analizde ne değişti? Kaybolan sütun var mı?</h3>
<ul><li><b>Hiçbir sütun atılmadı.</b> Kaza bazlı geçiş sadece neyi <b>saydığımızı</b> değiştirdi. Çıkarılan sütunlar
(kazazede sütunları, yaralı sayısı, araç yaşı) zaten ön işlemede çıkarılıyordu.</li>
<li><b>Bölme</b>: development / holdout ve çapraz doğrulama fold'ları kazaları bölüyor; hiçbir kaza iki tarafa düşmüyor.</li>
<li><b>Hedef</b>: kazanın en az bir satırı Serious ise kaza Serious. Satır oranı {pct(A['row_serious_rate'], 1)}, kaza oranı
{pct(A['accident_serious_rate'], 1)}. Fark, çok araçlı (ve çoğu hafif) kazaların satır sayımında birkaç kez sayılmasından.</li>
<li><b>Kural sayımı</b>: bir kaza bir koşul kümesini taşır = kazanın <b>en az bir satırı</b> kümenin bütün koşullarını
taşır. İki farklı sürücünün bilgisi birleştirilip sahte bir kombinasyon üretilmez.</li>
<li><b>Kaybolan bilgi</b>: "kazada kaç sürücü 18 yaş altı" gibi sayılar (bir ya da iki fark etmez) ve "kazadaki bütün
sürücüler" gibi koşullar. Sadece "kazada en az bir..." sorulabiliyor.</li>
<li><b>Riskler</b>: aynı saatte aynı koşullarda olan iki farklı kaza art arda kaydedildiyse tek kaza sayılır; bir kazanın
satırlarından birinde anahtar sütunlardan biri yanlış yazıldıysa kaza ikiye bölünür. Şiddet uyumu ({pct(A['severity_agree_same'], 1)})
bu hataların az olduğunu gösteriyor.</li></ul>
""")

    # --- 8. celiski ------------------------------------------------------------
    var_rows = []
    for _, r in var_rank.iterrows():
        flag = ("<span class='badge b-warn'>neredeyse rastgele</span>" if r.ratio_to_random > 0.6
                else "<span class='badge b-good'>sabit</span>" if r.share_varying < 0.05 else "")
        var_rows.append([f"{esc(r.name_tr)}<span class='raw'>{esc(r.column)}</span>", esc(r.level),
                         pct(r.share_varying, 1), pct(r.expected_if_random, 1), num(r.ratio_to_random, 2) + " " + flag])
    lbh = F["light_by_hour"]
    lb_rows = [[f"{int(hh):02d}", n_(lbh.loc[hh].get('Gün ışığı', 0)), n_(lbh.loc[hh].get('Karanlık (3 tür)', 0)),
                bar(lbh.loc[hh].get('Karanlık (3 tür)', 0) / lbh.loc[hh].sum())] for hh in lbh.index]
    pc = F["ped_cross"]
    pc_cols = [c for c in ["Vehicle with vehicle collision", "Collision with pedestrians", "Collision with roadside objects",
                           "Rollover"] if c in pc.columns]
    pc_rows = [[esc(i)] + [n_(pc.loc[i, c]) for c in pc_cols] + [n_(pc.loc[i].drop(pc_cols).sum())] for i in pc.index]
    cvs = F["casualty_vs_severity"]
    cvs_rows = [[esc(i)] + [n_(cvs.loc[i, c]) for c in cvs.columns] for i in cvs.index]
    ae = F
    h.append(f"""<h2 id="celiski">8. Veri çelişkileri ve tuhaflıklar</h2>
<p>Bunlar veri girişinden gelen sorunlar. Analizi geçersiz kılmıyorlar ama bazı sütunlara güvenirken dikkatli olmamız
gerektiğini gösteriyorlar. Özellikle <b>association kurallarında bir koşulun anlamı</b> bu sorunlardan etkilenebilir.</p>

<h3>8.1 Aynı kazanın satırları arasında değişen "kaza" bilgileri</h3>
<p>Kaza bölgesi, şerit düzeni, çarpışma türü gibi bilgiler mantıken bir kazanın bütün satırlarında aynı olmalı. Tabloda,
birden fazla satırlı kazalarda bir sütunun satırlar arasında <b>değişme payı</b> ve satırlar kazalara rastgele dağıtılsaydı
<b>beklenen pay</b> var. Oran 1'e yakınsa sütun, aynı kazanın satırlarında rastgele bir değer gibi davranıyor.</p>
<div class="callout warn"><ul>
<li><b>Kaza bölgesi</b> (oran {num(kw.loc['Area_accident_occured', 'ratio_to_random'], 2)}), <b>şerit / refüj</b>
({num(kw.loc['Lanes_or_Medians', 'ratio_to_random'], 2)}) ve <b>çarpışma türü</b> ({num(kw.loc['Type_of_collision', 'ratio_to_random'], 2)})
aynı kazanın satırlarında neredeyse rastgele değişiyor. Bu sütunlar muhtemelen kazaya değil, satıra (araca) göre ya da
özensiz girilmiş.</li>
<li><b>Yol kaplaması</b> ({num(kw.loc['Road_surface_type', 'ratio_to_random'], 2)}) ve <b>yol geometrisi</b>
({num(kw.loc['Road_allignment', 'ratio_to_random'], 2)}) de rastgeleye yakın. Az değişiyor gibi görünmeleri çoğu satırın
aynı değeri (asfalt, düz yol) taşımasından.</li>
<li>Buna karşılık <b>kavşak tipi</b> ({pct(kw.loc['Types_of_Junction', 'share_varying'], 1)} değişiyor) ve <b>şiddet</b>
neredeyse sabit: gerçekten kaza bilgisi gibi davranıyorlar.</li>
<li>Kazazede sütunları rastgeleden de fazla değişiyor (oran 1'in üstünde): aynı kazanın bir satırında kazazede kaydı
var, diğerinde 'na'.</li>
<li>Anahtar sütunlar (saat, gün, ışık...) tanım gereği %0 değişiyor; tabloya yine de konuldu.</li></ul></div>
<details open><summary>Bütün sütunlar: çok satırlı kazalarda değişme payı</summary>
{table(["Sütun", "Düzey", "Değişme payı", "Rastgele olsaydı", "Oran"], var_rows, num_cols=(2, 3, 4))}</details>
<p class="small">Sürücü / araç sütunlarının değişmesi normal (iki araç, iki sürücü). Onlarda oranın 1'in altında olması
aynı kazanın sürücülerinin birbirine benzediğini gösteriyor.</p>

<h3>8.2 Tek araçlı kazada "araç–araç çarpışması"</h3>
<p>Araç sayısı 1 olan {n_(ae['single_vehicle_rows'])} satırın <b>{n_(ae['single_vehicle_rows_vwv'])}</b> tanesinde
({pct(ae['vwv_share_single'], 0)}) çarpışma türü "Vehicle with vehicle collision". Çok araçlı satırlarda bu pay
{pct(ae['vwv_share_multi'], 0)}: <b>neredeyse aynı</b>. Yani çarpışma türü araç sayısından bağımsız girilmiş. Tek araçlı
bir kaza araç–araç çarpışması olamaz (park halindeki araca çarpma ayrı bir kategori). Ayrıca tek araçlı {n_(ae['single_vehicle_accidents'])} kazanın {n_(ae['single_vehicle_accidents_multi_row'])} tanesi
birden fazla satır. Yani ya araç sayısı ya çarpışma türü sık sık yanlış.</p>
<div class="callout info"><p><b>Kurallar için anlamı:</b> association kurallarının neredeyse hepsi "tek araç" koşulunu içeriyor.
"Tek araç" burada <code>Number_of_vehicles_involved = 1</code> demek; çarpışma türü ile tutarlı değil. Kuralı sunarken
"kayıtlarda tek araç olarak geçen kazalar" demek daha doğru.</p></div>

<h3>8.3 Işık durumu ve saat</h3>
<p>Gece 00:00–04:59 arasındaki {n_(ae['rows_00_05'])} satırın {n_(ae['daylight_rows_00_05'])} tanesinde ışık "Daylight";
09:00–15:59 arasındaki {n_(ae['rows_09_16'])} satırın {n_(ae['dark_rows_09_16'])} tanesinde ışık "Darkness". Addis Ababa ekvatora
yakın; güneş yıl boyu kabaca 06:00 ile 19:00 arasında doğup batıyor. Bu satırlarda ya saat ya ışık yanlış.</p>
<details><summary>Saate göre gün ışığı / karanlık satır sayısı</summary>
{table(["Saat", "Gün ışığı", "Karanlık", "Karanlık payı"], lb_rows, num_cols=(1, 2))}</details>

<h3>8.4 Yaya hareketi ve çarpışma türü</h3>
<p>Çarpışma türü "yaya çarpması" olan {n_(ae['ped_collision_rows'])} satırın <b>{n_(ae['ped_collision_not_a_pedestrian'])}</b>
tanesinde yaya hareketi "Not a Pedestrian" (yaya yok). Tersine, yaya hareketi kaydedilmiş {n_(ae['pedestrian_movement_rows'])}
satırın {n_(ae['pedestrian_movement_vwv'])} tanesinde çarpışma türü araç–araç. İki sütun arasındaki Cramér's V
{num(pair('Type_of_collision', 'Pedestrian_movement'), 3)}: birbirinden bağımsız gibiler.</p>
{table(["Yaya hareketi \\ çarpışma türü"] + [esc(c) for c in pc_cols] + ["diğer"], pc_rows, num_cols=tuple(range(1, len(pc_cols) + 2)))}

<h3>8.5 Yaş ve deneyim</h3>
<p>Yaşı ve deneyimi bilinen 18 yaş altı {n_(ae['under18_known'])} sürücünün <b>{n_(ae['under18_5plus'])}</b> tanesi
({pct(ae['under18_5plus_share'], 0)}) 5 yıldan fazla deneyimli görünüyor; bütün sürücülerde bu pay {pct(ae['all_5plus_share'], 0)}.
Yaş ile deneyim arasındaki Cramér's V = {num(ae['age_exp_v'], 3)}: neredeyse <b>bağımsız</b>. Gerçekte güçlü ilişkili
olmaları beklenir. Bu iki sütundan en az biri güvenilir değil.</p>

<h3>8.6 Kadın sürücülerde yaş eksik</h3>
<p>Kadın sürücülerin ({n_(ae['female_rows'])} satır) <b>{pct(ae['age_missing_female'], 0)}</b> kadarında yaş bilinmiyor; erkeklerde
{pct(ae['age_missing_male'], 0)}. Eksiklik rastgele değil. "Yaş eksik" bir koşul olarak kullanılsaydı aslında "sürücü kadın"
demek olurdu; bu yüzden <code>Missing</code> kurallarda koşul olarak kullanılmıyor.</p>

<h3>8.7 Hava ve yol yüzeyi</h3>
<p>Çoğu tutarlı ama istisnalar var: hava "Normal" iken yol ıslak {n_(ae['normal_weather_wet'])} satır (yağmur sonrası
olabilir), yağmurlu havada yol kuru {n_(ae['rain_dry'])} / {n_(ae['rain_rows'])} satır, kar yağarken yol yüzeyi kar değil
{n_(ae['snow_weather_not_snow_surface'])} / {n_(ae['snow_weather_rows'])} satır. Addis Ababa'da kar çok nadir; bu kayıtlar şüpheli.</p>

<h3>8.8 Anlamı belgelenmemiş kodlar</h3>
<ul><li><code>Casualty_severity</code> 1 / 2 / 3. Muhtemelen 1 = en ağır. Ama 1 kodlu {n_(ae['casualty_sev1_rows'])} satırın
{n_(ae['casualty_sev1_slight'])} tanesi hafif kazada; ölümlü kazaların {n_(ae['fatal_rows'])} satırının {n_(ae['casualty_sev3_fatal'])}
tanesinde kazazede kodu 3. Kazazede derecesi kaza şiddetiyle uyuşmuyor (kazada birden fazla kişi olabilir ama bu kadar
uyuşmazlık şüpheli). Zaten modelde kullanılmıyor.</li>
<li><code>Work_of_casuality</code> (kazazedenin işi) çoğunlukla "Driver", ama kazazede sınıfıyla ilişkisi yok
(V = {num(pair('Casualty_class', 'Work_of_casuality'), 3)}): kazazede yaya ya da yolcu olduğunda da işi sık sık "Driver".
Kazazede kaydı olmayan ('na') satırlarda bile dolu. Bu sütunun kimi anlattığı belirsiz.</li>
<li><code>Defect_of_vehicle</code>: "No defect" dışında sadece <code>5</code> ({ae['defect_codes'].get('5', 0)}) ve <code>7</code>
({ae['defect_codes'].get('7', 0)}) kodları var; anlamları bilinmiyor.</li>
<li><code>Age_band_of_casualty</code>: diğerleri aralık, bir değer sadece <code>5</code> ({n_(ae['casualty_age_5'])} satır).</li>
<li>Araç türlerinde "Lorry (11?40Q)" gibi <code>?</code> işaretleri: ham dosyada bozulmuş tire karakteri.</li></ul>
<details><summary>Kazazede derecesi × kaza şiddeti</summary>
{table(["Casualty_severity \\ Accident_severity"] + [esc(c) for c in cvs.columns], cvs_rows, num_cols=(1, 2, 3))}</details>
""")

    # --- 9. onisleme ------------------------------------------------------------
    steps = pd.DataFrame(rep["steps"])
    st_rows = [[esc(r.step), n_(r.rows), n_(r.features), esc(r.note)] for _, r in steps.iterrows()]
    final_feats = D["data"].feature_cols
    h.append(f"""<h2 id="onisleme">9. Ön işleme özeti: hangi sütun nereye gitti</h2>
<p>Projenin ortak ön işlemesi (<code>src/preprocessing.py</code>, ayarlar <code>config.PREPROCESSING</code>) development
satırlarına uygulanınca adım adım:</p>
{table(["Adım", "Satır", "Özellik", "Not"], st_rows, num_cols=(1, 2))}
<p>Sonuçta <b>{len(final_feats)} özellik</b> kalıyor, hepsi kategorik. Satır silinmiyor. Association kurallarında bunların
{len(D['feats_assoc'])} tanesi kullanılıyor.</p>
<div class="grid2"><div class="card"><b>Kalan özellikler</b><ul>{''.join(f'<li><code>{esc(c)}</code></li>' for c in final_feats)}</ul></div>
<div class="card"><b>Çıkarılanlar</b><ul>{''.join(f'<li><code>{esc(c)}</code>: {esc(w)}</li>' for c, w in rep['dropped_columns'].items())}</ul></div></div>
""")

    # --- 10. dosyalar -----------------------------------------------------------
    h.append(f"""<h2 id="dosyalar">10. Dosyalar</h2>
<ul><li>Script: <code>experiments/huseyin_dataset_explainer.py</code></li>
<li>Tablolar: <code>outputs/huseyin_dataset_profile/</code>: <code>column_summary.csv</code>, <code>value_counts.csv</code>,
<code>cramers_v_matrix.csv</code>, <code>cramers_v_pairs.csv</code>, <code>within_accident_variation.csv</code>,
<code>accident_by_vehicles.csv</code>, <code>facts.json</code></li>
<li>Split: <code>outputs/ece_shared_split_v2/splits.csv</code> (kaza numarası <code>accident_id</code> burada)</li></ul>
<footer>Tüm rakamlar script çalışırken veriden hesaplandı; metindeki iddialar assert ile kontrol ediliyor.
Development: {n_(n_rows)} satır / {n_(n_acc)} kaza. Holdout kullanılmadı.</footer>
</main></body></html>""")
    return "\n".join(h)


def main() -> None:
    D = load()
    S, V, base = column_profiles(D)
    M, P = associations(D)
    A = accident_structure(D)
    W = within_accident_variation(D)
    F = conflicts(D, A)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "column_summary.csv", index=False, encoding="utf-8-sig")
    V.to_csv(OUT / "value_counts.csv", index=False, encoding="utf-8-sig")
    M.to_csv(OUT / "cramers_v_matrix.csv", encoding="utf-8-sig", float_format="%.4f")
    P.to_csv(OUT / "cramers_v_pairs.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    W.to_csv(OUT / "within_accident_variation.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    A["tab_nv"].to_csv(OUT / "accident_by_vehicles.csv", encoding="utf-8-sig", float_format="%.4f")
    facts = {k: v for k, v in {**A, **F}.items() if not isinstance(v, pd.DataFrame)}
    facts.update({"split_file": D["info"]["split_file"], "split_sha256_lf": D["info"]["split_sha256_lf"],
                  "holdout_used": False})
    (OUT / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    html_text = build_html(D, S, V, base, M, P, A, W, F)
    HTML_OUT.write_text(html_text, encoding="utf-8")
    print(f"HTML: {HTML_OUT.relative_to(ROOT)} ({len(html_text) / 1024:.0f} KB); tables: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
