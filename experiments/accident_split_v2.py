"""Kaza bazli (grouped) + siddet oranini koruyan (stratified) ortak split, v2.

Neden: v1 split'i satir bazliydi. Bir satir bir arac/surucu; ayni kazanin satirlari hem
development hem holdout tarafina dusebiliyordu (holdout satirlarinin %71'i). Ayni kazanin
satirlari siddet etiketini %99.6 paylastigi icin bu bir veri sizintisiydi.

Ne yapar:
  1. accident_id: ham dosyada, orijinal sirada, ACCIDENT_KEY'in 7 sutununun hepsinde ayni olan
     ARDISIK satirlar ayni kaza sayilir. Tum dosyada bir kez, split'ten ONCE hesaplanir.
  2. Development / holdout: StratifiedGroupKFold(5, seed 42), fold 0 = holdout (~%20).
     Grup = accident_id (bir kaza tek tarafta), strata = orijinal 3 sinifli Accident_severity
     (Slight / Serious / Fatal), boylece hem ikili hedef orani hem Fatal orani korunur.
  3. Development icinde: inner_fold (10) ve outer_fold (5), yine grouped + stratified.
  4. Kontroller: hicbir kaza iki partition'a / iki fold'a yayilmaz; oranlar korunur.

Calistirma (proje kokunden):
  .venv/Scripts/python.exe experiments/accident_split_v2.py
Mevcut hicbir dosyayi degistirmez; cikti klasoru zaten varsa durur (uzerine yazmaz).

ONEMLI: v2 holdout satirlarinin ~%80'i v1'de development'taydi. v1'de verilen her karar (model secimi,
esik, dengesizlik yontemi, kural ayarlari) holdout acilmadan once v2 development'ta yeniden verilmeli.

Baska script'ler split'i load_plan() ile okumali: sutunlari, hedefleri, accident_id'yi ve
parmak izlerini dogrular. Hash'ler satir sonundan bagimsizdir (Windows CRLF / Mac-Linux LF ayni).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from experiments.ece_evaluation import fingerprint, load_settings, sha256_file, target_labels, write_json
from src.data_loader import load_raw
from src.preprocessing import fix_typos

# Ayni kazayi tanimlayan kaza duzeyindeki ham sutunlar. Siddet (etiket) bilerek dahil degil.
ACCIDENT_KEY = ["Time", "Day_of_week", "Number_of_vehicles_involved", "Number_of_casualties",
                "Light_conditions", "Weather_conditions", "Road_surface_conditions"]
DEFAULT_OUT = ROOT / "outputs" / "ece_shared_split_v2"
V1_SPLIT = ROOT / "outputs" / "ece_shared_split_v1" / "splits.csv"
HOLDOUT_FOLDS = 5          # 1/5 = %20 holdout, v1 ile ayni oran
HOLDOUT_FOLD = 0           # onceden sabit; baska fold / seed denenmez
OUTER_FOLDS = 5
MAX_RATE_GAP = 0.01        # her parca icin Serious orani genel orandan en fazla 1 puan sapabilir
COLUMNS = ["row_id", "accident_id", "target", "severity", "partition", "inner_fold", "outer_fold"]


def sha256_lf(path) -> str:
    """Satir sonundan bagimsiz SHA-256 (CRLF -> LF). git core.autocrlf farklari hash'i degistirmez."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def make_accident_id(raw: pd.DataFrame) -> np.ndarray:
    """Ardisik ve ACCIDENT_KEY'de birebir ayni satirlar = ayni kaza. Ham sira korunur.
    NaN'lar once metne cevrilir (pandas 3'te NaN != NaN, aksi halde her NaN satiri yeni kaza olurdu)."""
    k = raw[ACCIDENT_KEY].fillna("NaN").astype(str)
    new_accident = (k != k.shift()).any(axis=1).to_numpy().copy()
    new_accident[0] = True
    return np.cumsum(new_accident) - 1


def grouped_folds(idx: np.ndarray, strata: pd.Series, groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    """idx satirlarini k fold'a boler: grup butun kalir, strata orani korunur."""
    fold = np.full(len(idx), -1)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, val) in enumerate(sgkf.split(idx, strata.iloc[idx], groups[idx])):
        fold[val] = f
    assert (fold >= 0).all()
    return fold


def make_plan(raw: pd.DataFrame, settings: dict) -> pd.DataFrame:
    seed = int(settings["RANDOM_STATE"])
    inner_folds = int(settings["CLASSIFICATION"]["cv_folds"])
    y = target_labels(raw, settings).reset_index(drop=True)                       # Serious / Slight
    severity = fix_typos(raw)[settings["TARGET_COLUMN"]].reset_index(drop=True)   # 3 sinif
    accident_id = make_accident_id(raw)
    all_rows = np.arange(len(raw))

    outer = grouped_folds(all_rows, severity, accident_id, HOLDOUT_FOLDS, seed)
    plan = pd.DataFrame({"row_id": all_rows, "accident_id": accident_id, "target": y,
                         "severity": severity,
                         "partition": np.where(outer == HOLDOUT_FOLD, "holdout", "development"),
                         "inner_fold": -1, "outer_fold": -1})
    dev = np.flatnonzero(plan.partition.to_numpy() == "development")
    plan.loc[dev, "inner_fold"] = grouped_folds(dev, severity, accident_id, inner_folds, seed)
    plan.loc[dev, "outer_fold"] = grouped_folds(dev, severity, accident_id, OUTER_FOLDS, seed)
    return plan


def check_plan(plan: pd.DataFrame) -> dict:
    """Split gecersizse hata verir; gecerliyse ozet istatistikleri dondurur."""
    dev = plan.partition == "development"
    # 1) Hicbir kaza iki partition'a yayilmaz; development'ta hicbir kaza iki fold'a yayilmaz.
    span = {"partition": int((plan.groupby("accident_id").partition.nunique() > 1).sum())}
    for col in ["inner_fold", "outer_fold"]:
        span[col] = int((plan[dev].groupby("accident_id")[col].nunique() > 1).sum())
    if any(span.values()):
        raise AssertionError(f"Bir kaza birden fazla parcaya yayilmis: {span}")
    if not (plan.loc[~dev, ["inner_fold", "outer_fold"]] == -1).all().all():
        raise AssertionError("Holdout satirlarinin fold numarasi -1 olmali.")

    # 2) Her parcada Serious orani genel orana yakin (strata korunuyor mu).
    overall = (plan.target == "Serious").mean()
    rows = []
    parts = [("partition", p, plan.partition == p) for p in ["development", "holdout"]]
    parts += [(col, int(f), dev & (plan[col] == f)) for col in ["outer_fold", "inner_fold"]
              for f in sorted(plan.loc[dev, col].unique())]
    for kind, name, m in parts:
        sub = plan[m]
        rows.append({"split": kind, "part": name, "rows": len(sub),
                     "accidents": sub.accident_id.nunique(),
                     "slight": int((sub.severity == "Slight Injury").sum()),
                     "serious_injury": int((sub.severity == "Serious Injury").sum()),
                     "fatal": int((sub.severity == "Fatal injury").sum()),
                     "serious_rate": round((sub.target == "Serious").mean(), 4),
                     "fatal_rate": round((sub.severity == "Fatal injury").mean(), 4)})
    dist = pd.DataFrame(rows)
    worst = float((dist.serious_rate - overall).abs().max())
    if worst > MAX_RATE_GAP:
        raise AssertionError(f"Serious orani bir parcada {worst:.4f} sapiyor (> {MAX_RATE_GAP}).")
    return {"accidents_spanning": span, "overall_serious_rate": round(overall, 4),
            "max_serious_rate_gap": round(worst, 4), "distribution": dist}


def describe(plan: pd.DataFrame) -> dict:
    sizes = plan.groupby("accident_id").size()
    agree = plan.groupby("accident_id").target.nunique()
    info = {"n_rows": len(plan), "n_accidents": int(sizes.size),
            "rows_per_accident_mean": round(float(sizes.mean()), 3),
            "accident_size_counts": {int(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
            "multi_row_accidents": int((sizes > 1).sum()),
            "mixed_label_accidents": int((agree > 1).sum())}
    if V1_SPLIT.exists():   # bilgi amacli: v1 ile karsilastirma (v1 hicbir karara girmez)
        v1 = pd.read_csv(V1_SPLIT, usecols=["row_id", "partition"])
        v1_hold = v1.partition.to_numpy() == "holdout"
        hold = plan.partition.to_numpy() == "holdout"
        dev = ~hold
        v1_dev_acc = set(plan.accident_id[~v1_hold]); v1_hold_ids = plan.accident_id[v1_hold]
        info["v1_comparison"] = {
            "v1_holdout_rows_with_same_accident_in_v1_dev": int(v1_hold_ids.isin(v1_dev_acc).sum()),
            "v1_holdout_rows": int(v1_hold.sum()),
            "v2_holdout_rows_that_were_v1_holdout": int((hold & v1_hold).sum()),
            "v2_holdout_rows": int(hold.sum()),
            "v2_dev_rows_that_were_v1_holdout": int((dev & v1_hold).sum())}
        info["holdout_note"] = (
            f"{int((hold & ~v1_hold).sum())} of {int(hold.sum())} v2 holdout rows were v1 development rows. Every "
            "choice made on v1 (model selection, threshold, imbalance method, rule settings) must be redone on v2 "
            "development only, and frozen, before the v2 holdout is opened once.")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    settings = load_settings()
    raw = load_raw(settings["DATA_PATH"], settings["TARGET_COLUMN"])
    plan = make_plan(raw, settings)
    checks = check_plan(plan)
    info = describe(plan)

    args.out.mkdir(parents=True, exist_ok=False)   # var olan split'in uzerine asla yazma
    plan.to_csv(args.out / "splits.csv", index=False, lineterminator="\n")
    checks["distribution"].to_csv(args.out / "split_distribution.csv", index=False, lineterminator="\n")
    write_json(args.out / "splits.json", plan_metadata(raw, settings, plan))
    write_json(args.out / "split_checks.json", {
        **{k: v for k, v in checks.items() if k != "distribution"}, **info})
    # geri okuma testi: dogrulayici gecmeli ve degerler ayni olmali (dtype farki onemsiz)
    pd.testing.assert_frame_equal(load_plan(args.out / "splits.csv", raw, settings), plan, check_dtype=False)

    pd.set_option("display.width", 160)
    print(checks["distribution"].to_string(index=False))
    print({k: v for k, v in checks.items() if k != "distribution"})
    print(info)
    print("splits.csv sha256 (LF):", sha256_lf(args.out / "splits.csv"))
    print("Yazildi:", args.out)


def plan_metadata(raw: pd.DataFrame, settings: dict, plan: pd.DataFrame) -> dict:
    return {
        "dataset_sha256": sha256_file(settings["DATA_PATH"]),
        "dataset_sha256_lf": sha256_lf(settings["DATA_PATH"]), "n_rows": len(raw),
        "target_column": settings["TARGET_COLUMN"], "target_mode": settings["TARGET_MODE"],
        "positive_class": settings["POSITIVE_CLASS"],
        "target_mapping": settings["TARGET_MAPPING"][settings["TARGET_MODE"]],
        "preprocessing_sha256": fingerprint(settings["PREPROCESSING"]),
        "split_sha256": fingerprint(plan.to_dict(orient="list")),
        "random_state": settings["RANDOM_STATE"],
        "row_id_definition": "zero-based row position in the unchanged raw CSV",
        "accident_id_definition": "consecutive raw rows identical on accident_key (NaN filled as text)",
        "accident_key": ACCIDENT_KEY,
        "splitter": "StratifiedGroupKFold(shuffle=True, random_state=RANDOM_STATE)",
        "groups": "accident_id", "strata": "original 3-class Accident_severity (after fix_typos)",
        "holdout": f"fold {HOLDOUT_FOLD} of {HOLDOUT_FOLDS} over all rows",
        "inner_folds": int(settings["CLASSIFICATION"]["cv_folds"]), "outer_folds": OUTER_FOLDS,
        "columns": COLUMNS}


# Karsilastirmada yer almayan alanlar: ham-bayt dataset hash'i satir sonuna bagli (bilgi amacli saklanir).
_NOT_COMPARED = {"dataset_sha256"}


def load_plan(path, raw: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """v2 split'ini okur ve dogrular; gecersizse ValueError. Doner: COLUMNS sutunlu plan.
    Kontroller: sutunlar ve row_id; hedef ve 3 sinifli siddet ham veriden yeniden hesaplananla ayni;
    accident_id make_accident_id(raw) ile ayni; hicbir kaza iki partition'a / iki fold'a yayilmiyor;
    holdout fold'lari -1; splits.json'daki dataset / onisleme / split parmak izleri tutuyor."""
    path = Path(path)
    plan = pd.read_csv(path)
    if list(plan.columns) != COLUMNS or not np.array_equal(plan.row_id, np.arange(len(raw))):
        raise ValueError(f"{path.name}: split satirlari/sutunlari ham veriyle uyusmuyor (beklenen {COLUMNS}).")
    y = target_labels(raw, settings).reset_index(drop=True)
    severity = fix_typos(raw)[settings["TARGET_COLUMN"]].reset_index(drop=True)
    if not (np.array_equal(plan.target, y) and np.array_equal(plan.severity, severity)):
        raise ValueError(f"{path.name}: hedef etiketleri ham veriyle uyusmuyor.")
    if not np.array_equal(plan.accident_id, make_accident_id(raw)):
        raise ValueError(f"{path.name}: accident_id ACCIDENT_KEY tanimiyla uyusmuyor.")
    if set(plan.partition) != {"development", "holdout"}:
        raise ValueError(f"{path.name}: partition degerleri gecersiz.")
    try:
        check_plan(plan)
    except AssertionError as e:
        raise ValueError(f"{path.name}: {e}") from e
    dev = plan.partition == "development"
    if (plan.loc[dev, ["inner_fold", "outer_fold"]] < 0).any().any():
        raise ValueError(f"{path.name}: development satirinda fold numarasi eksik.")
    expected = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    actual = plan_metadata(raw, settings, plan)
    diff = sorted(k for k in set(expected) | set(actual)
                  if k not in _NOT_COMPARED and expected.get(k) != actual.get(k))
    if diff:
        raise ValueError(f"{path.name}: parmak izi uyusmuyor ({', '.join(diff)}); veri, onisleme veya split degismis.")
    return plan


if __name__ == "__main__":
    main()
