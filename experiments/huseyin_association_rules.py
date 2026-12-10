"""huseyin_association_rules.py - Birliktelik kurallari: kesif, capraz tekrar ve duyarlilik
=========================================================================================
Mevcut src/association.py (Apriori + Multiple Minimum Support + Fisher/BH) oldugu gibi
kullanilir. config.py, src/ ve baskasinin ciktilarina dokunulmaz.

Adimlar:
  1. Ortak split v2: outputs/ece_shared_split_v2/splits.csv (experiments/accident_split_v2.py uretir ve
     load_plan'i ile dogrulanir; dosyanin satir sonundan bagimsiz SHA-256'si burada sabitlidir).
     v2 kaza bazlidir: bir kazanin butun satirlari ya development ya holdout tarafinda.
     SADECE development satirlari kullanilir. Holdout satirlari split dogrulamasi icin okunur (yazim
     hatasi temizligi + hedef ve accident_id karsilastirmasi) ve hemen atilir: ogrenilen onislemeye,
     kural cikarmaya, olcume ve karsilastirmaya girmez. Kaza kimligi (accident_id) split dosyasindan
     alinir; burada yeniden hesaplanmaz.
  2. Kesif: config.ASSOCIATION ayarlariyla development setinin tamaminda X -> Serious ve
     X -> Fatal injury kurallari (per_cluster kapali: kumeleme proje kapsamindan cikarildi).
     Her kurala eklenenler: tahmini kaza sayisi ve "productive" testi (Webb, 2007): kuraldaki her
     kosul, o kosul cikarilinca kalan kurala gore hedef oranini anlamli olarak artiriyor mu?
  3. Capraz tekrar (cross-fit replication): split v2'nin 5 outer fold'u kullanilir (kaza bazli,
     3 sinifli siddete gore katmanli; ayni kazanin satirlari hep ayni fold'da). Her k icin kurallar
     fold k disinda bulunur, fold k'da olculur. Sadece kiyas icin ayni islem development satirlarinin
     satir bazli StratifiedKFold fold'lariyla da yapilir (ayni kaza iki tarafa duser; sizintili).
     VERI NOTU: Bir satir kaza degil, arac/surucu duzeyinde gorunuyor (kaza basina ~1.9 satir).
     Ham dosyada ardisik satirlar Time, Day_of_week, Number_of_vehicles_involved, Number_of_casualties,
     Light_conditions, Weather_conditions ve Road_surface_conditions degerlerini paylasiyorsa
     ayni kaza sayilir (bu ciftlerin ~%99.6'sinda siddet de ayni).
  4. Parametre duyarliligi: MMS vs tek esik, elle verilen Fatal MIS, mis_beta / mis_floor,
     en fazla kosul sayisi, min_lift, improvement filtresi (kapali / taban orana gore olcekli),
     productive filtresi, anlamlilik filtresi (BH / duzeltmesiz / hic), karanlik kategorilerini
     birlestirme. Her ayar icin hem kesif hem capraz tekrar. Ayrica permutasyon testi: hedef
     karistirilinca (gercek iliski yokken) her ayar kac "kural" buluyor?
  5. Karar agaci ile karsilastirma: Azra'nin final agacinin (experiments/azra_final_candidate.json)
     Serious yapraklari ayni development satirlarinda olculur. Yalnizca agac BU split'in development
     satirlarinda egitildiyse yapilir (yaprak n'leri tutmali); tutmuyorsa (or. agac v1'de egitildi)
     karsilastirma atlanir ve raporda nedeni yazilir.

Sayim birimi (--unit): "accident" (varsayilan) her kazayi bir sepet sayar: kaza X'i icerir <=> kazanin en az bir
satiri X'in butun kosullarini tasir; kaza Serious <=> en az bir satiri Serious (en kotu siddet). N, support,
confidence, lift, MMS esikleri, n(X) >= 30, Fisher + BH, productive testi, capraz tekrar ve permutasyon (kazalar
arasinda karistirma) kaza sayar; kural tablosunda ayni kuralin satir bazli olculeri de kiyas icin verilir.
"row" onceki satir bazli sonuclari (src/association.py aynen) uretir: run huseyin_association_v2.

Onisleme notu: Onisleme development satirlarinin tamaminda bir kez yapilir. Ogrenilen kararlar
(eksik orani yuksek sutunu atma, nadir kategori birlestirme) hedefi KULLANMAZ; bir kurala giren
her item kesif kisminda en az min_antecedent_count (30) satirda gorulmek zorunda, nadir kategori
esigi ise 20. huseyin_association_checks.py fold icinde ayri onislemenin ayni kurallari ve ayni
held-out sayimlarini verdigini her fold icin dogrular.

Calistirma (proje klasorunden):
    python experiments/accident_split_v2.py            # split v2 yoksa once bu (bir kez)
    python experiments/huseyin_association_rules.py    # kaza bazli; varsayilan run: huseyin_association_v2_accident
    python experiments/huseyin_association_rules.py --unit row   # satir bazli; run: huseyin_association_v2
    python experiments/huseyin_association_rules.py --skip-sensitivity   # 1, 2, 3 ve 5 (duyarlilik ve permutasyon atlanir)

Ciktilar:
    outputs/<run-name>/                 -> tablolar, grafikler, ayarlar
    experiments/results/<run-name>.md   -> rapor icin ozet (elle duzenlemeyin; script uretir)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

import config as C  # noqa: E402
import experiments.accident_split_v2 as split_v2  # noqa: E402
import experiments.ece_evaluation as ece  # noqa: E402
from src.association import OUT_COLS, _plot_top_rules, build_items, filter_rules, mine_rules  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.preprocessing import preprocess  # noqa: E402
from src.utils import COLORS, bh_adjust, deep_merge, save_fig, select_features, set_plot_style  # noqa: E402

SPLIT_FILE = ROOT / "outputs" / "ece_shared_split_v2" / "splits.csv"
# splits.csv'nin satir sonundan bagimsiz SHA-256'si (split_v2.sha256_lf): CRLF/LF farki hash'i degistirmez.
EXPECTED_SPLIT_SHA256 = "8b10d20287de6290da1db8e672bbee4e7c09b150a32b571523f080fe60773c33"
FINAL_TREE_FILE = ROOT / "experiments" / "azra_final_candidate.json"
TREE_RULES_DIR = ROOT / "outputs" / "azra_selection"
RESULTS_DIR = ROOT / "experiments" / "results"
# Sayim birimi: "accident" (birincil) = her kaza bir sepet; "row" = her satir bir sepet (onceki sonuclar, kiyas icin)
UNITS = ("accident", "row")
DEFAULT_UNIT = "accident"
DEFAULT_RUNS = {"accident": "huseyin_association_v2_accident", "row": "huseyin_association_v2"}
DEFAULT_RUN = DEFAULT_RUNS[DEFAULT_UNIT]
UNIT_DEFINITIONS = {
    "accident": ("transaction = accident (accident_id of the split file). An accident has itemset X if at least one of "
                 "its rows has all items of X; an accident has the target if at least one of its rows has it (worst "
                 "severity). N, support, confidence, lift, MIS thresholds, n(X) >= min_antecedent_count, Fisher "
                 "(accidents as independent units), the productive test, cross-fit and the permutation null all count "
                 "accidents; the permutation shuffles the accident-level target across accidents."),
    "row": ("transaction = row of the raw file (src/association.py unchanged); rows of one accident are counted "
            "separately and the permutation shuffles rows one by one."),
}
RUN_NAME_RE = r"huseyin_[A-Za-z0-9_-]+"
EXCLUDED_ITEM_VALUES = ("Missing", "Rare")   # src/association.py ile ayni (exclude_missing_items)
# Ayni kazayi tanimlayan (kaza duzeyindeki) ham sutunlar; tek kaynak split script'i.
ACCIDENT_KEY = split_v2.ACCIDENT_KEY
GROUPED_SCHEME = "accident-grouped"   # split v2 outer fold'lari (birincil)
ROW_SCHEME = "row-level"              # development satirlarinin satir bazli fold'lari (sadece kiyas)
N_PERMUTATIONS = 20

DARKNESS_MERGE = {"Light_conditions": {"Darkness - lights lit": "Darkness",
                                       "Darkness - no lighting": "Darkness",
                                       "Darkness - lights unlit": "Darkness"}}

# (ad, aciklama, ASSOCIATION override, PREPROCESSING override). Ilk satir referans ayardir.
# Deneye ozel ayarlar (src'de yok): "min_improvement_lift", "require_productive", "significance".
VARIANTS = [
    ("baseline", "config.ASSOCIATION as is", {}, {}),
    ("single_minsup_0.01", "MMS off, single min_support = 0.01",
     {"use_multiple_min_support": False, "min_support": 0.01}, {}),
    ("single_minsup_0.003", "MMS off, single min_support = 0.003 (= mis_floor)",
     {"use_multiple_min_support": False, "min_support": 0.003}, {}),
    ("single_minsup_0.002", "MMS off, single min_support = 0.002 (= manual Fatal MIS)",
     {"use_multiple_min_support": False, "min_support": 0.002}, {}),
    ("no_manual_mis", "MMS without the manual MIS 0.002 for Fatal", {"mis_overrides": {}}, {}),
    ("mis_beta_0.05", "MMS beta = 0.05 (config 0.1)", {"mis_beta": 0.05}, {}),
    ("mis_beta_0.2", "MMS beta = 0.2 (config 0.1)", {"mis_beta": 0.2}, {}),
    ("mis_floor_0.002", "MMS floor = 0.002 (config 0.003)", {"mis_floor": 0.002}, {}),
    ("mis_floor_0.005", "MMS floor = 0.005 (config 0.003)", {"mis_floor": 0.005}, {}),
    ("max_len_2", "at most 2 conditions (config 3)", {"max_antecedent_len": 2}, {}),
    ("max_len_4", "at most 4 conditions (config 3)", {"max_antecedent_len": 4}, {}),
    ("min_lift_1.1", "min_lift = 1.1 (config 1.2)", {"min_lift": 1.1}, {}),
    ("min_lift_1.5", "min_lift = 1.5 (config 1.2)", {"min_lift": 1.5}, {}),
    ("no_improvement_filter", "min_improvement = 0 (config 0.02)", {"min_improvement": 0.0}, {}),
    ("improvement_scaled", "min_improvement = 0.13 x base rate of each target (= 0.02 for Serious)",
     {"min_improvement_lift": 0.13}, {}),
    ("productive_only", "also require every condition to add (productive test, p < 0.05)",
     {"require_productive": True}, {}),
    ("raw_p_no_bh", "significance = raw Fisher p < 0.05, no BH correction", {"significance": "raw"}, {}),
    ("no_significance_filter", "only_significant = False (no significance test at all)",
     {"only_significant": False}, {}),
    ("darkness_merged", "3 darkness categories merged into 'Darkness' (preprocessing)",
     {}, {"category_mapping": DARKNESS_MERGE}),
]
PERMUTATION_SETTINGS = ["baseline", "raw_p_no_bh", "no_significance_filter"]
# Bu ayarlarda capraz tekrar ayrica satir bazli (kaza gozetmeyen) fold'larla da yapilir (sadece kiyas)
ROW_LEVEL_COMPARE = ["baseline", "improvement_scaled"]


# -----------------------------------------------------------------------------
# Yardimcilar
# -----------------------------------------------------------------------------
def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """6 anlamli basamak: kucuk p-degerleri 0'a yuvarlanmaz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6g")


def check_run_name(run_name: str) -> str:
    if not re.fullmatch(RUN_NAME_RE, run_name or ""):
        raise ValueError(f"Run name must match '{RUN_NAME_RE}' (got {run_name!r}).")
    return run_name


def target_name(col: str, value: str) -> str:
    return f"{col}={value}"


def safe_name(tname: str) -> str:
    return tname.replace("=", "_").replace(" ", "_")


def association_settings(overrides: dict | None = None) -> dict:
    """config.ASSOCIATION + deney override'lari. Kumeleme kapsam disi -> per_cluster kapali.
    deep_merge sozlukleri birlestirdigi icin bos sozluk ({}) override'i 'tamamen temizle' demektir."""
    out = deep_merge(deep_merge(C.ASSOCIATION, {"per_cluster": False}), overrides or {})
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and not v:
            out[k] = {}
    return out


def preprocessing_settings(overrides: dict | None = None) -> dict:
    return deep_merge(C.PREPROCESSING, overrides or {})


def git_state() -> dict:
    """Salt okunur git bilgisi (commit ve degisen dosyalar)."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    return {"head": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": git("status", "--porcelain")}


# -----------------------------------------------------------------------------
# 1. Development verisi (holdout hic kullanilmaz) ve kaza gruplari
# -----------------------------------------------------------------------------
def load_development(split_file=SPLIT_FILE, allow_other_split: bool = False):
    """Ortak split v2'yi split_v2.load_plan ile dogrulayip yukler; SADECE development ham satirlarini dondurur.
    Doner: (raw_dev, dev_row_ids, outer_folds, groups, info). raw_dev satirlari orijinal row_id sirasindadir;
    groups = split dosyasindaki accident_id, development icinde 0..G-1 olarak yeniden numaralanmis."""
    split_path = Path(split_file).resolve()
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    digest = split_v2.sha256_lf(split_path)
    if digest != EXPECTED_SPLIT_SHA256 and not allow_other_split:
        raise ValueError(f"{split_path.name} is not the team's shared split (sha256 {digest[:12]}...). "
                         "The holdout guarantee assumes ece_shared_split_v2.")
    locked = ece.load_settings()   # split parmak izi kilitli (config) ayarlarla dogrulanir
    raw = load_raw(locked["DATA_PATH"], locked["TARGET_COLUMN"]).reset_index(drop=True)
    plan = split_v2.load_plan(split_path, raw, locked)
    dev = (plan["partition"] == "development").to_numpy()
    dev_ids = plan.loc[dev, "row_id"].to_numpy()
    if not np.all(np.diff(dev_ids) > 0):
        raise ValueError("Development row ids must be in ascending raw order.")
    outer = plan.loc[dev, "outer_fold"].to_numpy()
    accident_ids = plan.loc[dev, "accident_id"].to_numpy()
    if np.any(np.diff(accident_ids) < 0):
        raise ValueError("accident_id must be non-decreasing in raw order.")
    groups = np.unique(accident_ids, return_inverse=True)[1]   # sira korunur (id'ler artan)
    raw_dev = raw.iloc[dev_ids].reset_index(drop=True)
    info = {"split_file": split_path.relative_to(ROOT).as_posix() if split_path.is_relative_to(ROOT)
            else split_path.as_posix(),
            "split_sha256_lf": digest, "splits_json_sha256_lf": split_v2.sha256_lf(split_path.with_suffix(".json")),
            "dataset_sha256_lf": split_v2.sha256_lf(locked["DATA_PATH"]), "n_rows_total": int(len(raw)),
            "n_development": int(dev.sum()), "n_holdout_not_used": int((~dev).sum()),
            "n_accidents_development": int(groups.max() + 1),
            "n_accidents_holdout_not_used": int(plan.loc[~dev, "accident_id"].nunique()),
            "outer_folds": sorted(int(k) for k in np.unique(outer))}
    del raw, plan   # holdout satirlari bu noktadan sonra bellekte tutulmaz
    return raw_dev, dev_ids, outer, groups, info


def accident_stats(raw_dev: pd.DataFrame, groups: np.ndarray, outer: np.ndarray, row_folds: np.ndarray) -> dict:
    same = np.r_[False, groups[1:] == groups[:-1]]
    sev = raw_dev[C.TARGET_COLUMN].astype(str).to_numpy()
    sev_same = np.r_[False, sev[1:] == sev[:-1]]
    sizes = np.bincount(groups)

    def spanning(folds):   # birden fazla fold'a yayilan kaza sayisi
        return int((pd.Series(folds).groupby(groups).nunique() > 1).sum())
    return {"n_accident_groups": int(len(sizes)), "rows_per_accident": float(len(groups) / len(sizes)),
            "share_rows_in_multi_row_accidents": float((sizes[groups] > 1).mean()),
            "multi_row_accidents": int((sizes > 1).sum()),
            "same_accident_adjacent_pairs": int(same.sum()),
            "severity_agreement_same_accident_pairs": float(sev_same[same].mean()),
            "severity_agreement_other_adjacent_pairs": float(sev_same[1:][~same[1:]].mean()),
            "accidents_spanning_grouped_folds": spanning(outer),
            "accidents_spanning_row_level_folds": spanning(row_folds),
            "same_accident_pairs_across_row_level_folds":
                int((same & np.r_[False, row_folds[1:] != row_folds[:-1]]).sum())}


def row_level_folds(y: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """SADECE KIYAS ICIN: kazalari gozetmeyen, y'ye gore katmanli satir bazli fold'lar (sizintili).
    y = 3 sinifli siddet verilir; boylece birincil (kaza bazli) fold'larla tek fark kaza gruplamasi olur."""
    folds = np.full(len(y), -1)
    for k, (_, val) in enumerate(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        folds[val] = k
    if (folds < 0).any():
        raise ValueError("Row-level fold assignment left rows without a fold.")
    return folds


def prepare_data(raw_dev: pd.DataFrame, prep_overrides: dict | None = None):
    """Mevcut preprocess() fonksiyonu, sadece development satirlarinda."""
    data = preprocess(raw_dev, C.TARGET_COLUMN, C.TARGET_MODE, C.TARGET_MAPPING,
                      preprocessing_settings(prep_overrides))
    if len(data.df) != len(raw_dev):
        raise ValueError("Preprocessing changed the row count; fold assignments would no longer line up.")
    return data


# -----------------------------------------------------------------------------
# 2a. Sayim birimi (kaza / satir)
# -----------------------------------------------------------------------------
# units: her satirin birim numarasi (kaza modunda accident grubu), satir sirasinda AZALMAYAN olmali (bir kazanin
# satirlari ardisik). units=None satir modudur: src/association.py'nin kodu aynen kullanilir.
# Kaza modunun tanimlari (Python'da birim = kaza):
#   * kaza X'i icerir  <=>  kazanin EN AZ BIR satiri X'in BUTUN kosullarini tasir ("ayni satir" anlami; iki farkli
#     surucunun ozellikleri birlestirilip sahte bir kombinasyon uretilmez),
#   * kaza hedeftir     <=>  kazanin en az bir satiri hedeftir (Serious: en kotu siddet Serious/Fatal),
#   * N = kaza sayisi; support, confidence, lift, Fisher, productive testi ve n(X) esigi kazalari sayar.
# Satir modunda her satir kendi biriminde oldugu icin (units = 0..N-1) ayni formuller satir sayimini verir;
# huseyin_association_checks.py bu esitligi src/association.py'ye karsi birebir dogrular.
def check_units(units, n_rows: int) -> np.ndarray:
    units = np.asarray(units)
    if units.ndim != 1 or len(units) != n_rows:
        raise ValueError("Unit vector does not match the rows.")
    if len(units) and np.any(np.diff(units) < 0):
        raise ValueError("Unit ids must be non-decreasing in row order (rows of one accident consecutive).")
    return units


def unit_starts(units: np.ndarray) -> np.ndarray:
    """Her birimin ilk satirinin indeksi."""
    return np.r_[0, np.flatnonzero(np.diff(units)) + 1] if len(units) else np.zeros(0, dtype=int)


def unit_any(row_values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Satir duzeyi bool vektor/matris -> birim duzeyi: birimin en az bir satiri True mu?"""
    if not len(starts):
        return np.zeros((0,) + np.shape(row_values)[1:], dtype=bool)
    return np.maximum.reduceat(np.asarray(row_values).astype(np.int8), starts, axis=0) > 0


def unit_of_row(starts: np.ndarray, n_rows: int) -> np.ndarray:
    """Satir -> birimin sira numarasi (0..U-1)."""
    return np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n_rows]))


def count_units(row_mask: np.ndarray, units: np.ndarray) -> int:
    """row_mask'te True olan satirlarin kac FARKLI birime ait oldugu (units siralı oldugu icin O(n))."""
    u = units[row_mask]
    return int(1 + np.count_nonzero(np.diff(u))) if u.size else 0


def _apriori_units(TB: np.ndarray, t_units: np.ndarray, level1: np.ndarray, min_count: int, max_len: int,
                   item_feature):
    """src.association._apriori_with_target'in birim sayan hali (ayni JOIN / PRUNE adimlari).
    TB: hedef birimlerin satirlari; t_units: bu satirlarin birim numaralari; level1: her item'i iceren hedef birim
    sayisi. count(X u T) = X'in butun kosullarini tasiyan bir satiri olan hedef birim sayisi."""
    frequent = {}
    level = {(i,): int(c) for i, c in enumerate(level1) if c >= min_count}
    frequent.update(level)
    k = 1
    while level and k < max_len:
        k += 1
        prev = sorted(level)
        prev_set = set(prev)
        candidates = []
        for a_i in range(len(prev)):
            a = prev[a_i]
            for b_i in range(a_i + 1, len(prev)):
                b = prev[b_i]
                if a[:-1] != b[:-1]:
                    break
                cand = a + (b[-1],)
                if item_feature[cand[-1]] == item_feature[cand[-2]] or \
                        len({item_feature[i] for i in cand}) < len(cand):
                    continue
                if all(sub in prev_set for sub in combinations(cand, k - 1)):
                    candidates.append(cand)
        level = {}
        for cand in candidates:
            c = count_units(np.logical_and.reduce(TB[:, cand], axis=1), t_units)
            if c >= min_count:
                level[cand] = c
        frequent.update(level)
    return frequent


def mine_rules_units(B: np.ndarray, names, units: np.ndarray, tvec: np.ndarray, tname: str, settings: dict):
    """src.association.mine_rules ile ayni hesap (MMS esikleri, Fisher + BH, improvement), ama her sayim
    BIRIM sayar (kaza modunda kaza). Doner: (aday kurallar, meta) - src ile ayni sutunlar."""
    units = check_units(units, B.shape[0])
    starts = unit_starts(units)
    U = len(starts)
    upos = unit_of_row(starts, len(units))
    t_unit = unit_any(tvec, starts)
    t_row = t_unit[upos]                       # satir, hedef bir birime mi ait?
    n_T = int(t_unit.sum())
    p_T = n_T / U
    item_feature = [nm.split("=", 1)[0] for nm in names]
    A = unit_any(B, starts)                    # birim x item
    sup_items = A.mean(axis=0)
    use_mms = settings.get("use_multiple_min_support", True)
    overrides = settings.get("mis_overrides", {}) or {}
    if use_mms:
        beta, floor = settings["mis_beta"], settings["mis_floor"]
        mis_items = np.maximum(beta * sup_items, floor)
        for i, nm in enumerate(names):
            if nm in overrides:
                mis_items[i] = overrides[nm]
        mis_target = overrides.get(tname, max(beta * p_T, floor))
        LS = min(mis_items.min(), mis_target)
    else:
        mis_items = np.full(len(names), settings["min_support"])
        mis_target = settings["min_support"]
        LS = settings["min_support"]
    min_count = max(1, int(np.ceil(LS * U)))
    level1 = A[t_unit].sum(axis=0)
    freq = _apriori_units(B[t_row], units[t_row], level1, min_count, settings["max_antecedent_len"], item_feature)
    if not freq:
        return pd.DataFrame(), {"N": U, "n_target": n_T, "LS": LS, "candidates": 0}
    rows = []
    for X, c_XT in freq.items():
        c_X = count_units(np.logical_and.reduce(B[:, X], axis=1), units)
        thr = min(mis_items[list(X)].min(), mis_target)
        rows.append({"items": X, "count_X": c_X, "count_XT": c_XT, "mis_threshold": thr})
    r = pd.DataFrame(rows)
    r["antecedent"] = r["items"].map(lambda X: " AND ".join(names[i] for i in X))
    r["consequent"] = tname
    r["n_conditions"] = r["items"].map(len)
    r["support"] = r["count_XT"] / U
    r["confidence"] = r["count_XT"] / r["count_X"]
    r["lift"] = r["confidence"] / p_T
    r["coverage"] = r["count_X"] / U
    r["target_coverage"] = r["count_XT"] / n_T
    r["p_value"] = hypergeom.sf(r["count_XT"] - 1, U, n_T, r["count_X"])
    r["p_adj_BH"] = bh_adjust(r["p_value"].values)
    r["significant"] = r["p_adj_BH"] < settings.get("alpha", 0.05)
    conf = dict(zip(r["items"], r["confidence"]))

    def improvement(X):
        subs = [p_T] + [conf[s] for k in range(1, len(X)) for s in combinations(X, k) if s in conf]
        return conf[X] - max(subs)
    r["improvement"] = r["items"].map(improvement)
    r["passes_support"] = r["support"] >= r["mis_threshold"] - 1e-12
    r["passes_single_min_support"] = r["support"] >= settings.get("min_support", 0.01) - 1e-12
    meta = {"N": U, "n_target": n_T, "p_target": p_T, "LS": LS, "min_count": min_count,
            "mis_target": mis_target, "candidates": len(r)}
    return r, meta


# -----------------------------------------------------------------------------
# 2b. Kural cikarma ve kurallari baska satirlarda olcme
# -----------------------------------------------------------------------------
def productive_pvalues(B: np.ndarray, items_list, tvec: np.ndarray, units=None) -> np.ndarray:
    """Webb (2007) 'productive' testi. Her kural X icin, her kosul i: X'in satirlarinda hedef orani,
    X\\{i}'nin kalan satirlarina gore daha mi yuksek? Tek yonlu Fisher (X\\{i} icinde hipergeometrik).
    Doner: her kural icin en buyuk p (kosullarin hepsi katki yapiyorsa kucuk). Tek kosullu kuralda
    X\\{i} = tum satirlar, yani kuralin kendi Fisher p'si. units verilirse ayni test birimler (kazalar) uzerinde:
    X'i iceren her kaza X\\{i}'yi de icerir, yani hipergeometrik kurgu ayni kalir."""
    if units is not None:
        starts = unit_starts(check_units(units, B.shape[0]))
        t_unit = unit_any(tvec, starts)
        n_units = len(starts)
    full = np.ones(B.shape[0], dtype=bool)
    out = []
    for X in items_list:
        X = list(X)
        xmask = np.logical_and.reduce(B[:, X], axis=1)
        if units is not None:
            xu = unit_any(xmask, starts)
            cX, cXT = int(xu.sum()), int((xu & t_unit).sum())
        else:
            cX, cXT = int(xmask.sum()), int((xmask & tvec).sum())
        ps = []
        for i in range(len(X)):
            rest = X[:i] + X[i + 1:]
            if units is not None:
                pu = unit_any(np.logical_and.reduce(B[:, rest], axis=1), starts) if rest else np.ones(n_units, bool)
                ps.append(hypergeom.sf(cXT - 1, int(pu.sum()), int((pu & t_unit).sum()), cX))
            else:
                parent = np.logical_and.reduce(B[:, rest], axis=1) if rest else full
                ps.append(hypergeom.sf(cXT - 1, int(parent.sum()), int((parent & tvec).sum()), cX))
        out.append(max(ps))
    return np.asarray(out, dtype=float)


def mine_targets(df: pd.DataFrame, feats, assoc: dict, units=None) -> dict:
    """src.association.mine_rules + filter_rules, her hedef icin (units verilirse mine_rules_units: birim sayar).
    Eklenenler: sira bagimsiz kural anahtari (rule_key), (ozellik, deger) ciftleri ve productive p.
    Deneye ozel ayarlar: min_improvement_lift (improvement esigi = katsayi x hedefin taban orani),
    significance='raw' (BH yerine duzeltmesiz p < alpha), require_productive."""
    exclude = EXCLUDED_ITEM_VALUES if assoc.get("exclude_missing_items", True) else ()
    B, names = build_items(df, feats, exclude)
    alpha = assoc.get("alpha", 0.05)
    out = {}
    for col, value in assoc["targets"]:
        tname = target_name(col, value)
        tvec = (df[col].astype(str) == value).to_numpy()
        if not tvec.any():
            raise ValueError(f"No rows with {tname} in the mined data.")
        if units is None:
            cand, meta = mine_rules(B, names, tvec, tname, assoc)
            meta.setdefault("p_target", float(tvec.mean()))   # aday yoksa mine_rules bu alanlari yazmaz
            meta.setdefault("n_target", int(tvec.sum()))
            base_rate = float(tvec.mean())
        else:
            cand, meta = mine_rules_units(B, names, units, tvec, tname, assoc)
            meta.setdefault("p_target", meta["n_target"] / meta["N"])
            base_rate = float(meta["p_target"])
        if not cand.empty:
            cand = cand.assign(
                rule_key=cand["items"].map(lambda X: " AND ".join(sorted(names[i] for i in X))),
                item_pairs=cand["items"].map(lambda X: tuple(tuple(names[i].split("=", 1)) for i in X)))
            if assoc.get("significance") == "raw":
                cand["significant"] = cand["p_value"] < alpha
        a_t = assoc
        if assoc.get("min_improvement_lift") is not None:
            a_t = {**assoc, "min_improvement": assoc["min_improvement_lift"] * base_rate}
        rules = filter_rules(cand, a_t)
        if len(rules):
            pp = productive_pvalues(B, rules["items"], tvec, units)
            rules = rules.assign(productive_p_max=pp, productive=pp < alpha)
            if assoc.get("require_productive"):
                rules = rules[rules["productive"]]
        out[tname] = {"rules": rules, "candidates": cand, "meta": meta, "n_items": len(names),
                      "min_improvement_used": a_t["min_improvement"]}
    return out


def evaluate_rules(df: pd.DataFrame, item_pairs_list, tvec: np.ndarray, groups=None, units=None) -> pd.DataFrame:
    """Verilen kurallari (ozellik, deger) listesi olarak df uzerinde olcer.
    p_value: tek yonlu Fisher exact (hipergeometrik), mine_rules ile ayni tanim.
    groups verilirse tahmini kaza sayilari da (accidents_X, accidents_XT) eklenir (satir modu).
    units verilirse butun sayimlar birim (kaza) sayar: N = birim sayisi, count_X = X'i iceren birim,
    count_XT = X'i iceren hedef birim (mine_rules_units ile ayni tanim)."""
    tvec = np.asarray(tvec, dtype=bool)
    if units is not None:
        units = check_units(units, len(df))
        starts = unit_starts(units)
        t_unit = unit_any(tvec, starts)
        N, nT = len(starts), int(t_unit.sum())
    else:
        N, nT = len(df), int(tvec.sum())
    cache: dict = {}

    def item_mask(f, v):
        if (f, v) not in cache:
            cache[(f, v)] = (df[f].astype(str) == v).to_numpy()
        return cache[(f, v)]

    cX, cXT, aX, aXT = [], [], [], []
    for items in item_pairs_list:
        mask = np.ones(len(df), dtype=bool)
        for f, v in items:
            mask &= item_mask(f, v)
        if units is not None:
            xu = unit_any(mask, starts)
            cX.append(int(xu.sum()))
            cXT.append(int((xu & t_unit).sum()))
        else:
            cX.append(int(mask.sum()))
            cXT.append(int((mask & tvec).sum()))
        if groups is not None:
            aX.append(int(np.unique(groups[mask]).size))
            aXT.append(int(np.unique(groups[mask & tvec]).size))
    cX, cXT = np.asarray(cX, dtype=int), np.asarray(cXT, dtype=int)
    conf = np.divide(cXT, cX, out=np.full(len(cX), np.nan), where=cX > 0)
    p_t = nT / N if N else np.nan
    res = pd.DataFrame({"N": N, "n_target": nT, "count_X": cX, "count_XT": cXT,
                        "confidence": conf, "lift": conf / p_t,
                        "p_value": hypergeom.sf(cXT - 1, N, nT, cX)})
    if groups is not None:
        res["accidents_X"], res["accidents_XT"] = aX, aXT
    return res


def crossfit(data, feats, assoc: dict, folds: np.ndarray, units=None):
    """Her fold k: fold k disindaki satirlarda kesif, fold k'da tekrar olcumu.
    BH: her kosunun held-out p-degerleri SADECE o kosuda bulunan kurallar uzerinden duzeltilir
    (aile buyuklugu ayara gore degistigi icin BH orani ayarlar arasinda karsilastirilamaz).
    units verilirse kesif ve olcum birim (kaza) sayar; 'validation_target_rows' o zaman hedef birim sayisidir.
    Satir bazli (kazayi bolen) fold'larda bir kazanin iki tarafa dusen parcalari ayri birim olarak sayilir."""
    folds = np.asarray(folds)
    if len(folds) != len(data.df):
        raise ValueError("Fold vector does not match the development data.")
    if units is not None:
        units = check_units(units, len(data.df))
    rule_rows, fold_rows = [], []
    min_lift, alpha = assoc["min_lift"], assoc.get("alpha", 0.05)
    for k in sorted(np.unique(folds)):
        disc = data.df.loc[folds != k].reset_index(drop=True)
        val = data.df.loc[folds == k].reset_index(drop=True)
        u_d = None if units is None else units[folds != k]
        u_v = None if units is None else units[folds == k]
        mined = mine_targets(disc, feats, assoc, u_d)
        for col, value in assoc["targets"]:
            tname = target_name(col, value)
            rules = mined[tname]["rules"]
            tval = (val[col].astype(str) == value).to_numpy()
            n_val_t = int(tval.sum()) if u_v is None else int(unit_any(tval, unit_starts(u_v)).sum())
            n_val = len(val) if u_v is None else len(unit_starts(u_v))
            n_disc = len(disc) if u_d is None else len(unit_starts(u_d))
            row = {"fold": int(k), "target": tname, "n_discovery": n_disc, "n_validation": n_val,
                   "validation_target_rows": n_val_t, "n_rules": int(len(rules)),
                   "n_val_lift_gt1": 0, "n_val_lift_ge_min_lift": 0, "n_val_raw_p05": 0,
                   "n_val_significant_BH": 0, "median_discovery_lift": np.nan, "median_validation_lift": np.nan}
            if len(rules):
                ev = evaluate_rules(val, rules["item_pairs"], tval, units=u_v)
                ev["p_adj_BH"] = bh_adjust(ev["p_value"].to_numpy())
                r = pd.DataFrame({
                    "fold": int(k), "target": tname, "rule_key": rules["rule_key"].to_numpy(),
                    "antecedent": rules["antecedent"].to_numpy(), "n_conditions": rules["n_conditions"].to_numpy(),
                    "disc_count_X": rules["count_X"].to_numpy(), "disc_count_XT": rules["count_XT"].to_numpy(),
                    "disc_confidence": rules["confidence"].to_numpy(), "disc_lift": rules["lift"].to_numpy(),
                    "disc_p_adj_BH": rules["p_adj_BH"].to_numpy(),
                    "val_N": ev["N"].to_numpy(), "val_n_target": ev["n_target"].to_numpy(),
                    "val_count_X": ev["count_X"].to_numpy(), "val_count_XT": ev["count_XT"].to_numpy(),
                    "val_confidence": ev["confidence"].to_numpy(), "val_lift": ev["lift"].to_numpy(),
                    "val_p_value": ev["p_value"].to_numpy(), "val_p_adj_BH": ev["p_adj_BH"].to_numpy()})
                rule_rows.append(r)
                row.update({"n_val_lift_gt1": int((r["val_lift"] > 1).sum()),
                            "n_val_lift_ge_min_lift": int((r["val_lift"] >= min_lift).sum()),
                            "n_val_raw_p05": int((r["val_p_value"] < alpha).sum()),
                            "n_val_significant_BH": int((r["val_p_adj_BH"] < alpha).sum()),
                            "median_discovery_lift": float(r["disc_lift"].median()),
                            "median_validation_lift": float(r["val_lift"].median())})
            fold_rows.append(row)
    cf = pd.concat(rule_rows, ignore_index=True) if rule_rows else pd.DataFrame(
        columns=["fold", "target", "rule_key", "antecedent", "disc_lift", "val_lift", "val_p_value", "val_p_adj_BH"])
    return cf, pd.DataFrame(fold_rows)


POOLED_COLS = ["target", "rule_key", "folds_found", "mean_disc_lift", "heldout_lift_min", "heldout_lift_median",
               "heldout_lift_max", "pooled_heldout_N", "pooled_heldout_n_target", "pooled_heldout_count_X",
               "pooled_heldout_count_XT", "pooled_heldout_confidence", "pooled_heldout_lift"]


def pooled_by_rule(cf: pd.DataFrame) -> pd.DataFrame:
    """Kural bazinda kararlilik: kac kesif kosusunda bulundu; bulundugu kosularin held-out fold'larinda
    lift'in min / medyan / max'i ve birlestirilmis sayimlar.

    DIKKAT: Bu tablo TANIMLAYICIDIR. Bir kurali bu listeye almak (orn. 'development listesinde var')
    tum satirlara bakmak demektir; 5/5 kuralda pooled sayimlar development setinin tamamina esittir.
    Yansiz tekrar olcusu prosedur duzeyindedir (crossfit_overall)."""
    if cf.empty:
        return pd.DataFrame(columns=POOLED_COLS)
    g = cf.groupby(["target", "rule_key"], sort=False)
    p = g.agg(folds_found=("fold", "nunique"), mean_disc_lift=("disc_lift", "mean"),
              heldout_lift_min=("val_lift", "min"), heldout_lift_median=("val_lift", "median"),
              heldout_lift_max=("val_lift", "max"),
              pooled_heldout_N=("val_N", "sum"), pooled_heldout_n_target=("val_n_target", "sum"),
              pooled_heldout_count_X=("val_count_X", "sum"),
              pooled_heldout_count_XT=("val_count_XT", "sum")).reset_index()
    p["pooled_heldout_confidence"] = np.divide(p["pooled_heldout_count_XT"], p["pooled_heldout_count_X"],
                                               out=np.full(len(p), np.nan), where=p["pooled_heldout_count_X"] > 0)
    p["pooled_heldout_lift"] = p["pooled_heldout_confidence"] / (p["pooled_heldout_n_target"] / p["pooled_heldout_N"])
    return p[POOLED_COLS]


def crossfit_overall(cf: pd.DataFrame, folds_df: pd.DataFrame, targets, n_folds: int) -> pd.DataFrame:
    rows = []
    for tname in targets:
        f = folds_df[folds_df["target"] == tname]
        r = cf[cf["target"] == tname] if len(cf) else cf
        total = int(f["n_rules"].sum())

        def share(col):
            return f[col].sum() / total if total else np.nan
        rows.append({
            "target": tname, "rules_per_fold_mean": float(f["n_rules"].mean()), "rule_fold_pairs": total,
            "distinct_rules": int(r["rule_key"].nunique()) if total else 0,
            "rules_found_in_all_folds": int((r.groupby("rule_key")["fold"].nunique() == n_folds).sum()) if total else 0,
            "share_val_lift_gt1": share("n_val_lift_gt1"),
            "share_val_lift_ge_min_lift": share("n_val_lift_ge_min_lift"),
            "share_val_raw_p05": share("n_val_raw_p05"),
            "share_val_significant_BH": share("n_val_significant_BH"),
            "median_disc_lift": float(r["disc_lift"].median()) if total else np.nan,
            "median_val_lift": float(r["val_lift"].median()) if total else np.nan,
            "validation_target_rows_per_fold": float(f["validation_target_rows"].mean()),
        })
    return pd.DataFrame(rows)


def extra_rule_pairs(cf_variant: pd.DataFrame, cf_base: pd.DataFrame, tname: str) -> dict:
    """Bir ayarin baseline'a gore EK buldugu (fold, kural) ciftleri held-out'ta nasil?
    Ayni fold'da ayni kuralin held-out sayimlari ayardan bagimsizdir, yani dogrudan karsilastirilir."""
    key = ["fold", "target", "rule_key"]
    v = cf_variant[cf_variant["target"] == tname]
    b = cf_base[cf_base["target"] == tname]
    m = v.merge(b[key].assign(_in_base=True), on=key, how="left")
    extra = m[m["_in_base"].isna()]

    def stats(x):
        return {"pairs": int(len(x)), "share_val_lift_gt1": float((x["val_lift"] > 1).mean()) if len(x) else np.nan,
                "share_val_raw_p05": float((x["val_p_value"] < 0.05).mean()) if len(x) else np.nan}
    return {"extra": stats(extra), "base": stats(b)}


def permuted_target(y_rows: np.ndarray, rng, units=None) -> np.ndarray:
    """Hedefin karistirilmis hali. Satir modu: satirlar tek tek karistirilir. Birim modu: birim duzeyindeki
    hedef (birimin en az bir satiri pozitif mi) birimler arasinda karistirilir ve birimin butun satirlarina
    yazilir; boylece bir kazanin satirlari birlikte hareket eder ve pozitif birim sayisi korunur."""
    if units is None:
        return rng.permutation(y_rows)
    starts = unit_starts(units)
    pos = np.asarray(y_rows).astype(str) == C.POSITIVE_CLASS
    t_unit = unit_any(pos, starts)
    neg = np.asarray(y_rows)[~pos]
    if not len(neg):
        raise ValueError("Permutation needs at least one negative row.")
    shuffled = rng.permutation(t_unit)[unit_of_row(starts, len(y_rows))]
    return np.where(shuffled, C.POSITIVE_CLASS, neg[0]).astype(object)


def permutation_null(data, feats, variant_overrides: dict, n_perm: int, seed: int, units=None) -> pd.DataFrame:
    """Serious hedefi karistirilir (ozellikler ayni) -> gercek iliski yok. Her ayar kac 'kural' buluyor?
    Satir modunda satirlar tek tek karistirilir (ayni kazanin satirlari arasindaki bagimlilik yok sayilir);
    kaza modunda kazalar arasinda karistirilir (bir kazanin butun satirlari ayni etiketi alir)."""
    y = data.df["target"].to_numpy()
    tname = target_name("target", C.POSITIVE_CLASS)
    rows = []
    for i in range(n_perm):
        df = data.df.copy()
        df["target"] = permuted_target(y, np.random.default_rng(seed + i), units)
        for name, a_over in variant_overrides.items():
            assoc = association_settings({**a_over, "targets": [("target", C.POSITIVE_CLASS)]})
            rows.append({"permutation": i, "setting": name,
                         "n_rules": int(len(mine_targets(df, feats, assoc, units)[tname]["rules"]))})
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# 3. Karar agaci kurallari
# -----------------------------------------------------------------------------
COND_RE = re.compile(r"^(?P<feature>[A-Za-z0-9_]+) (?P<op>!=|=|not in|in) (?P<value>.+)$")


def _parse_value_set(text: str, known: set) -> set:
    """'{a, b}' -> {'a', 'b'}. Degerlerde virgul olabilecegi icin bilinen kategorilerle eslestirilir."""
    if not (text.startswith("{") and text.endswith("}")):
        raise ValueError(f"Expected a value set in braces, got {text!r}")
    tokens, values, buf = text[1:-1].split(", "), set(), []
    for tok in tokens:
        buf.append(tok)
        cand = ", ".join(buf)
        if cand in known:
            values.add(cand)
            buf = []
    if buf:
        raise ValueError(f"Could not match {', '.join(buf)!r} to known categories")
    return values


def parse_tree_rule(rule: str, df: pd.DataFrame) -> list[tuple[str, str, set]]:
    """'F = v AND G != w AND H not in {a, b}' -> [(F, '=', {v}), (G, '!=', {w}), (H, 'not in', {a, b})]"""
    conds = []
    for part in rule.split(" AND "):
        m = COND_RE.match(part.strip())
        if not m:
            raise ValueError(f"Unrecognized tree condition: {part!r}")
        f, op, v = m["feature"], m["op"], m["value"]
        if f not in df.columns:
            raise ValueError(f"Tree feature {f!r} is not in the development data")
        known = set(df[f].astype(str).unique())
        values = _parse_value_set(v, known) if op in ("in", "not in") else {v}
        if not values <= known:
            raise ValueError(f"Unknown category in tree condition {part!r}")
        conds.append((f, op, values))
    return conds


def condition_mask(df: pd.DataFrame, conds) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for f, op, values in conds:
        isin = df[f].astype(str).isin(values).to_numpy()
        mask &= isin if op in ("=", "in") else ~isin
    return mask


def why_not_in_rules(key: str, n_items: int, cand: pd.DataFrame, assoc: dict, excluded: bool) -> str:
    """Kural neden listede yok? Sirasiyla src filter_rules'daki kosullar."""
    if excluded:
        return "contains a Missing/Rare item (excluded from rules)"
    if n_items > assoc["max_antecedent_len"]:
        return f"more than {assoc['max_antecedent_len']} conditions"
    hit = cand[cand["rule_key"] == key] if len(cand) else cand
    if hit.empty:
        return "support of X and target below the mining threshold"
    r = hit.iloc[0]
    reasons = []
    if not r["passes_support"]:
        reasons.append(f"support {r['support']:.4f} < its MMS threshold {r['mis_threshold']:.4f}")
    if r["confidence"] < assoc["min_confidence"]:
        reasons.append(f"confidence < {assoc['min_confidence']}")
    if r["lift"] < assoc["min_lift"]:
        reasons.append(f"lift {r['lift']:.2f} < {assoc['min_lift']}")
    if r["improvement"] < assoc["min_improvement"]:
        reasons.append(f"improvement {r['improvement']:.3f} < {assoc['min_improvement']}")
    if r["count_X"] < assoc.get("min_antecedent_count", 0):
        reasons.append(f"n(X) {r['count_X']} < {assoc.get('min_antecedent_count', 0)}")
    if assoc.get("only_significant") and not r["significant"]:
        reasons.append(f"not significant after BH (p_adj {r['p_adj_BH']:.3g})")
    return "; ".join(reasons) or "passes all filters"


def final_tree_files() -> tuple[str, Path]:
    final = json.loads(FINAL_TREE_FILE.read_text(encoding="utf-8"))
    tree_name = next(iter(final))
    path = TREE_RULES_DIR / f"rules_{tree_name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Final tree rules not found: {path}")
    return tree_name, path


def compare_with_tree(data, dev_mined: dict, assoc: dict, variant_rule_keys: dict):
    """Azra'nin final agacinin Serious yapraklari vs association kurallari (development seti).
    Yaprak '=' kosullarinin birlesimi bir association kurali olarak degerlendirilir:
      exact          -> '=' kisim yapragin satirlarinin aynisini kapsiyor
      '=' part only  -> '=' kisim daha genis (yapragin != / not in kosullari da var)
      not comparable -> '=' kisim tek basina lift < 1: yapragin riski != kosullarindan geliyor
    Doner: (tablo | None, agac adi, agac ozellikleri, atlama nedeni). Agac bu development satirlarinda
    egitilmediyse (yaprak n / Serious orani tutmuyor) tablo None olur ve neden yazilir."""
    tree_name, path = final_tree_files()
    leaves = pd.read_csv(path, encoding="utf-8-sig")
    df = data.df
    tname = target_name("target", C.POSITIVE_CLASS)
    tvec = (df["target"].astype(str) == C.POSITIVE_CLASS).to_numpy()
    p_t = tvec.mean()
    tree_feats = sorted({f for leaf in leaves["rule"] for f, _, _ in parse_tree_rule(leaf, df)})
    mismatched = 0
    for leaf in leaves.itertuples(index=False):
        m = condition_mask(df, parse_tree_rule(leaf.rule, df))
        n_leaf = int(m.sum())
        mismatched += not (n_leaf == leaf.support_n
                           and abs(int((m & tvec).sum()) / max(n_leaf, 1) - leaf.Serious_rate) < 5e-4)
    if 0 < mismatched < len(leaves):   # kismi uyumsuzluk = ayristirma hatasi, baska split degil
        raise ValueError(f"{path.name}: {mismatched} of {len(leaves)} leaves do not match these development rows; "
                         "a tree fitted on other rows would mismatch on every leaf, so this looks like a parser bug.")
    if mismatched:
        return None, tree_name, tree_feats, (
            f"{mismatched} of {len(leaves)} leaves of {tree_name} (`{path.relative_to(ROOT).as_posix()}`) do not match "
            "these development rows (leaf n / Serious rate), so the tree was not fitted on this split's development "
            "set (for example, it was fitted on split v1). The comparison is skipped; it runs automatically once the final tree "
            "is re-selected and refitted on split v2.")
    cand = dev_mined[tname]["candidates"]
    rule_keys = set(dev_mined[tname]["rules"]["rule_key"]) if len(dev_mined[tname]["rules"]) else set()
    rows, all_match = [], True
    for leaf in leaves.itertuples(index=False):
        conds = parse_tree_rule(leaf.rule, df)
        m = condition_mask(df, conds)
        n_leaf, n_leaf_t = int(m.sum()), int((m & tvec).sum())
        all_match &= bool(n_leaf == leaf.support_n and abs(n_leaf_t / max(n_leaf, 1) - leaf.Serious_rate) < 5e-4)
        if leaf.predicted != C.POSITIVE_CLASS:
            continue
        leaf_lift = (n_leaf_t / n_leaf) / p_t if n_leaf else np.nan
        pos = [(f, next(iter(v))) for f, op, v in conds if op == "="]
        row = {"tree": tree_name, "leaf_rule": leaf.rule, "leaf_n": n_leaf,
               "leaf_serious_rate": n_leaf_t / n_leaf if n_leaf else np.nan, "leaf_lift": leaf_lift,
               "association_form": "", "match_type": "", "assoc_n": np.nan, "assoc_confidence": np.nan,
               "assoc_lift": np.nan, "in_association_rules": False, "reason_if_not": "", "found_in_variants": ""}
        if not pos:
            row.update({"association_form": "(no '=' condition)", "match_type": "not comparable",
                        "reason_if_not": "leaf is defined only by exclusions (!= / not in)"})
        else:
            key = " AND ".join(sorted(f"{f}={v}" for f, v in pos))
            ev = evaluate_rules(df, [tuple(pos)], tvec).iloc[0]
            if ev["lift"] < 1 <= leaf_lift:
                match, reason = "not comparable", "the '=' part alone has lift < 1; the leaf's risk comes from its != conditions"
            else:
                match = "exact" if int(ev["count_X"]) == n_leaf else "'=' part only"
                excluded = any(v in EXCLUDED_ITEM_VALUES for _, v in pos)
                reason = "" if key in rule_keys else why_not_in_rules(key, len(pos), cand, assoc, excluded)
            all_v = list(variant_rule_keys)
            found = [n for n, keys in variant_rule_keys.items() if key in keys.get(tname, set())]
            if found and len(found) == len(all_v):
                found_txt = "all settings"
            elif len(found) > len(all_v) / 2:
                found_txt = "all except " + ", ".join(n for n in all_v if n not in found)
            else:
                found_txt = ", ".join(found)
            row.update({"association_form": key, "match_type": match, "assoc_n": int(ev["count_X"]),
                        "assoc_confidence": float(ev["confidence"]), "assoc_lift": float(ev["lift"]),
                        "in_association_rules": key in rule_keys, "reason_if_not": reason,
                        "found_in_variants": found_txt})
        rows.append(row)
    if not all_match:   # yukaridaki kontrolle ayni kosul; buraya ulasilmamali
        raise AssertionError(f"{path.name}: leaf sizes do not match these development rows.")
    return pd.DataFrame(rows), tree_name, tree_feats, ""


# -----------------------------------------------------------------------------
# 4. Grafikler
# -----------------------------------------------------------------------------
def plot_crossfit_lift(cf: pd.DataFrame, targets, path: Path, scheme: str) -> None:
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 4.4), squeeze=False)
    for ax, tname in zip(axes[0], targets):
        r = cf[cf["target"] == tname] if len(cf) else cf
        r = r[np.isfinite(r["val_lift"].astype(float))] if len(r) else r
        if len(r):
            ax.scatter(r["disc_lift"], r["val_lift"], s=22, color=COLORS["series"][0], alpha=0.65,
                       edgecolors="white", linewidths=0.6, zorder=3)
            hi = max(r["disc_lift"].max(), r["val_lift"].max()) * 1.08
            ax.plot([0, hi], [0, hi], ls="--", lw=1, color=COLORS["muted"], label="held-out = discovery")
            ax.axhline(1, ls=":", lw=1.2, color=COLORS["text"], label="lift 1 (no association)")
            ax.set_xlim(left=min(1, r["disc_lift"].min()) * 0.9, right=hi)
            ax.set_ylim(bottom=0, top=hi)
            ax.text(0.02, 0.97, f"{len(r)} rule x fold pairs\nmedian lift {r['disc_lift'].median():.2f}"
                    f" -> {r['val_lift'].median():.2f}", transform=ax.transAxes, va="top", fontsize=8,
                    color=COLORS["muted"])
            ax.legend(loc="lower right", fontsize=7.5)
        else:
            ax.text(0.5, 0.5, "no rules", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Lift in discovery folds")
        ax.set_ylabel("Lift in held-out fold")
        ax.set_title(f"-> {tname}", fontsize=10.5)
    fig.suptitle(f"Cross-fit replication ({scheme}): lift of each discovered rule on its held-out fold",
                 fontsize=11.5, fontweight="bold")
    save_fig(fig, path)


def plot_sensitivity(summary: pd.DataFrame, tname: str, path: Path, n_folds: int) -> None:
    s = summary[summary["target"] == tname].iloc[::-1]
    if s.empty:
        return
    pairs = s["cf_rule_fold_pairs"].to_numpy(dtype=float)
    panels = [("dev_rules", "Rules on development set", None),
              ("cf_share_val_lift_gt1", "Held-out lift > 1 (share)", pairs),
              ("cf_share_val_raw_p05", "Held-out raw p < 0.05 (share)", pairs)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.34 * len(s) + 1.8), sharey=True)
    y = np.arange(len(s))
    for ax, (col, title, n) in zip(axes, panels):
        vals = s[col].to_numpy(dtype=float)
        ax.barh(y, np.nan_to_num(vals), height=0.6, color=COLORS["series"][0])
        for i, v in enumerate(vals):
            if np.isnan(v):
                label = "n/a (no rules)"
            elif n is None:
                label = f"{v:.0f}"
            else:
                label = f"{v:.0%} (n={int(n[i])})"
            ax.text(0 if np.isnan(v) else v, i, "  " + label, va="center", fontsize=7.5, color=COLORS["muted"])
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
        if n is not None:   # oran: eksen 0-1, sagdaki bosluk sadece etiket icin
            ax.set_xlim(0, 1.3)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        else:
            ax.set_xlim(0, max(np.nanmax(vals), 1) * 1.2)
    axes[0].set_yticks(y, s["variant"], fontsize=8)
    for lbl in axes[0].get_yticklabels():
        if lbl.get_text() == "baseline":
            lbl.set_fontweight("bold")
    fig.suptitle(f"Parameter sensitivity -> {tname} (development set, {n_folds}-fold accident-grouped cross-fit; "
                 "n = rule x fold pairs)", fontsize=11, fontweight="bold")
    save_fig(fig, path)


# -----------------------------------------------------------------------------
# 5. Markdown rapor
# -----------------------------------------------------------------------------
def _isnan(v) -> bool:
    return v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))


def _fmt(v) -> str:
    if _isnan(v):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3g}" if abs(v) < 0.01 and v != 0 else f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v).replace("|", "\\|")


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_"
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def pct(x) -> str:
    return "n/a" if _isnan(x) else f"{x:.0%}"


def pct_n(x, n) -> str:
    """Oran + kac ciftten hesaplandigi; 20'den az ciftte uyari."""
    if _isnan(x) or not n:
        return "n/a"
    return f"{x:.0%} (n={int(n)}{', few' if n < 20 else ''})"


def lift_arrow(a, b) -> str:
    return "" if _isnan(a) else f"{a:.2f} -> {b:.2f}"


def build_markdown(ctx: dict) -> str:
    run, assoc, info, acc = ctx["run_name"], ctx["assoc"], ctx["split_info"], ctx["accidents"]
    targets, dev, nf = ctx["targets"], ctx["dev_mined"], ctx["n_folds"]
    ser, fat = targets[0], (targets[1] if len(targets) > 1 else None)
    acc_mode = ctx.get("unit") == "accident"
    uw = "accidents" if acc_mode else "rows"
    L = []
    title = f"# Association rules on the development set ({run})"
    algo = ("Rules come from the existing Apriori + multiple-minimum-support code in `src/association.py` with "
            "`config.ASSOCIATION`")
    if acc_mode:
        title = f"# Association rules on the development set, counted in accidents ({run})"
        algo = ("Rules come from the same Apriori + multiple-minimum-support procedure as `src/association.py` with "
                "`config.ASSOCIATION`, but every count is an accident (`mine_rules_units` in this script; with one row "
                "per unit it reproduces `src/association.py` exactly, which `huseyin_association_checks.py` verifies)")
    L += [title, "",
          f"Shared split `{info['split_file']}`: **development rows only** ({info['n_development']:,} rows, "
          f"{info['n_accidents_development']:,} accidents). The split is accident-grouped: every row of an accident "
          f"is on one side. The {info['n_holdout_not_used']:,} holdout rows ({info['n_accidents_holdout_not_used']:,} "
          "accidents) were read only to validate the split and then "
          f"dropped: they were not preprocessed, mined or scored. {algo}; per-cluster rules "
          "are off because clustering is out of the project scope. Generated by "
          "`experiments/huseyin_association_rules.py`; do not edit numbers by hand.", ""]
    if acc_mode:
        tc_ = ctx["target_counts"]
        rates = [f"{t}: {dev[t]['meta']['n_target']:,} accidents ({dev[t]['meta']['p_target']:.2%}; "
                 f"{tc_[t]['rows']:,} rows)" for t in targets]
    else:
        rates = [f"{t}: {dev[t]['meta']['n_target']:,} rows ({dev[t]['meta']['p_target']:.2%})" for t in targets]
    L += ["Targets in the development set: " + "; ".join(rates) + ".", ""]
    mis_over = assoc.get("mis_overrides") or {}
    imp_lift = {t: dev[t]["min_improvement_used"] / dev[t]["meta"]["p_target"] for t in targets}
    L += [f"Settings: at most {assoc['max_antecedent_len']} conditions; "
          f"MIS(item) = max({assoc['mis_beta']} x support, {assoc['mis_floor']})"
          + (f", manual MIS {mis_over}" if mis_over else "")
          + f"; lift >= {assoc['min_lift']}; n(X) >= {assoc['min_antecedent_count']} {uw}; "
          f"improvement >= {assoc['min_improvement']} (an absolute gain in confidence over every shorter rule: "
          + ", ".join(f"{v:.2f} lift units for {t}" for t, v in imp_lift.items())
          + f"); one-sided Fisher exact test with Benjamini-Hochberg correction (alpha = {assoc['alpha']}), "
          f"only significant rules kept: {assoc['only_significant']}. "
          f"Items: {ctx['n_items']} feature=value pairs (Missing/Rare excluded) from {len(ctx['features'])} features.", ""]
    if acc_mode:
        L += ["**Counting unit: accidents.** Consecutive rows of the raw file that share time, day, number of vehicles, "
              "number of casualties, light, weather and road surface are one accident (estimate; the `accident_id` "
              f"comes from the split file): {acc['n_accident_groups']:,} accidents for {info['n_development']:,} "
              f"development rows ({acc['rows_per_accident']:.2f} rows per accident); such row pairs share the severity "
              f"{acc['severity_agreement_same_accident_pairs']:.1%} of the time vs "
              f"{acc['severity_agreement_other_adjacent_pairs']:.1%} for other neighbouring rows. Each accident is one "
              "transaction: it has an itemset X if **at least one of its rows has all conditions of X** (conditions "
              "from different drivers or vehicles are never combined), and it has the target if at least one of its "
              "rows has it (the worst severity). All counts, support, confidence, lift, Fisher tests, the productive "
              "test, the cross-fit and the shuffled-target check count accidents. The same rules counted on rows are "
              f"given for comparison (`Row lift`); the full row-level run is `{DEFAULT_RUNS['row']}`.", ""]
    else:
        L += ["**Rows are not accidents.** Consecutive rows of the raw file that share time, day, number of vehicles, "
              "number of casualties, light, weather and road surface are treated as one accident (estimate; the "
              "`accident_id` comes from the split file): "
              f"{acc['n_accident_groups']:,} accidents for {info['n_development']:,} development rows "
              f"({acc['rows_per_accident']:.2f} rows per accident); such row pairs share the severity "
              f"{acc['severity_agreement_same_accident_pairs']:.1%} of the time vs "
              f"{acc['severity_agreement_other_adjacent_pairs']:.1%} for other neighbouring rows. All counts below are "
              "rows; rule tables also give the estimated number of accidents. Cross-fit folds keep each accident's "
              "rows together.", ""]

    L += ["## Key findings", ""] + ctx["findings"] + [""]

    # --- 1. Development rules ---
    count_note = ("`Accidents (rows)` = n(X) in accidents and in rows; `Row lift` = the same rule's lift counted on "
                  "rows (the earlier method), for comparison." if acc_mode
                  else "`Rows (acc.)` = n(X) in rows and estimated accidents.")
    L += ["## 1. Rules on the development set", "",
          f"{count_note} `Productive` = every condition raises the target "
          "rate compared with the rule without it (one-sided Fisher, largest p shown; Webb 2007); a 'no' means at "
          f"least one condition adds nothing reliable. `Re-found` = in how many of the {nf} cross-fit discovery runs "
          "(accident-grouped folds) the same rule passed all filters again; `Held-out lift` = lowest-highest lift "
          "on the left-out fold of those runs. These describe stability; because the rules in this table were "
          "chosen using all development rows, the replication estimate is the procedure-level one in section 2.", ""]
    for t in targets:
        r, meta = dev[t]["rules"], dev[t]["meta"]
        L += [f"### X -> {t}", "",
              f"Candidates: {meta['candidates']:,}; after filters: **{len(r)}** "
              f"(mining threshold LS = {meta['LS']:.4f}, i.e. >= {meta.get('min_count', 0)} {uw} with X and the target); "
              f"productive: {int(r['productive'].sum()) if len(r) else 0}.", ""]
        if len(r):
            show = r.head(ctx["top_n_md"]).reset_index(drop=True)
            if acc_mode:
                counts = {"Accidents (rows)": [f"{a} ({b})" for a, b in zip(show["count_X"], show["rows_X"])]}
            else:
                counts = {"Rows (acc.)": [f"{a} ({b})" for a, b in zip(show["count_X"], show["accidents_X"])]}
            tab = pd.DataFrame({
                "#": np.arange(1, len(show) + 1), "Antecedent (X)": show["antecedent"], **counts,
                "Support": show["support"].map(lambda v: f"{v:.2%}"),
                "Confidence": show["confidence"].map(lambda v: f"{v:.1%}"), "Lift": show["lift"].round(2),
                **({"Row lift": show["row_lift"].round(2)} if acc_mode else {}),
                "p (BH)": show["p_adj_BH"].map(lambda v: f"{v:.2g}"),
                "Productive": [f"{'yes' if ok else 'no'} ({p:.2g})" for ok, p in
                               zip(show["productive"], show["productive_p_max"])],
                "Re-found": show["folds_found"].map(lambda v: f"{int(v)}/{nf}"),
                "Held-out lift": [("" if _isnan(a) else f"{a:.2f}" if abs(a - b) < 5e-3 else f"{a:.2f}-{b:.2f}")
                                  for a, b in zip(show["heldout_lift_min"], show["heldout_lift_max"])]})
            L += [md_table(tab), ""]
            if len(r) > len(show):
                L += [f"Showing {len(show)} of {len(r)} rules; all in `outputs/{run}/dev_rules_{safe_name(t)}.csv`.", ""]
            L += [f"![top rules](../../outputs/{run}/figures/top_rules_{safe_name(t)}.png)", ""]

    # --- 2. Cross-fit ---
    ov = ctx["crossfit_overall"]
    L += [f"## 2. Cross-fit replication ({nf} folds of the development set)", "",
          f"For each fold k, rules are mined on the other {nf - 1} folds with the same settings and then measured on "
          "fold k. **Primary scheme: accident-grouped folds** = the shared split's outer folds (all rows of an "
          "accident in one fold, stratified by the 3-class severity; "
          f"{acc['accidents_spanning_grouped_folds']} accidents span two folds). For comparison only, the same is "
          "done with row-level folds (same 3-class stratification, accidents ignored), where rows of one accident fall "
          f"on both sides ({acc['accidents_spanning_row_level_folds']:,} of {acc['multi_row_accidents']:,} multi-row "
          "accidents" + ("; the part of an accident on each side is then counted as an accident of its own"
                         if acc_mode else "") +
          "). `Held-out lift > 1` is the direction check; `raw p < 0.05` is a one-sided Fisher "
          "test on the held-out fold alone. `BH-significant` corrects over the rules found in that run, so it depends "
          "on how many rules the run found and is only shown here, not compared across settings.", ""]
    if not acc_mode:
        ov = ov[(ov["setting"] == "baseline") | (ov["target"] != ser)]   # satir modunda olcekli improvement sadece Fatal'i degistirir
    ov_tab = pd.DataFrame({
        "Setting": ov["setting"], "Fold scheme": ov["scheme"], "Target": ov["target"],
        "Rules per run": ov["rules_per_fold_mean"].round(1),
        "Distinct rules": ov["distinct_rules"], f"Found in {nf}/{nf}": ov["rules_found_in_all_folds"],
        "Held-out lift > 1": [pct_n(a, n) for a, n in zip(ov["share_val_lift_gt1"], ov["rule_fold_pairs"])],
        "Held-out raw p < 0.05": ov["share_val_raw_p05"].map(pct),
        "BH-significant": ov["share_val_significant_BH"].map(pct),
        "Median lift disc -> held-out": [lift_arrow(a, b) for a, b in zip(ov["median_disc_lift"], ov["median_val_lift"])],
        f"Target {uw} per held-out fold": ov["validation_target_rows_per_fold"].round(0)})
    L += [md_table(ov_tab), ""]
    fd = ctx["crossfit_folds"].copy()
    fd["_t"] = fd["target"].map({t: i for i, t in enumerate(targets)})
    fd = fd.sort_values(["_t", "fold"])
    fd_tab = pd.DataFrame({"Target": fd["target"], "Fold": fd["fold"], "Rules": fd["n_rules"],
                           "Held-out lift > 1": fd["n_val_lift_gt1"], "Raw p < 0.05": fd["n_val_raw_p05"],
                           "BH-significant": fd["n_val_significant_BH"],
                           "Median lift (disc -> held-out)": [lift_arrow(a, b) for a, b in
                                                              zip(fd["median_discovery_lift"], fd["median_validation_lift"])]})
    L += ["<details><summary>Per fold (accident-grouped)</summary>", "", md_table(fd_tab), "", "</details>", "",
          f"![cross-fit lift](../../outputs/{run}/figures/crossfit_lift.png)", ""]

    # --- 3. Sensitivity ---
    sens = ctx.get("sensitivity")
    if sens is not None and len(sens):
        L += ["## 3. Parameter sensitivity", "",
              "Each row changes one setting relative to `baseline` and repeats the development-set mining and the "
              f"{nf}-fold accident-grouped cross-fit. `Overlap` = Jaccard overlap of the development rule set with "
              "baseline. Held-out shares come with the number of rule x fold pairs behind them (`few` < 20); "
              "raw p < 0.05 also depends on rule size (bigger rules have more power).", ""]
        for t in targets:
            s = sens[sens["target"] == t]
            tab = pd.DataFrame({
                "Variant": s["variant"], "Change": s["description"], "Rules": s["dev_rules"],
                "Productive": s["dev_productive"],
                "Overlap": s["overlap_with_baseline"].map(lambda v: "" if _isnan(v) else f"{v:.2f}"),
                "Median lift": s["dev_median_lift"].round(2), "Rules per run": s["cf_rules_per_fold_mean"].round(1),
                "Held-out lift > 1": [pct_n(a, n) for a, n in zip(s["cf_share_val_lift_gt1"], s["cf_rule_fold_pairs"])],
                "Held-out raw p < 0.05": s["cf_share_val_raw_p05"].map(pct),
                "Median lift disc -> held-out": [lift_arrow(a, b) for a, b in
                                                 zip(s["cf_median_disc_lift"], s["cf_median_val_lift"])]})
            L += [f"### X -> {t}", "", md_table(tab), "",
                  f"![sensitivity](../../outputs/{run}/figures/sensitivity_{safe_name(t)}.png)", ""]
            if t == fat:
                L += ["For this target every itemset threshold equals the manual MIS (items have MIS >= mis_floor, "
                      "which is above it), so the mis_beta / mis_floor rows cannot change the result and MMS behaves "
                      "like a single min_support of that value.", ""]
        perm = ctx.get("permutation")
        if perm is not None and len(perm):
            g = perm.groupby("setting", sort=False)["n_rules"]
            real = {r["variant"]: int(r["dev_rules"]) for _, r in sens[sens["target"] == ser].iterrows()}
            ptab = pd.DataFrame({"Setting": list(g.groups),
                                 f"Rules on real data ({ser})": [real.get(k, "") for k in g.groups],
                                 "Rules with shuffled target: mean": g.mean().round(1).to_numpy(),
                                 "max": g.max().to_numpy(),
                                 "Shuffles with >= 1 rule": [f"{(v > 0).sum()}/{len(v)}" for _, v in g]})
            shuffle_txt = (
                f"The accident-level {ser} label is shuffled across development accidents (all rows of an accident "
                "get the same shuffled label, and the number of target accidents is kept), so no feature is truly "
                "related to it, and the development mining is repeated." if acc_mode else
                f"The {ser} label is shuffled across development rows, so no feature is truly related to it, and the "
                "development mining is repeated. Rows are shuffled one by one, which ignores same-accident rows; on "
                "the real data, where rows of one accident move together, the false-positive risk is likely higher.")
            L += [f"### Multiple-testing check: shuffled target ({ctx['n_permutations']} shuffles)", "",
                  shuffle_txt, "", md_table(ptab), ""]
        ex = ctx.get("extra_pairs")
        if ex:
            rows = [{"Setting": k, "Rule x fold pairs": v["extra"]["pairs"],
                     "Held-out lift > 1": pct(v["extra"]["share_val_lift_gt1"]),
                     "Held-out raw p < 0.05": pct(v["extra"]["share_val_raw_p05"])} for k, v in ex.items()]
            base = next(iter(ex.values()))["base"]
            rows.insert(0, {"Setting": "baseline rules", "Rule x fold pairs": base["pairs"],
                            "Held-out lift > 1": pct(base["share_val_lift_gt1"]),
                            "Held-out raw p < 0.05": pct(base["share_val_raw_p05"])})
            L += [f"Rules that a looser setting adds on top of baseline (same folds, {ser}); a rule's held-out counts "
                  "do not depend on the setting, so these rows compare directly:", "", md_table(pd.DataFrame(rows)), ""]

    # --- 4. Tree comparison ---
    tc = ctx.get("tree_comparison")
    if tc is None and ctx.get("tree_skip_reason"):
        L += [f"## 4. Decision tree ({ctx['tree_name']}) vs association rules", "",
              "Skipped: " + ctx["tree_skip_reason"], ""]
    if tc is not None and len(tc):
        L += [f"## 4. Decision tree ({ctx['tree_name']}) vs association rules", "",
              f"Serious leaves of Azra's final tree (`outputs/azra_selection/rules_{ctx['tree_name']}.csv`), re-measured "
              "on the same development rows (every leaf's n and Serious rate match the file). `Association form` keeps "
              "only the leaf's `=` conditions, because `!=` / `not in` conditions are not items. `exact` = the form "
              "covers exactly the leaf's rows; `'=' part only` = it is wider than the leaf; `not comparable` = the "
              "form alone points the other way. `Found in variants` lists the section-3 settings that keep the form.", ""]
        tab = pd.DataFrame({
            "Tree leaf": tc["leaf_rule"], "n": tc["leaf_n"], "Serious rate": tc["leaf_serious_rate"].map(pct),
            "Association form": tc["association_form"], "Match": tc["match_type"],
            "Form n / conf / lift": [f"{int(n)} / {c:.0%} / {l_:.2f}" if not _isnan(n) else "" for n, c, l_ in
                                     zip(tc["assoc_n"], tc["assoc_confidence"], tc["assoc_lift"])],
            "Form in rules?": tc["in_association_rules"], "Why not": tc["reason_if_not"],
            "Found in variants": tc["found_in_variants"]})
        L += [md_table(tab), "",
              f"Tree features: {', '.join(ctx['tree_features'])}. "
              f"Features in the X -> {ser} rules: {', '.join(ctx['rule_features'])}.", ""]

    # --- 5. Notes ---
    L += ["## 5. Notes and limitations", "",
          "- The holdout was not used. The shared split v2 keeps every accident on one side (development or holdout) "
          "and inside one cross-fit fold, so no accident is both mined and measured.",
          "- Every rule and number here is computed on split v2 development rows only; no output of earlier runs "
          "(split v1, `huseyin_association_v1`) is used. The settings themselves (`config.ASSOCIATION` and the "
          "variant list) were chosen before split v2, when about 80% of today's holdout rows were development rows; "
          "they are kept unchanged here, not re-tuned. The final-tree file is used only for section 4, and only "
          "when the tree was fitted on these development rows.",
          ("- Fisher p-values, support and the n(X) >= 30 filter count accidents, which are treated as independent "
           "units. Driver and vehicle conditions are per row, so 'an accident has X' means that some driver or vehicle "
           "in it has X; in a multi-vehicle accident that is not necessarily the vehicle that caused the harm. "
           "Accident-level counts change base rates too: Serious is more common among accidents than among rows."
           if acc_mode else
           "- Fisher p-values, support and the n(X) >= 30 filter count rows. Rows of one accident are not independent "
           "(they share the accident-level conditions and the severity), so p-values are optimistic; the estimated "
           "accident counts in section 1 show how many separate accidents a rule rests on."),
          "- Preprocessing (missing-rate column drop, rare-category grouping) was fitted on all development rows. "
          "These steps never use the target, every rule item needs >= "
          f"{assoc['min_antecedent_count']} {uw} while the rare cutoff is "
          f"{C.PREPROCESSING['rare_category_min_count']}, and `experiments/huseyin_association_checks.py` verifies "
          "that fold-level preprocessing gives exactly the same cross-fit rules and held-out counts.",
          "- The improvement filter and the productive test are different: improvement is a fixed gain in confidence "
          "(no test); productive is a test of every condition (uncorrected p < 0.05).",
          ("- Association rules describe co-occurrence, not causes. Lift is relative to the target's base rate among "
           "the accidents being measured (`Row lift` uses the row base rate)." if acc_mode else
           "- Association rules describe co-occurrence, not causes. Lift is relative to the target's base rate in the "
           "rows being measured."),
          ((f"- {fat} has only {dev[fat]['meta']['n_target']} development accidents "
            f"({ctx['target_counts'][fat]['rows']} rows); its rules rest on small counts.") if acc_mode else
           (f"- {fat} has only {dev[fat]['meta']['n_target']} development rows (about "
            f"{ctx['fatal_accidents']} accidents); its rules rest on small counts.")) if fat else "", ""]
    return "\n".join(L)


def findings_text(ctx: dict) -> list[str]:
    """Rakamlardan otomatik uretilen kisa bulgular."""
    out = []
    dev, targets, acc = ctx["dev_mined"], ctx["targets"], ctx["accidents"]
    ov = ctx["crossfit_overall"]
    acc_mode = ctx.get("unit") == "accident"
    uw = "accidents" if acc_mode else "rows"

    def scheme(setting, name):
        return ov[(ov["setting"] == setting) & (ov["scheme"] == name)].set_index("target")
    grp, row = scheme("baseline", GROUPED_SCHEME), scheme("baseline", ROW_SCHEME)
    ser, fat = targets[0], (targets[1] if len(targets) > 1 else None)
    nf = ctx["n_folds"]

    r = dev[ser]["rules"]
    if len(r):
        prod = r[r["productive"]]
        msg = (f"- **{len(r)} rules for {ser}** on the development set, {len(prod)} of them productive; "
               f"{int((r['folds_found'] >= nf - 1).sum())} were re-found in at least {nf - 1} of {nf} cross-fit runs.")
        top = r.iloc[0]
        if len(prod):
            tp = prod.iloc[0]
            size = (f"{int(tp['count_X'])} accidents ({int(tp['rows_X'])} rows), row-level lift {tp['row_lift']:.2f}"
                    if acc_mode else f"{int(tp['count_X'])} rows ~ {int(tp['accidents_X'])} accidents")
            msg += (f" Strongest productive rule: `{tp['antecedent']}` (lift {tp['lift']:.2f}, confidence "
                    f"{tp['confidence']:.1%}, {size}, re-found {int(tp['folds_found'])}/{nf}).")
        if not top["productive"]:
            msg += (f" The highest-lift rule `{top['antecedent']}` is not productive (p_max {top['productive_p_max']:.2f}): "
                    "one of its conditions adds nothing reliable.")
        out.append(msg)
    # Veri birimi: satir duzeyi vs kaza bazli fold karsilastirmasi (yeterli cift varsa, olculen farka gore)
    comps = []
    for setting in ROW_LEVEL_COMPARE:
        g_, w_ = scheme(setting, GROUPED_SCHEME), scheme(setting, ROW_SCHEME)
        for t in targets:
            if setting != "baseline" and t == ser and not acc_mode:
                continue
            if t in g_.index and t in w_.index and min(g_.loc[t, "rule_fold_pairs"], w_.loc[t, "rule_fold_pairs"]) >= 20:
                a, b = g_.loc[t, "share_val_lift_gt1"], w_.loc[t, "share_val_lift_gt1"]
                verdict = "look better" if b - a > 0.05 else "look worse" if a - b > 0.05 else "give similar numbers"
                comps.append(f"for {t} ({setting}) row-level folds {verdict} ({pct(b)} vs {pct(a)} held-out lift > 1)")
    if acc_mode:
        out.append(f"- **Data unit:** every count is an accident ({acc['n_accident_groups']:,} development accidents, about "
                   f"{acc['rows_per_accident']:.1f} rows each). The cross-fit keeps each accident in one fold. "
                   + ("Compared with row-level folds (accidents ignored, comparison only): " + "; ".join(comps) + "."
                      if comps else ""))
    else:
        out.append(f"- **Data unit:** about {acc['rows_per_accident']:.1f} rows per accident (estimated), and rows of one "
                   "accident share its conditions and severity. The cross-fit therefore keeps each accident in one fold. "
                   + ("Compared with row-level folds (accidents ignored, comparison only): " + "; ".join(comps) + "." if comps else ""))
    if ser in grp.index and grp.loc[ser, "rule_fold_pairs"]:
        g = grp.loc[ser]
        msg = (f"- **Replication ({ser}, accident-grouped folds, {int(g['rule_fold_pairs'])} rule x fold pairs):** "
               f"{pct(g['share_val_lift_gt1'])} of the rules found without a fold still had lift > 1 on it, "
               f"{pct(g['share_val_raw_p05'])} had p < 0.05 there; median lift went from {g['median_disc_lift']:.2f} "
               f"(discovery) to {g['median_val_lift']:.2f} (held-out).")
        if ser in row.index and row.loc[ser, "rule_fold_pairs"]:
            w = row.loc[ser]
            msg += (f" With row-level folds (comparison only): {pct(w['share_val_lift_gt1'])}, {pct(w['share_val_raw_p05'])} "
                    f"and {w['median_disc_lift']:.2f} -> {w['median_val_lift']:.2f}.")
        out.append(msg)
    perm, sens = ctx.get("permutation"), ctx.get("sensitivity")
    if perm is not None and len(perm) and sens is not None:
        g = perm.groupby("setting")["n_rules"]
        real = sens[sens["target"] == ser].set_index("variant")["dev_rules"]
        parts = [f"`{k}` finds {real.get(k, 0)} rules on the real data and {g.mean()[k]:.1f} on average with a "
                 f"shuffled target ({(g.get_group(k) > 0).sum()}/{len(g.get_group(k))} shuffles give at least one)"
                 for k in PERMUTATION_SETTINGS if k in g.groups]
        msg = "- **Multiple testing:** " + "; ".join(parts) + "."
        ex = (ctx.get("extra_pairs") or {}).get("no_significance_filter")
        if ex and ex["extra"]["pairs"]:
            msg += (f" The rules added without a significance filter held up worse on held-out folds "
                    f"(lift > 1: {pct(ex['extra']['share_val_lift_gt1'])} vs {pct(ex['base']['share_val_lift_gt1'])} "
                    f"for baseline rules; raw p < 0.05: {pct(ex['extra']['share_val_raw_p05'])} vs "
                    f"{pct(ex['base']['share_val_raw_p05'])}).")
        out.append(msg)
    if fat:
        rf = dev[fat]["rules"]
        msg = f"- **{fat}:** {len(rf)} rule(s) with the config settings."
        if sens is not None and len(sens):
            s = sens[sens["target"] == fat].set_index("variant")

            def n(v):
                return int(s.loc[v, "dev_rules"]) if v in s.index else None
            mis = (ctx["assoc"].get("mis_overrides") or {}).get(fat)
            if mis is not None and n("single_minsup_0.002") is not None:
                msg += (f" Every {fat} threshold is the manual MIS {mis}, so MMS here equals a single min_support of "
                        f"{mis} ({n('single_minsup_0.002')} rule(s)); without the manual MIS: {n('no_manual_mis')}; "
                        f"single min_support 0.01: {n('single_minsup_0.01')}.")
            imp = dev[fat]["min_improvement_used"] / dev[fat]["meta"]["p_target"]
            if "improvement_scaled" in s.index:
                sc = s.loc["improvement_scaled"]
                msg += (f" The binding filter is min_improvement = {ctx['assoc']['min_improvement']}: at the {fat} base "
                        f"rate that is {imp:.2f} lift units (vs {dev[ser]['min_improvement_used'] / dev[ser]['meta']['p_target']:.2f} "
                        f"for {ser}). Scaled to the base rate it keeps {int(sc['dev_rules'])} rules; on held-out folds "
                        f"{pct_n(sc['cf_share_val_lift_gt1'], sc['cf_rule_fold_pairs'])} had lift > 1 and "
                        f"{pct(sc['cf_share_val_raw_p05'])} reached p < 0.05 "
                        f"(about {grp.loc[fat, 'validation_target_rows_per_fold']:.0f} {fat} {uw} per held-out fold)")
                w_ = scheme("improvement_scaled", ROW_SCHEME)
                if fat in w_.index and w_.loc[fat, "rule_fold_pairs"]:
                    msg += (f"; with row-level folds (comparison only) the same setting shows "
                            f"{pct(w_.loc[fat, 'share_val_lift_gt1'])} lift > 1")
                msg += "."
        out.append(msg)
    tc = ctx.get("tree_comparison")
    if tc is not None and len(tc):
        exact_in = tc[(tc["match_type"] == "exact") & tc["in_association_rules"]]
        part_in = tc[(tc["match_type"] == "'=' part only") & tc["in_association_rules"]]
        msg = f"- **Tree vs rules:** {len(exact_in)} of {len(tc)} Serious leaves of the final tree appear exactly as rules."
        if len(part_in):
            msg += " Wider '=' forms that are rules: " + ", ".join(f"`{k}`" for k in part_in["association_form"]) + "."
        best = tc.sort_values("leaf_serious_rate", ascending=False).iloc[0]
        if not best["in_association_rules"]:
            kept = best["found_in_variants"]
            msg += (f" The riskiest leaf, `{best['leaf_rule']}` ({int(best['leaf_n'])} rows, "
                    f"{best['leaf_serious_rate']:.0%} Serious), is not a rule: {best['reason_if_not']}"
                    + (f"; kept by: {kept}." if isinstance(kept, str) and kept else "."))
        out.append(msg)
    return out


# -----------------------------------------------------------------------------
# 6. Ana akis
# -----------------------------------------------------------------------------
def run(run_name: str | None = None, split_file=SPLIT_FILE, skip_sensitivity: bool = False,
        overwrite: bool = False, variants=None, n_permutations: int = N_PERMUTATIONS,
        allow_other_split: bool = False, unit: str = DEFAULT_UNIT) -> dict:
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS} (got {unit!r}).")
    run_name = DEFAULT_RUNS[unit] if run_name is None else run_name
    check_run_name(run_name)
    out = Path(C.OUTPUT_DIR) / run_name
    md_path = RESULTS_DIR / f"{run_name}.md"
    if (out.exists() or md_path.exists()) and not overwrite:
        raise FileExistsError(f"{out} or {md_path} already exists. Use a new --run-name "
                              "(or --overwrite for your own huseyin_ run).")
    t0 = time.time()

    # Once dogrula, sonra (gerekirse) eski ciktiyi sil
    raw_dev, dev_ids, outer, groups, split_info = load_development(split_file, allow_other_split)
    tree_name, tree_file = final_tree_files()
    if out.exists():
        shutil.rmtree(out)
    if md_path.exists():
        md_path.unlink()
    out.mkdir(parents=True)
    set_plot_style()
    print(f"Development rows: {len(raw_dev):,} | holdout rows NOT used: {split_info['n_holdout_not_used']:,}")

    variants = VARIANTS if variants is None else variants
    if skip_sensitivity:
        variants = [v for v in variants if v[0] == "baseline"]
    if variants[0][0] != "baseline":
        raise ValueError("The first variant must be 'baseline'.")

    data_cache = {"{}": prepare_data(raw_dev)}
    base_data = data_cache["{}"]
    n_folds = len(split_info["outer_folds"])
    gfolds = outer   # birincil: split v2'nin kaza bazli outer fold'lari
    rfolds = row_level_folds(base_data.df["severity_original"].astype(str).to_numpy(), n_folds,
                             C.RANDOM_STATE)   # sadece kiyas; split v2 gibi 3 sinifli siddete gore katmanli
    acc = accident_stats(raw_dev, groups, gfolds, rfolds)
    if acc["accidents_spanning_grouped_folds"]:
        raise ValueError("An accident spans two grouped folds; the split file is not accident-grouped.")
    print(f"Estimated accidents: {acc['n_accident_groups']:,} ({acc['rows_per_accident']:.2f} rows per accident)")
    units = check_units(groups, len(base_data.df)) if unit == "accident" else None
    print(f"Counting unit: {unit}")

    results, sens_rows, cf_fold_all, variant_rule_keys, sens_rules = {}, [], [], {}, []
    for name, desc, a_over, p_over in variants:
        t1 = time.time()
        assoc = association_settings(a_over)
        pkey = json.dumps(p_over, sort_keys=True)
        if pkey not in data_cache:
            data_cache[pkey] = prepare_data(raw_dev, p_over)
        data = data_cache[pkey]
        feats = select_features(data.feature_cols, assoc.get("features"), where="ASSOCIATION")
        mined = mine_targets(data.df, feats, assoc, units)
        if units is not None and a_over.get("min_improvement_lift") is not None:
            # Kaza modunda taban oranlari farkli: esik her hedef icin kaza taban oraniyla yeniden yazilir
            k_ = a_over["min_improvement_lift"]
            desc = (f"min_improvement = {k_} x accident base rate of each target ("
                    + ", ".join(f"{k_ * mined[t]['meta']['p_target']:.4f} for {t}" for t in mined) + ")")
        cf, folds_df = crossfit(data, feats, assoc, gfolds, units)
        targets = [target_name(c, v) for c, v in assoc["targets"]]
        ov = crossfit_overall(cf, folds_df, targets, n_folds)
        variant_rule_keys[name] = {t: set(mined[t]["rules"]["rule_key"]) if len(mined[t]["rules"]) else set()
                                   for t in targets}
        results[name] = {"mined": mined, "crossfit": cf, "folds": folds_df, "overall": ov,
                         "data": data, "feats": feats, "assoc": assoc}
        cf_fold_all.append(folds_df.assign(variant=name, scheme=GROUPED_SCHEME))
        for t in targets:
            r = mined[t]["rules"]
            o = ov.set_index("target").loc[t]
            base_keys, keys = variant_rule_keys["baseline"][t], variant_rule_keys[name][t]
            union = base_keys | keys
            sens_rows.append({
                "variant": name, "description": desc, "target": t,
                "dev_candidates": int(mined[t]["meta"]["candidates"]), "dev_rules": int(len(r)),
                "dev_productive": int(r["productive"].sum()) if len(r) else 0,
                "dev_median_lift": float(r["lift"].median()) if len(r) else np.nan,
                "dev_max_lift": float(r["lift"].max()) if len(r) else np.nan,
                "dev_top_rule": r["antecedent"].iloc[0] if len(r) else "",
                "overlap_with_baseline": len(base_keys & keys) / len(union) if union else np.nan,
                "cf_rules_per_fold_mean": o["rules_per_fold_mean"], "cf_rule_fold_pairs": o["rule_fold_pairs"],
                "cf_distinct_rules": o["distinct_rules"], "cf_rules_found_in_all_folds": o["rules_found_in_all_folds"],
                "cf_share_val_lift_gt1": o["share_val_lift_gt1"],
                "cf_share_val_lift_ge_min_lift": o["share_val_lift_ge_min_lift"],
                "cf_share_val_raw_p05": o["share_val_raw_p05"],
                "cf_share_val_significant_BH": o["share_val_significant_BH"],
                "cf_median_disc_lift": o["median_disc_lift"], "cf_median_val_lift": o["median_val_lift"]})
            if len(r):
                sens_rules.append(r[["antecedent", "consequent", "n_conditions", "support", "confidence", "lift",
                                     "count_X", "count_XT", "p_value", "p_adj_BH", "productive_p_max"]]
                                  .assign(variant=name, target=t))
        print(f"  [{name}] " + " | ".join(f"{t}: {len(mined[t]['rules'])} rules" for t in targets)
              + f"  ({time.time() - t1:.0f} s)")

    # --- Referans ayar (baseline) ---
    base = results["baseline"]
    assoc, mined, cf, data, feats = base["assoc"], base["mined"], base["crossfit"], base["data"], base["feats"]
    targets = [target_name(c, v) for c, v in assoc["targets"]]
    # Kiyas: ayni ayarlar, satir bazli (kazalari gozetmeyen) fold'lar
    overall_parts, cf_row = [], None
    for name in [n for n in ROW_LEVEL_COMPARE if n in results]:
        rr = results[name]
        cf_r, fd_r = crossfit(rr["data"], rr["feats"], rr["assoc"], rfolds, units)
        overall_parts += [rr["overall"].assign(setting=name, scheme=GROUPED_SCHEME),
                          crossfit_overall(cf_r, fd_r, targets, n_folds).assign(setting=name, scheme=ROW_SCHEME)]
        cf_fold_all.append(fd_r.assign(variant=name, scheme=ROW_SCHEME))
        if name == "baseline":
            cf_row = cf_r
    overall = pd.concat(overall_parts, ignore_index=True)
    pooled = pooled_by_rule(cf)
    # Kaza modunda kural tablosuna ayni kuralin satir bazli olculeri de eklenir (sadece kiyas)
    row_cols = ["rows_X", "rows_XT", "row_confidence", "row_lift", "row_p_value"] if unit == "accident" else []
    for t in targets:
        r = mined[t]["rules"]
        cols = OUT_COLS + ["accidents_X", "accidents_XT"] + row_cols + [
            "productive_p_max", "productive", "folds_found", "heldout_lift_min", "heldout_lift_median",
            "heldout_lift_max"]
        if len(r):
            col, value = t.split("=", 1)
            tv = (data.df[col].astype(str) == value).to_numpy()
            p = pooled[pooled["target"] == t].set_index("rule_key")
            if unit == "accident":
                ev = evaluate_rules(data.df, r["item_pairs"], tv)   # ayni kurallarin satir bazli olculeri
                r = r.assign(accidents_X=r["count_X"].to_numpy(), accidents_XT=r["count_XT"].to_numpy(),
                             rows_X=ev["count_X"].to_numpy(), rows_XT=ev["count_XT"].to_numpy(),
                             row_confidence=ev["confidence"].to_numpy(), row_lift=ev["lift"].to_numpy(),
                             row_p_value=ev["p_value"].to_numpy())
            else:
                ev = evaluate_rules(data.df, r["item_pairs"], tv, groups)
                r = r.assign(accidents_X=ev["accidents_X"].to_numpy(), accidents_XT=ev["accidents_XT"].to_numpy())
            r = r.assign(folds_found=r["rule_key"].map(p["folds_found"]).fillna(0).astype(int),
                         heldout_lift_min=r["rule_key"].map(p["heldout_lift_min"]),
                         heldout_lift_median=r["rule_key"].map(p["heldout_lift_median"]),
                         heldout_lift_max=r["rule_key"].map(p["heldout_lift_max"]))
            mined[t]["rules"] = r
            label = "development set, accidents" if unit == "accident" else "development set"
            _plot_top_rules(r.head(15), f"{t} ({label})", out / "figures" / f"top_rules_{safe_name(t)}.png")
        save_csv(r[cols] if len(r) else pd.DataFrame(columns=cols), out / f"dev_rules_{safe_name(t)}.csv")
    save_csv(pd.concat([cf.assign(scheme=GROUPED_SCHEME), cf_row.assign(scheme=ROW_SCHEME)],
                       ignore_index=True), out / "crossfit_rules.csv")
    save_csv(pooled, out / "crossfit_rule_stability.csv")
    # Kaza modunda hedef sayilari kaza sayisidir: sutun adlari buna gore (satir modu degismez)
    unit_cols = (lambda df: df.rename(columns=lambda c: c.replace("validation_target_rows", "validation_target_accidents"))) \
        if unit == "accident" else (lambda df: df)
    save_csv(unit_cols(pd.concat(cf_fold_all, ignore_index=True)), out / "crossfit_fold_summary.csv")
    save_csv(unit_cols(overall), out / "crossfit_overall.csv")
    save_csv(pd.DataFrame({"row_id": dev_ids, "accident_group": groups, "grouped_fold": gfolds,
                           "row_level_fold": rfolds}), out / "development_folds.csv")
    plot_crossfit_lift(cf, targets, out / "figures" / "crossfit_lift.png", "accident-grouped folds")

    sens = pd.DataFrame(sens_rows)
    perm, extra = None, {}
    if len(variants) > 1:
        save_csv(sens, out / "sensitivity_summary.csv")
        save_csv(pd.concat(sens_rules, ignore_index=True), out / "sensitivity_rules.csv")
        for t in targets:
            plot_sensitivity(sens, t, out / "figures" / f"sensitivity_{safe_name(t)}.png", n_folds)
        overrides = {n: a for n, _, a, p in variants if n in PERMUTATION_SETTINGS and not p}
        if n_permutations and overrides:
            t1 = time.time()
            perm = permutation_null(base_data, feats, overrides, n_permutations, C.RANDOM_STATE, units)
            save_csv(perm, out / "permutation_null.csv")
            print(f"  [permutation] {n_permutations} shuffles x {len(overrides)} settings ({time.time() - t1:.0f} s)")
        for name in ("raw_p_no_bh", "no_significance_filter"):
            if name in results:
                extra[name] = extra_rule_pairs(results[name]["crossfit"], cf, targets[0])
        if extra:
            save_csv(pd.DataFrame([{"setting": "baseline rules", **next(iter(extra.values()))["base"]}]
                                  + [{"setting": k, **v["extra"]} for k, v in extra.items()]),
                     out / "extra_rule_pairs.csv")

    if unit == "row":
        tree_cmp, tree_name, tree_feats, tree_skip = compare_with_tree(data, mined, assoc, variant_rule_keys)
    else:   # agac yapraklari satir sayar; karsilastirma satir bazli kosuda yapilir
        tree_cmp, tree_feats = None, []
        tree_skip = (f"this run counts accidents, while the tree's leaves count rows; the tree comparison is part of the "
                     f"row-level run (`{DEFAULT_RUNS['row']}`).")
    if tree_cmp is not None:
        save_csv(tree_cmp, out / "tree_vs_association.csv")
    else:
        print(f"  [tree] comparison skipped: {tree_skip}")
    ser = targets[0]
    rule_feats = sorted({it.split("=", 1)[0] for k in variant_rule_keys["baseline"][ser] for it in k.split(" AND ")})
    fat_acc = None
    if len(targets) > 1:
        col, value = targets[1].split("=", 1)
        fat_acc = int(np.unique(groups[(data.df[col].astype(str) == value).to_numpy()]).size)
    # Hedef satir ve kaza sayilari (raporda iki birim birlikte verilir)
    target_counts = {}
    for t in targets:
        col, value = t.split("=", 1)
        tv = (data.df[col].astype(str) == value).to_numpy()
        target_counts[t] = {"rows": int(tv.sum()), "accidents": int(np.unique(groups[tv]).size)}

    ctx = {"run_name": run_name, "unit": unit, "target_counts": target_counts,
           "assoc": assoc, "split_info": split_info, "accidents": acc, "targets": targets,
           "n_folds": n_folds, "dev_mined": mined, "crossfit_overall": overall, "crossfit_folds": base["folds"],
           "sensitivity": sens if len(variants) > 1 else None, "permutation": perm, "n_permutations": n_permutations,
           "extra_pairs": extra, "tree_comparison": tree_cmp, "tree_name": tree_name, "tree_features": tree_feats,
           "tree_skip_reason": tree_skip,
           "rule_features": rule_feats, "features": feats, "n_items": mined[ser]["n_items"], "top_n_md": 20,
           "fatal_accidents": fat_acc}
    ctx["findings"] = findings_text(ctx)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(build_markdown(ctx), encoding="utf-8")

    versions = {p: importlib.metadata.version(p) for p in ["pandas", "numpy", "scipy", "scikit-learn", "matplotlib"]}
    write_json(out / "experiment_config.json", {
        "run_name": run_name, "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0], "versions": versions, "git": git_state(), "split": split_info,
        "unit": {"name": unit, "definition": UNIT_DEFINITIONS[unit]},
        "target_counts": target_counts,
        "accidents": {"key_columns": ACCIDENT_KEY, "source": "accident_id column of the split file", **acc},
        "grouped_folds": {"method": "outer_fold of the shared split v2 (StratifiedGroupKFold by accident_id, "
                                    "strata = 3-class severity)", "n_splits": n_folds},
        "row_level_folds_comparison_only": {"method": "StratifiedKFold(shuffle=True) on the 3-class severity",
                                            "n_splits": n_folds, "random_state": C.RANDOM_STATE},
        "tree_comparison": {"done": tree_cmp is not None, "skip_reason": tree_skip},
        "association_settings": assoc, "preprocessing_settings": preprocessing_settings(),
        "features_used": feats, "n_items": mined[ser]["n_items"], "dropped_columns": data.report["dropped_columns"],
        "variants": [{"name": n, "description": d, "association_overrides": a, "preprocessing_overrides": p}
                     for n, d, a, p in variants],
        "permutations": {"n": n_permutations, "settings": PERMUTATION_SETTINGS, "seed_start": C.RANDOM_STATE},
        "final_tree": tree_name,
        "source_hashes": {n: sha256_file(ROOT / n) for n in
                          ["config.py", "requirements.txt", "src/association.py", "src/preprocessing.py",
                           "src/utils.py", "src/data_loader.py", "experiments/ece_evaluation.py",
                           "experiments/accident_split_v2.py",
                           "experiments/huseyin_association_rules.py", "experiments/azra_final_candidate.json",
                           tree_file.relative_to(ROOT).as_posix()]}})
    print(f"\nDone in {time.time() - t0:.0f} s -> {out}\nSummary: {md_path}")
    return {"out": out, "md": md_path, "results": results, "sensitivity": sens, "tree": tree_cmp,
            "overall": overall, "permutation": perm}


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    ap = argparse.ArgumentParser(description="Huseyin: association rules on the development set")
    ap.add_argument("--unit", choices=UNITS, default=DEFAULT_UNIT,
                    help="counting unit: accident (default) or row (the earlier row-level results)")
    ap.add_argument("--run-name", default=None,
                    help=f"must start with huseyin_ (default: {DEFAULT_RUNS['accident']} for --unit accident, "
                         f"{DEFAULT_RUNS['row']} for --unit row)")
    ap.add_argument("--split-file", default=str(SPLIT_FILE))
    ap.add_argument("--allow-other-split", action="store_true",
                    help="accept a split other than ece_shared_split_v2 (it must still pass split_v2.load_plan)")
    ap.add_argument("--skip-sensitivity", action="store_true", help="baseline only (no sensitivity or permutations)")
    ap.add_argument("--permutations", type=int, default=N_PERMUTATIONS, help="shuffled-target repeats (0 = off)")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run with the same name")
    a = ap.parse_args()
    run(a.run_name, Path(a.split_file), a.skip_sensitivity, a.overwrite, n_permutations=a.permutations,
        allow_other_split=a.allow_other_split, unit=a.unit)
