"""huseyin_association_holdout_v2.py - Donuk birliktelik kurallarinin holdout'ta TEK SEFERLIK dogrulamasi
=======================================================================================================
On kayit (sonuclari gormeden yazildi, sonra degistirilmez):
  * Kurallar huseyin_association_rules.py'nin kaza bazli run'indan (outputs/huseyin_association_v2_accident/)
    oldugu gibi alinir: 22 "X -> Serious" kurali (9'u "guclu": productive ve 5 fold'un en az 4'unde bulunmus)
    ve 1 "X -> Fatal injury" kurali. Hicbir kural eklenmez, cikarilmaz, esik degistirilmez.
  * Holdout (split v2: 2.463 satir / 1.302 kaza) burada yalnizca OLCUM icin kullanilir; sonuca bakilip
    kural, ayar ya da model secilmez. Holdout'un tek "secim" kullanimi ileride final modelin bir kez
    raporlanmasidir; bu script ona hicbir bilgi tasimaz.
  * Sayim development ile aynidir (kaza bazli): kaza X'i icerir <=> en az bir satiri X'in butun kosullarini
    tasir; kaza Serious <=> en az bir satiri Serious/Fatal; lift = P(Serious | X) / P(Serious), holdout icinde.
  * Onisleme (eksik orani yuksek sutun atma, eksik doldurma, nadir kategori birlestirme) development'ta
    fit edilir (ece_evaluation.FoldPreprocessor) ve holdout'a aynen uygulanir; holdout'tan bir sey ogrenilmez.
  * Birincil ozet (onceden belirlenmis): kurallarin yuzde kacinda holdout lift'i > 1, development lift'i ile
    holdout lift'inin medyanlari. Ikincil: her kural icin kaza bootstrap'i (2.000) ile %95 guven araligi,
    tek yonlu Fisher p, ve kuralin tek basina "Number_of_vehicles_involved=1" kuralindan fazlasini verip
    vermedigi (holdout confidence > tek arac kuralinin confidence'i). Holdout'ta ~1.300 kaza var; tek tek
    kurallar kucuk gruplara dayanir, sonuc toplu okunmalidir.

Calistirma (proje klasorunden, bir kez):
    python experiments/huseyin_association_holdout_v2.py
Cikti klasoru varsa script durur (tek seferlik). --force yalnizca ayni donuk olcumu yeniden uretmek icindir
(or. cokme sonrasi); sonuclar deterministiktir (sabit tohum).

Ciktilar:
    outputs/huseyin_association_holdout_v2/   -> holdout_rules.csv, summary.json
    experiments/results/huseyin_association_holdout_v2.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

import config as C  # noqa: E402
import experiments.accident_split_v2 as split_v2  # noqa: E402
import experiments.ece_evaluation as ece  # noqa: E402
import experiments.huseyin_association_rules as AR  # noqa: E402
from src.data_loader import load_raw  # noqa: E402
from src.preprocessing import make_target  # noqa: E402

RULES_DIR = ROOT / "outputs" / "huseyin_association_v2_accident"
RULE_FILES = {"target=Serious": "dev_rules_target_Serious.csv",
              "severity_original=Fatal injury": "dev_rules_severity_original_Fatal_injury.csv"}
OUT_DIR = ROOT / "outputs" / "huseyin_association_holdout_v2"
REPORT = ROOT / "experiments" / "results" / "huseyin_association_holdout_v2.md"
N_BOOT = 2000
SEED = 20261213
STRONG_MIN_FOLDS = 4
NV1 = (("Number_of_vehicles_involved", "1"),)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_antecedent(text: str):
    pairs = tuple(tuple(part.split("=", 1)) for part in text.split(" AND "))
    if any(len(p) != 2 for p in pairs):
        raise ValueError(f"Cannot parse antecedent: {text}")
    return pairs


def load_frozen_rules():
    cfg = json.loads((RULES_DIR / "experiment_config.json").read_text(encoding="utf-8"))
    if cfg["split"]["split_sha256_lf"] != AR.EXPECTED_SPLIT_SHA256 or cfg["unit"]["name"] != "accident":
        raise ValueError("Frozen rules do not come from the accident-level run on split v2.")
    rules = []
    for tname, fname in RULE_FILES.items():
        df = pd.read_csv(RULES_DIR / fname)
        if not (df["consequent"] == tname).all():
            raise ValueError(f"{fname}: unexpected consequent.")
        df = df.assign(target=tname, item_pairs=df["antecedent"].map(parse_antecedent),
                       strong=df["productive"].astype(bool) & (df["folds_found"] >= STRONG_MIN_FOLDS))
        rules.append(df)
    return pd.concat(rules, ignore_index=True), cfg, {f: sha256(RULES_DIR / f) for f in RULE_FILES.values()}


def load_both_partitions():
    """Ham veri + split v2 (hash ve load_plan ile dogrulanir). development ve holdout satirlari ayri doner."""
    split_path = AR.SPLIT_FILE
    if split_v2.sha256_lf(split_path) != AR.EXPECTED_SPLIT_SHA256:
        raise ValueError("splits.csv is not the team's shared split v2.")
    locked = ece.load_settings()
    raw = load_raw(locked["DATA_PATH"], locked["TARGET_COLUMN"]).reset_index(drop=True)
    plan = split_v2.load_plan(split_path, raw, locked)
    parts = {}
    for name in ("development", "holdout"):
        m = (plan["partition"] == name).to_numpy()
        ids = plan.loc[m, "accident_id"].to_numpy()
        if np.any(np.diff(ids) < 0):
            raise ValueError("accident_id must be non-decreasing within a partition.")
        parts[name] = (raw.loc[m].reset_index(drop=True), np.unique(ids, return_inverse=True)[1])
    return parts, locked


def targets_for(raw_part: pd.DataFrame, locked: dict) -> dict:
    sev = raw_part[locked["TARGET_COLUMN"]].astype(str)
    serious = make_target(raw_part[locked["TARGET_COLUMN"]], C.TARGET_MODE, C.TARGET_MAPPING).astype(str)
    return {"target=Serious": (serious == "Serious").to_numpy(),
            "severity_original=Fatal injury": (sev == "Fatal injury").to_numpy()}


def accident_matrix(df: pd.DataFrame, item_pairs_list, units: np.ndarray) -> np.ndarray:
    """(kaza x kural) bool: kazanin en az bir satiri kuralin butun kosullarini tasiyor mu?"""
    starts = AR.unit_starts(units)
    cols = []
    for pairs in item_pairs_list:
        mask = np.ones(len(df), dtype=bool)
        for f, v in pairs:
            mask &= (df[f].astype(str) == v).to_numpy()
        cols.append(AR.unit_any(mask, starts))
    return np.column_stack(cols)


def bootstrap_lift_ci(X: np.ndarray, t: np.ndarray, n_boot: int, rng) -> np.ndarray:
    """Kaza bootstrap'i: kazalar yeniden ornneklenir, lift = P(T|X)/P(T). Doner (kural x 2) [%2.5, %97.5]."""
    n = len(t)
    Xi, ti = X.astype(np.int32), t.astype(np.int32)
    lifts = np.full((n_boot, X.shape[1]), np.nan)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        nX = w @ Xi
        nXT = (w * ti) @ Xi
        pT = (w @ ti) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            lifts[b] = (nXT / nX) / pT
    return np.nanpercentile(lifts, [2.5, 97.5], axis=0).T


def run(force: bool = False) -> None:
    if OUT_DIR.exists() and not force:
        raise SystemExit(f"{OUT_DIR.relative_to(ROOT)} already exists: this holdout check is one-time. "
                         "Use --force only to regenerate the same frozen evaluation.")
    rules, rules_cfg, rule_hashes = load_frozen_rules()
    parts, locked = load_both_partitions()
    raw_dev, units_dev = parts["development"]
    raw_hold, units_hold = parts["holdout"]

    # Onisleme: development'ta fit, holdout'a aynen uygula. Association run'inin onislemesiyle ayni mi kontrol et.
    if AR.preprocessing_settings() != locked["PREPROCESSING"]:
        raise ValueError("Association preprocessing differs from the locked preprocessing.")
    prep = ece.FoldPreprocessor(locked).fit(raw_dev)
    dev_df, hold_df = prep.transform(raw_dev), prep.transform(raw_hold)
    ref = AR.prepare_data(raw_dev).df
    pd.testing.assert_frame_equal(dev_df.reset_index(drop=True),
                                  ref[prep.columns_].astype(str).reset_index(drop=True), check_dtype=False)
    missing = sorted({f for pairs in rules["item_pairs"] for f, _ in pairs} - set(hold_df.columns))
    if missing:
        raise ValueError(f"Rule features missing after preprocessing: {missing}")

    t_dev, t_hold = targets_for(raw_dev, locked), targets_for(raw_hold, locked)
    rng = np.random.default_rng(SEED)
    rows = []
    for tname, grp in rules.groupby("target", sort=False):
        pairs = list(grp["item_pairs"]) + [NV1]
        # 1) Butunluk: development'ta yeniden sayim donuk CSV ile ayni olmali.
        ev_dev = AR.evaluate_rules(dev_df, pairs, t_dev[tname], units=units_dev)
        if not (np.array_equal(ev_dev["count_X"].to_numpy()[:-1], grp["count_X"].to_numpy())
                and np.array_equal(ev_dev["count_XT"].to_numpy()[:-1], grp["count_XT"].to_numpy())):
            raise ValueError(f"{tname}: development recount does not match the frozen rules.")
        # 2) Holdout olcumu
        ev = AR.evaluate_rules(hold_df, pairs, t_hold[tname], units=units_hold)
        t_acc = AR.unit_any(t_hold[tname], AR.unit_starts(units_hold))
        X = accident_matrix(hold_df, pairs, units_hold)
        if not np.array_equal(X.sum(0), ev["count_X"].to_numpy()):
            raise ValueError("Accident matrix does not match evaluate_rules.")
        ci = bootstrap_lift_ci(X, t_acc, N_BOOT, rng)
        nv1_conf = float(ev["confidence"].iloc[-1])
        nv1_ci = ci[-1]
        for i, (_, r) in enumerate(grp.iterrows()):
            rows.append({
                "target": tname, "antecedent": r["antecedent"], "n_conditions": int(r["n_conditions"]),
                "strong": bool(r["strong"]), "productive": bool(r["productive"]),
                "folds_found": int(r["folds_found"]),
                "dev_accidents_X": int(r["count_X"]), "dev_accidents_XT": int(r["count_XT"]),
                "dev_confidence": float(r["confidence"]), "dev_lift": float(r["lift"]),
                "dev_heldout_lift_median": r["heldout_lift_median"],
                "hold_N": int(ev["N"].iloc[i]), "hold_n_target": int(ev["n_target"].iloc[i]),
                "hold_accidents_X": int(ev["count_X"].iloc[i]), "hold_accidents_XT": int(ev["count_XT"].iloc[i]),
                "hold_confidence": float(ev["confidence"].iloc[i]), "hold_lift": float(ev["lift"].iloc[i]),
                "hold_lift_ci_low": float(ci[i, 0]), "hold_lift_ci_high": float(ci[i, 1]),
                "hold_p_value": float(ev["p_value"].iloc[i]),
                "hold_nv1_confidence": nv1_conf,
                "hold_beats_nv1": bool(ev["confidence"].iloc[i] > nv1_conf) if r["antecedent"] != "Number_of_vehicles_involved=1" else np.nan,
            })
        rows_nv1 = {"target": tname, "N": int(ev["N"].iloc[-1]), "n_target": int(ev["n_target"].iloc[-1]),
                    "nv1_accidents": int(ev["count_X"].iloc[-1]), "nv1_confidence": nv1_conf,
                    "nv1_lift": float(ev["lift"].iloc[-1]), "nv1_lift_ci": [float(nv1_ci[0]), float(nv1_ci[1])]}
        rows.append({"_nv1": rows_nv1})
    nv1_info = [r.pop("_nv1") for r in rows if "_nv1" in r]
    res = pd.DataFrame([r for r in rows if r])

    def summarise(d: pd.DataFrame) -> dict:
        others = d[d["antecedent"] != "Number_of_vehicles_involved=1"]
        return {"n_rules": int(len(d)),
                "share_hold_lift_gt_1": float((d["hold_lift"] > 1).mean()),
                "n_hold_lift_gt_1": int((d["hold_lift"] > 1).sum()),
                "n_ci_low_gt_1": int((d["hold_lift_ci_low"] > 1).sum()),
                "median_dev_lift": float(d["dev_lift"].median()),
                "median_dev_heldout_fold_lift": float(d["dev_heldout_lift_median"].median()),
                "median_hold_lift": float(d["hold_lift"].median()),
                "n_beats_nv1": int(others["hold_beats_nv1"].astype(bool).sum()), "n_vs_nv1": int(len(others)),
                "min_hold_accidents_X": int(d["hold_accidents_X"].min()),
                "max_hold_accidents_X": int(d["hold_accidents_X"].max())}

    ser = res[res["target"] == "target=Serious"]
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "one_time_holdout_check": True,
        "frozen_rules_dir": RULES_DIR.relative_to(ROOT).as_posix(),
        "frozen_rule_sha256": rule_hashes, "frozen_rules_git_head": rules_cfg["git"]["head"],
        "split_sha256_lf": AR.EXPECTED_SPLIT_SHA256, "n_boot": N_BOOT, "seed": SEED,
        "holdout_rows": int(len(raw_hold)), "holdout_accidents": int(units_hold.max() + 1),
        "nv1": nv1_info,
        "serious_all": summarise(ser), "serious_strong": summarise(ser[ser["strong"]]),
        "fatal": res[res["target"] != "target=Serious"].drop(columns=["hold_beats_nv1"]).to_dict(orient="records"),
    }

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    res.to_csv(OUT_DIR / "holdout_rules.csv", index=False, float_format="%.6g")
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    REPORT.write_text(build_markdown(summary, res), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


def build_markdown(s: dict, res: pd.DataFrame) -> str:
    a, st = s["serious_all"], s["serious_strong"]
    nv1 = {d["target"]: d for d in s["nv1"]}
    ns = nv1["target=Serious"]
    f = s["fatal"][0]
    nf = nv1["severity_original=Fatal injury"]
    pct = lambda x: f"%{100 * x:.0f}"  # noqa: E731
    L = [
        "# Birliktelik kurallari: holdout'ta tek seferlik dogrulama (split v2, kaza bazli)",
        "",
        "Script uretir: `experiments/huseyin_association_holdout_v2.py`. Kurallar development'ta bulunup "
        "donduruldu (`outputs/huseyin_association_v2_accident/`); holdout'ta sadece olculdu, hicbir kural "
        "degistirilmedi ve bu sonuca gore hicbir secim yapilmayacak.",
        "",
        f"Holdout: {s['holdout_rows']:,} satir / {s['holdout_accidents']:,} kaza; ciddi (Serious+Fatal) kaza orani "
        f"{ns['n_target'] / ns['N']:.3f} ({ns['n_target']} kaza).".replace(",", "."),
        "",
        "## Kisaca",
        "",
        f"- **Serious kurallari (22):** holdout lift'i 1'in ustunde olan kural {a['n_hold_lift_gt_1']}/{a['n_rules']} "
        f"({pct(a['share_hold_lift_gt_1'])}). Medyan lift: development {a['median_dev_lift']:.2f} -> "
        f"development held-out fold'lari {a['median_dev_heldout_fold_lift']:.2f} -> holdout {a['median_hold_lift']:.2f}.",
        f"- **Guclu kurallar (9):** {st['n_hold_lift_gt_1']}/{st['n_rules']} kuralda holdout lift'i > 1; medyan lift "
        f"development {st['median_dev_lift']:.2f} -> holdout {st['median_hold_lift']:.2f}.",
        f"- **%95 guven araligi 1'in tamamen ustunde:** 22 kuralin {a['n_ci_low_gt_1']} tanesinde "
        f"(guclu 9 kuralin {st['n_ci_low_gt_1']} tanesinde). Holdout kucuk: kurallar "
        f"{a['min_hold_accidents_X']}-{a['max_hold_accidents_X']} kazaya dayaniyor.",
        f"- **Tek arac (Number_of_vehicles_involved=1) tek basina:** holdout'ta {ns['nv1_accidents']} kaza, ciddi orani "
        f"{ns['nv1_confidence']:.3f}, lift {ns['nv1_lift']:.2f} (%95 GA {ns['nv1_lift_ci'][0]:.2f}-{ns['nv1_lift_ci'][1]:.2f}). "
        f"Diger {a['n_vs_nv1']} kuralin {a['n_beats_nv1']} tanesinde ciddi orani bundan yuksek, "
        f"{a['n_vs_nv1'] - a['n_beats_nv1']} tanesinde degil. Holdout'ta net tekrar eden sinyal tek arac kazasi; "
        "ek kosullarin katkisi holdout'ta acik degil.",
        f"- **Fatal kurali** ({f['antecedent']}): development lift {f['dev_lift']:.2f}, holdout'ta "
        f"{f['hold_accidents_X']} kazanin {f['hold_accidents_XT']} tanesi olumlu (holdout'ta toplam {nf['n_target']} "
        f"olumlu kaza), lift {f['hold_lift']:.2f} (%95 GA {f['hold_lift_ci_low']:.2f}-{f['hold_lift_ci_high']:.2f}). "
        "Yon ayni ama sayi cok kucuk; guclu bir yorum yapilamaz.",
        "",
        "## Kural bazinda (sadece kayit icin; toplu okunmali)",
        "",
        "| kural | guclu | dev kaza n(X) | dev lift | holdout n(X) | holdout ciddi | holdout lift | %95 GA |",
        "|---|:-:|--:|--:|--:|--:|--:|--|",
    ]
    for _, r in res.iterrows():
        L.append(f"| {r['antecedent']} -> {r['target'].split('=', 1)[1]} | {'evet' if r['strong'] else ''} | "
                 f"{r['dev_accidents_X']} | {r['dev_lift']:.2f} | {r['hold_accidents_X']} | {r['hold_accidents_XT']} | "
                 f"{r['hold_lift']:.2f} | {r['hold_lift_ci_low']:.2f}-{r['hold_lift_ci_high']:.2f} |")
    L += ["", "Not: kurallar birbiriyle cok ortusur (neredeyse hepsi tek arac kazalarini kapsar); 22 kural 22 bagimsiz "
          "kanit degildir. Guven araliklari kaza bootstrap'iyla (2.000 tekrar) hesaplandi.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="regenerate the same frozen evaluation")
    run(ap.parse_args().force)
