"""
main.py - Projenin tum adimlarini calistirir.
==============================================

Komut satirindan:
    python main.py                                  # tum adimlar
    python main.py --steps eda preprocess           # sadece secilen adimlar
    python main.py --steps classify --run-name depth_test
    python main.py --list-steps
    python main.py --compare                        # sadece deneyleri karsilastir

Ciktilar:
    outputs/<run>/report.html          -> bu deneyin tum sonuclari ve ayarlari (tarayicida acin)
    outputs/<run>/<adim>/step_config.json -> o adimin calistigi ayarlar
    outputs/runs_comparison.html       -> tum deneylerin yan yana karsilastirmasi

Adimlar (sirasiyla):
    eda         -> Ham veri uzerinde tanimlayici istatistikler          outputs/<run>/01_eda/
    preprocess  -> Onisleme ve islenmis veri                             outputs/<run>/02_preprocessing/
    classify    -> Karar agaclari (CART, C4.5) + CV + kurallar           outputs/<run>/03_classification/
    cluster     -> K-modes ve hiyerarsik kumeleme                        outputs/<run>/04_clustering/
    rules       -> Apriori birliktelik kurallari (+ kume bazli kurallar) outputs/<run>/05_association/

Python / Jupyter icinden (parametreleri config.py'yi degistirmeden denemek icin):
    from main import run
    run(steps=["classify"], run_name="no_imbalance",
        overrides={"CLASSIFICATION": {"imbalance_method": "none"}})

Not: Onisleme her calistirmada hafizada yeniden yapilir (1-2 saniye), bu yuzden
her adim tek basina da calistirilabilir.
"""
from __future__ import annotations

import argparse
import sys
import time

import config as C
from src.association import run_association
from src.classification import run_classification
from src.clustering import run_clustering
from src.data_loader import load_raw
from src.eda import run_eda
from src.preprocessing import preprocess, save_preprocessing_outputs
from src.reporting import (STEP_DIRS, _same_data_settings, build_report, compare_runs, load_step_config,
                           save_step_config)
from src.utils import deep_merge, ensure_dir, header, log

STEPS = ["eda", "preprocess", "classify", "cluster", "rules"]
SETTING_NAMES = ["DATA_PATH", "OUTPUT_DIR", "RUN_NAME", "RANDOM_STATE", "TARGET_COLUMN", "FEATURE_GROUPS", "TARGET_MODE",
                 "TARGET_MAPPING", "POSITIVE_CLASS", "PREPROCESSING", "EDA", "CLASSIFICATION", "CLUSTERING",
                 "ASSOCIATION"]


def load_settings(overrides: dict | None = None) -> dict:
    """config.py'deki ayarlari okur; overrides verilirse ustune yazar."""
    base = {name: getattr(C, name) for name in SETTING_NAMES}
    return deep_merge(base, overrides or {})


def run(steps=None, run_name: str | None = None, overrides: dict | None = None) -> dict:
    steps = list(steps or STEPS)
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"Bilinmeyen adim(lar): {unknown}. Gecerli adimlar: {STEPS}")
    S = load_settings(overrides)
    run_name = run_name or S["RUN_NAME"]
    out = ensure_dir(S["OUTPUT_DIR"] / run_name)
    header(f"RUN: {run_name}  |  steps: {', '.join(steps)}  |  outputs: {out}")
    t0 = time.time()
    results = {}

    raw = load_raw(S["DATA_PATH"], S["TARGET_COLUMN"])

    if "eda" in steps:
        results["eda"] = run_eda(raw, S["TARGET_COLUMN"], S["PREPROCESSING"]["hidden_missing_tokens"],
                                 S["EDA"], out / "01_eda")
        save_step_config(out, "eda", S, run_name)

    data = preprocess(raw, S["TARGET_COLUMN"], S["TARGET_MODE"], S["TARGET_MAPPING"], S["PREPROCESSING"])
    results["data"] = data
    if "preprocess" in steps:
        header("PREPROCESSING")
        save_preprocessing_outputs(data, out / "02_preprocessing")
        save_step_config(out, "preprocess", S, run_name)
    else:
        log(f"Preprocessing done in memory: {len(data.df):,} rows, {len(data.feature_cols)} features")

    if "classify" in steps:
        results["classification"] = run_classification(
            data, S["CLASSIFICATION"], S["POSITIVE_CLASS"], S["TARGET_MODE"], S["RANDOM_STATE"],
            out / "03_classification")
        save_step_config(out, "classify", S, run_name)

    cluster_labels = None
    if "cluster" in steps:
        res = run_clustering(data, S["CLUSTERING"], S["POSITIVE_CLASS"], S["RANDOM_STATE"], out / "04_clustering")
        results["clustering"] = res
        cluster_labels = res["kmodes_labels"]
        save_step_config(out, "cluster", S, run_name,
                         extra={"k_final_chosen": res["k_final"], "features_used": res["features"]})

    if "rules" in steps:
        labels_source = "cluster step of this call" if cluster_labels is not None else None
        if cluster_labels is None and S["ASSOCIATION"].get("per_cluster"):
            cluster_labels = _load_cluster_labels(out, S, len(data.df))
            labels_source = "saved 04_clustering results of this run" if cluster_labels is not None else None
        results["association"] = run_association(data, S["ASSOCIATION"], out / "05_association", cluster_labels)
        save_step_config(out, "rules", S, run_name, extra={"per_cluster_labels_from": labels_source})

    report = build_report(out)
    comparison = compare_runs(S["OUTPUT_DIR"])
    header(f"DONE in {time.time() - t0:.0f} s  ->  {out}")
    log(f"  Run report (open in a browser): {report}")
    if comparison:
        log(f"  All runs compared:              {comparison}")
    return results


def _load_cluster_labels(run_dir, S, n_rows):
    """'rules' adimi tek basina calistirilirsa, ayni run'in onceki kumeleme sonucunu kullanir.
    Kumeleme farkli onisleme ayarlariyla yapildiysa etiketler kullanilmaz."""
    import pandas as pd
    path = run_dir / STEP_DIRS["cluster"] / "cluster_labels_kmodes.csv"
    if not path.exists():
        log("  (per-cluster rules skipped: run the 'cluster' step first for this run name)")
        return None
    current = {"TARGET_MODE": S["TARGET_MODE"], "PREPROCESSING": S["PREPROCESSING"]}
    if not _same_data_settings(load_step_config(run_dir, "cluster"), current):
        log("  (per-cluster rules skipped: clustering in this run used different PREPROCESSING settings; "
            "re-run 'cluster')")
        return None
    labels = pd.read_csv(path)["kmodes_cluster"].values
    if len(labels) != n_rows:
        log("  (per-cluster rules skipped: saved cluster labels do not match the current data; re-run 'cluster')")
        return None
    log(f"  Using saved K-modes cluster labels from {path}")
    return labels


if __name__ == "__main__":
    try:  # Windows konsolunda ozel karakterler (±, é) hata vermesin
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass
    parser = argparse.ArgumentParser(description="Road Accident Severity Analysis - DS 581")
    parser.add_argument("--steps", nargs="+", default=STEPS, help=f"Calistirilacak adimlar: {STEPS}")
    parser.add_argument("--run-name", default=None, help="Cikti klasoru adi (varsayilan: config.RUN_NAME)")
    parser.add_argument("--list-steps", action="store_true", help="Adimlari listele ve cik")
    parser.add_argument("--compare", action="store_true",
                        help="Hicbir sey calistirmadan tum deneyleri karsilastir (outputs/runs_comparison.html)")
    args = parser.parse_args()
    if args.list_steps:
        print("\n".join(STEPS))
    elif args.compare:
        out_dir = load_settings()["OUTPUT_DIR"]
        for d in sorted(p for p in out_dir.iterdir() if p.is_dir()):
            build_report(d)
        print(compare_runs(out_dir))
    else:
        run(steps=args.steps, run_name=args.run_name)
