"""
reporting.py - Sonuclari ve ayarlari okunabilir sekilde toplar
===============================================================
  * save_step_config : Her adim, kendi klasorune o an kullandigi ayarlari yazar
                       (step_config.json). Adimlar ayri ayri calistirilsa bile
                       hangi sonucun hangi ayarla uretildigi kaybolmaz.
  * build_report     : outputs/<RUN_NAME>/report.html -> tarayicida acilan tek sayfa:
                       her adimin ayarlari, ana tablolari ve grafikleri.
  * compare_runs     : outputs/runs_comparison.html (+ .csv) -> tum deneylerin
                       ayarlarini ve ana sonuclarini yan yana gosterir.
Bu dosyada genelde degistirmeniz gereken bir sey yoktur.
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .utils import log, save_json

STEP_DIRS = {
    "eda": "01_eda",
    "preprocess": "02_preprocessing",
    "classify": "03_classification",
    "cluster": "04_clustering",
    "rules": "05_association",
}
STEP_TITLES = {
    "eda": "1. Descriptive statistics (EDA)",
    "preprocess": "2. Preprocessing",
    "classify": "3. Classification - decision trees",
    "cluster": "4. Clustering",
    "rules": "5. Association rules",
}
# Her adimin sonucunu etkileyen ayar bolumleri
STEP_SECTIONS = {
    "eda": ["TARGET_COLUMN", "EDA"],
    "preprocess": ["TARGET_MODE", "PREPROCESSING"],
    "classify": ["TARGET_MODE", "POSITIVE_CLASS", "PREPROCESSING", "CLASSIFICATION"],
    "cluster": ["TARGET_MODE", "POSITIVE_CLASS", "PREPROCESSING", "CLUSTERING"],
    "rules": ["TARGET_MODE", "PREPROCESSING", "ASSOCIATION"],
}


# -----------------------------------------------------------------------------
# 1. Adim bazli ayar kaydi
# -----------------------------------------------------------------------------
def save_step_config(run_dir: Path, step: str, settings: dict, run_name: str, extra: dict | None = None) -> None:
    payload = {
        "run_name": run_name,
        "step": step,
        "ran_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "RANDOM_STATE": settings.get("RANDOM_STATE"),
        **{k: settings[k] for k in STEP_SECTIONS[step] if k in settings},
        **(extra or {}),
    }
    save_json(payload, run_dir / STEP_DIRS[step] / "step_config.json")


def load_step_config(run_dir: Path, step: str) -> dict | None:
    p = run_dir / STEP_DIRS[step] / "step_config.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _same_data_settings(a: dict | None, b: dict | None) -> bool:
    """Iki adim ayni onisleme ve hedef ayariyla mi calisti?"""
    if not a or not b:
        return True
    keys = ["TARGET_MODE", "PREPROCESSING"]
    return all(json.dumps(a.get(k), sort_keys=True, default=str) == json.dumps(b.get(k), sort_keys=True, default=str)
               for k in keys if k in a and k in b)


# -----------------------------------------------------------------------------
# 2. Deney raporu (report.html)
# -----------------------------------------------------------------------------
CSS = """
body{font-family:Segoe UI,Inter,Arial,sans-serif;max-width:1150px;margin:32px auto;padding:0 20px;color:#191919;line-height:1.45}
h1{margin-bottom:4px} h2{margin-top:40px;border-bottom:2px solid #e6e6e6;padding-bottom:6px}
h3{margin-top:22px;color:#333}.muted{color:#666;font-size:14px}
table{border-collapse:collapse;font-size:13px;margin:8px 0 16px}
th,td{border-bottom:1px solid #e6e6e6;padding:5px 10px;text-align:left;vertical-align:top}
th{background:#f4f5f7}
img{max-width:100%;border:1px solid #eee;margin:6px 0 14px}
pre{background:#f7f7f5;padding:12px;overflow-x:auto;font-size:12.5px;border-radius:6px}
details{margin:6px 0 12px} summary{cursor:pointer;color:#257de0}
.warn{background:#fff4e5;border-left:4px solid #f2a600;padding:10px 14px;margin:12px 0}
.toc a{margin-right:14px}
"""


def _table(path: Path, max_rows: int = 30) -> str:
    if not path.exists():
        return ""
    df = pd.read_csv(path)
    note = f"<div class='muted'>first {max_rows} of {len(df)} rows - full table: {path.name}</div>" \
        if len(df) > max_rows else f"<div class='muted'>{path.name}</div>"
    return df.head(max_rows).to_html(index=False, border=0, float_format=lambda x: f"{x:.4g}") + note


def _text(path: Path, max_lines: int = 80) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    more = f"\n... ({len(lines) - max_lines} more lines in {path.name})" if len(lines) > max_lines else ""
    return f"<pre>{html.escape(chr(10).join(lines[:max_lines]) + more)}</pre>"


def _imgs(folder: Path, run_dir: Path, patterns) -> str:
    out = []
    for pat in patterns:
        for p in sorted(folder.glob(pat)):
            rel = p.relative_to(run_dir).as_posix()
            out.append(f"<div class='muted'>{p.name}</div><img src='{rel}' alt='{p.stem}'>")
    return "".join(out)


def _config_block(cfg: dict | None) -> str:
    if not cfg:
        return "<p class='muted'>No step_config.json (this step was run with an older version of the code).</p>"
    txt = json.dumps(cfg, indent=2, ensure_ascii=False, default=str)
    return (f"<p class='muted'>Ran at {cfg.get('ran_at', '?')}</p>"
            f"<details><summary>Settings used for this step</summary><pre>{html.escape(txt)}</pre></details>")


def build_report(run_dir: Path) -> Path | None:
    run_dir = Path(run_dir)
    present = [s for s, d in STEP_DIRS.items() if (run_dir / d).exists()]
    if not present:
        return None
    cfgs = {s: load_step_config(run_dir, s) for s in present}
    parts = [f"<h1>Run: {html.escape(run_dir.name)}</h1>",
             f"<p class='muted'>Report generated {datetime.now():%Y-%m-%d %H:%M} - "
             f"Road Accident Severity Analysis (DS 581)</p>",
             "<p class='toc'>" + "".join(f"<a href='#{s}'>{STEP_TITLES[s]}</a>" for s in present) + "</p>"]

    # Ayni run icindeki adimlar farkli onisleme ayarlariyla mi calisti?
    data_steps = [s for s in present if s in ("classify", "cluster", "rules")]
    for i, a in enumerate(data_steps):
        for b in data_steps[i + 1:]:
            if not _same_data_settings(cfgs[a], cfgs[b]):
                parts.append(f"<div class='warn'><b>Warning:</b> '{a}' and '{b}' were run with different "
                             f"PREPROCESSING / TARGET_MODE settings in this run folder. Their results are not "
                             f"directly comparable - re-run both steps, or use a new RUN_NAME.</div>")

    for s in present:
        d = run_dir / STEP_DIRS[s]
        parts.append(f"<h2 id='{s}'>{STEP_TITLES[s]}</h2>")
        parts.append(_config_block(cfgs[s]))
        if s == "eda":
            parts += ["<h3>Class distribution</h3>", _table(d / "class_distribution.csv"),
                      _imgs(d, run_dir, ["class_distribution.png"]),
                      "<h3>Association with severity (Cramér's V)</h3>",
                      _table(d / "feature_association_cramers_v.csv", 12),
                      _imgs(d, run_dir, ["cramers_v_top_features.png"]),
                      "<h3>Missing values (raw data)</h3>", _table(d / "missing_values_raw.csv", 12),
                      "<h3>Severity by time of day</h3>", _table(d / "severity_by_time_period.csv")]
        elif s == "preprocess":
            parts += ["<h3>Steps</h3>", _table(d / "preprocessing_steps.csv"),
                      "<h3>Dropped columns</h3>", _table(d / "dropped_columns.csv"),
                      _imgs(d, run_dir, ["missing_values.png"]),
                      "<h3>Processed features</h3>", _table(d / "processed_feature_summary.csv", 40)]
        elif s == "classify":
            parts += ["<h3>Cross-validation results (mean ± std over folds)</h3>",
                      _table(d / "cv_summary_readable.csv"),
                      "<h3>Is the best model significantly better? (paired t-test)</h3>",
                      _table(d / "model_comparison_paired_ttest.csv"),
                      "<h3>Features used per model</h3>", _table(d / "features_used_per_model.csv"),
                      _imgs(d / "figures", run_dir, ["roc_pr_curves.png", "param_sweep_*.png",
                                                     "threshold_tradeoff.png"]),
                      "<h3>Highest-risk rules from the trees</h3>"]
            for p in sorted((d / "rules").glob("top_rules_*.txt")):
                parts.append(_text(p, 40))
            parts.append(_imgs(d / "figures", run_dir, ["feature_importance_*.png"]))
        elif s == "cluster":
            parts += ["<h3>Silhouette by k</h3>", _table(d / "silhouette_by_k.csv", 40),
                      _imgs(d / "figures", run_dir, ["silhouette_by_k.png", "serious_rate_by_cluster_kmodes.png",
                                                     "kmodes_elbow.png"]),
                      "<h3>Is cluster membership related to severity?</h3>", _table(d / "cluster_validity.csv"),
                      "<h3>Cluster profiles</h3>", _text(d / "clustering_summary.txt", 120)]
        elif s == "rules":
            parts += [_text(d / "association_summary.txt", 160),
                      _imgs(d / "figures", run_dir, ["top_rules_*.png"])]

    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Run {html.escape(run_dir.name)}</title>" \
           f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>"
    out = run_dir / "report.html"
    out.write_text(page, encoding="utf-8")
    return out


# -----------------------------------------------------------------------------
# 3. Deneyleri karsilastirma (runs_comparison.html)
# -----------------------------------------------------------------------------
def compare_runs(output_dir: Path) -> Path | None:
    output_dir = Path(output_dir)
    runs = sorted(p for p in output_dir.iterdir() if p.is_dir()) if output_dir.exists() else []
    cls_rows, clu_rows, rule_rows = [], [], []
    for r in runs:
        cfg = load_step_config(r, "classify")
        cv = r / STEP_DIRS["classify"] / "cv_summary.csv"
        if cv.exists():
            df = pd.read_csv(cv)
            c = (cfg or {}).get("CLASSIFICATION", {})
            for _, row in df.iterrows():
                spec = c.get("models", {}).get(row["model"], {})
                rec = [k for k in df.columns if k.startswith("recall_") and k.endswith("_mean")]
                cls_rows.append({
                    "run": r.name, "ran_at": (cfg or {}).get("ran_at", "")[5:16], "model": row["model"],
                    "target_mode": (cfg or {}).get("TARGET_MODE", ""),
                    "imbalance": c.get("imbalance_method", ""),
                    "class_weight": json.dumps(c.get("class_weight", "balanced"))
                    if c.get("imbalance_method") == "class_weight" else "",
                    "threshold": c.get("decision_threshold", ""),
                    "n_features": row.get("n_features", ""),
                    "model_params": ", ".join(f"{k}={v}" for k, v in spec.items() if k not in ("algorithm", "features")),
                    "macro_f1": row.get("macro_f1_mean"), "roc_auc": row.get("roc_auc_mean"),
                    **{k.replace("_mean", ""): row[k] for k in rec},
                    "accuracy": row.get("accuracy_mean"),
                })
        cfg = load_step_config(r, "cluster")
        val = r / STEP_DIRS["cluster"] / "cluster_validity.csv"
        if val.exists():
            v = pd.read_csv(val)
            for _, row in v.iterrows():
                clu_rows.append({"run": r.name, "ran_at": (cfg or {}).get("ran_at", "")[5:16], "method": row["method"],
                                 "k": (cfg or {}).get("k_final_chosen", ""),
                                 "n_features": len((cfg or {}).get("features_used", [])) or "",
                                 "chi2_p_value": row["chi2_p_value"], "cramers_v": row["cramers_v"],
                                 "ARI_vs_kmodes": row.get("ARI_vs_kmodes", "")})
        cfg = load_step_config(r, "rules")
        for f in sorted((r / STEP_DIRS["rules"]).glob("rules_*.csv")):
            if f.name == "rules_per_cluster.csv":
                continue
            df = pd.read_csv(f)
            a = (cfg or {}).get("ASSOCIATION", {})
            rule_rows.append({"run": r.name, "ran_at": (cfg or {}).get("ran_at", "")[5:16],
                              "target": f.stem.replace("rules_", ""), "n_rules": len(df),
                              "max_lift": df["lift"].max() if len(df) else None,
                              "MMS": a.get("use_multiple_min_support", ""), "min_lift": a.get("min_lift", ""),
                              "only_significant": a.get("only_significant", "")})

    if not (cls_rows or clu_rows or rule_rows):
        log("No runs with results found to compare.")
        return None
    sections = []
    for title, rows, fname in [("Classification", cls_rows, "runs_comparison_classification.csv"),
                               ("Clustering", clu_rows, "runs_comparison_clustering.csv"),
                               ("Association rules", rule_rows, "runs_comparison_rules.csv")]:
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(output_dir / fname, index=False, encoding="utf-8-sig")
            sections.append(f"<h2>{title}</h2><div class='scroll'>"
                            + df.to_html(index=False, border=0, float_format=lambda x: f"{x:.3f}")
                            + f"</div><div class='muted'>{fname}</div>")
    links = "".join(f"<a href='{r.name}/report.html'>{r.name}</a> " for r in runs if (r / "report.html").exists())
    wide = "body{max-width:1500px} .scroll{overflow-x:auto} .scroll td,.scroll th{white-space:nowrap}"
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Runs comparison</title>"
            f"<style>{CSS}{wide}</style>"
            f"</head><body><h1>Comparison of all runs</h1><p>Each row is one model / method in one run. "
            f"Change one parameter per run (new RUN_NAME) and compare the rows.</p><p class='muted'>Generated {datetime.now():%Y-%m-%d %H:%M}"
            f"</p><p class='toc'>Run reports: {links}</p>{''.join(sections)}</body></html>")
    out = output_dir / "runs_comparison.html"
    out.write_text(page, encoding="utf-8")
    return out
