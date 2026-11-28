"""
eda.py - Tanimlayici istatistikler (Descriptive statistics / EDA)
==================================================================
HAM veri uzerinde calisir; sunumdaki ve raporun "Dataset" bolumundeki
tablolar ve grafikler buradan uretilir:
  * Sinif dagilimi
  * Eksik deger tablosu (NaN + gizli eksikler)
  * Her ozelligin hedefle iliskisi (Cramer's V + chi-square p-degeri)
  * Sayisal ozelliklerin ortalama / standart sapmasi (sinif bazinda)
  * Gun dilimine gore siddet oranlari
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import (CLASS_COLORS, COLORS, cramers_v, header, log, save_fig,
                    save_table, save_text, set_plot_style)


def run_eda(raw: pd.DataFrame, target_column: str, hidden_tokens, settings: dict, out_dir) -> dict:
    header("EDA - Descriptive statistics (raw data)")
    set_plot_style()
    y = raw[target_column]
    n = len(raw)
    lines = [f"Rows: {n:,}   Columns: {raw.shape[1]} (31 features + target)", ""]

    # --- 1. Sinif dagilimi -----------------------------------------------------
    dist = y.value_counts().rename("count").to_frame()
    dist["share_%"] = (dist["count"] / n * 100).round(2)
    save_table(dist.reset_index().rename(columns={target_column: "class"}), out_dir / "class_distribution.csv")
    imbalance = dist["count"].max() / dist["count"].min()
    lines += ["Class distribution:", dist.to_string(), f"Imbalance ratio (largest / smallest): {imbalance:.1f} : 1", ""]

    fig, ax = plt.subplots(figsize=(7, 2.6))
    d = dist.iloc[::-1]
    ax.barh(d.index, d["share_%"], color=[CLASS_COLORS.get(c, COLORS["series"][0]) for c in d.index], height=0.6)
    for i, (cnt, sh) in enumerate(zip(d["count"], d["share_%"])):
        ax.text(sh + 1, i, f"{sh:.1f}%  ({cnt:,})", va="center", color=COLORS["text"], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of accidents (%)")
    ax.set_title("Accident severity distribution")
    ax.grid(axis="y", visible=False)
    save_fig(fig, out_dir / "class_distribution.png")

    # --- 2. Eksik degerler -----------------------------------------------------
    features = [c for c in raw.columns if c != target_column]
    rows = []
    for col in features:
        s = raw[col]
        nan = s.isna().sum()
        hidden = s.astype(str).str.strip().isin(hidden_tokens).sum()
        if nan or hidden:
            rows.append({"feature": col, "nan_%": round(nan / n * 100, 1),
                         "hidden_missing_%": round(hidden / n * 100, 1),
                         "total_missing_%": round((nan + hidden) / n * 100, 1)})
    miss = pd.DataFrame(rows).sort_values("total_missing_%", ascending=False)
    save_table(miss, out_dir / "missing_values_raw.csv")
    any_missing = raw[features].isna().any(axis=1).mean() * 100
    lines += [f"Rows with >= 1 NaN value: {any_missing:.1f}%",
              f"Cells that are NaN: {raw[features].isna().sum().sum() / raw[features].size * 100:.1f}%",
              "Missing values per feature (NaN + hidden tokens):", miss.to_string(index=False), ""]

    # --- 3. Hedefle iliski: Cramer's V -----------------------------------------
    rows = []
    for col in features:
        if col == "Time":
            continue
        v, p, dof = cramers_v(raw[col].fillna("Missing").astype(str), y)
        vc = raw[col].value_counts()
        rows.append({"feature": col, "n_categories": raw[col].nunique(), "mode": vc.index[0],
                     "mode_share_%": round(vc.iloc[0] / raw[col].notna().sum() * 100, 1),
                     "cramers_v": round(v, 3), "chi2_p_value": p, "dof": dof})
    cv = pd.DataFrame(rows).sort_values("cramers_v", ascending=False)
    save_table(cv, out_dir / "feature_association_cramers_v.csv")
    lines += ["Association with severity (Cramer's V; 0 = none, 1 = perfect):",
              cv[["feature", "n_categories", "mode", "mode_share_%", "cramers_v", "chi2_p_value"]]
              .to_string(index=False), ""]

    top = cv.head(settings.get("top_n_cramers_v", 15)).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * len(top) + 1.2))
    ax.barh(top["feature"], top["cramers_v"], color=COLORS["series"][0], height=0.65)
    for i, val in enumerate(top["cramers_v"]):
        ax.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=8, color=COLORS["muted"])
    ax.set_xlabel("Cramér's V with accident severity")
    ax.set_title("Strength of association with severity")
    ax.grid(axis="y", visible=False)
    save_fig(fig, out_dir / "cramers_v_top_features.png")

    # --- 4. Sayisal ozellikler -------------------------------------------------
    num_cols = raw.select_dtypes(include="number").columns.tolist()
    if num_cols:
        desc = raw[num_cols].agg(["mean", "std", "min", "median", "max"]).T.round(2)
        by_class = raw.groupby(target_column)[num_cols].agg(["mean", "std"]).round(2)
        save_table(desc.reset_index().rename(columns={"index": "feature"}), out_dir / "numeric_summary.csv")
        save_table(by_class, out_dir / "numeric_by_class.csv", index=True)
        lines += ["Numeric features (overall):", desc.to_string(), "",
                  "Numeric features by class (mean, std):", by_class.to_string(), ""]

    # --- 5. Gun dilimine gore siddet --------------------------------------------
    if "Time" in raw.columns:
        hours = pd.to_datetime(raw["Time"], format="%H:%M:%S", errors="coerce").dt.hour
        period = pd.cut(hours, [-1, 5, 11, 17, 23], labels=["00-06", "06-12", "12-18", "18-24"])
        tab = (pd.crosstab(period, y, normalize="index") * 100).round(1)
        tab["n"] = period.value_counts().reindex(tab.index)
        save_table(tab, out_dir / "severity_by_time_period.csv", index=True)
        lines += ["Severity (%) by time of day:", tab.to_string(), ""]

    text = "\n".join(lines)
    save_text(text, out_dir / "eda_summary.txt")
    log(text)
    return {"class_distribution": dist, "missing": miss, "cramers_v": cv}
