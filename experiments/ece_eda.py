"""Describe the shared development split and generate figures for the evaluation section."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main(data, split, out):
    raw = pd.read_csv(data)
    plan = pd.read_csv(split)
    metadata = json.loads(split.with_suffix(".json").read_text())
    contents = data.read_bytes().replace(b"\r\n", b"\n")
    hashes = {hashlib.sha256(b).hexdigest() for b in (contents, contents.replace(b"\n", b"\r\n"))}
    if metadata["dataset_sha256"] not in hashes or sorted(plan.row_id) != list(range(len(raw))):
        raise ValueError("Raw dataset does not match the shared split.")
    dev = plan.loc[plan.partition.eq("development")].set_index("row_id")
    frame = raw.iloc[dev.index].copy()
    target = frame.Accident_severity.str.strip().map(metadata["target_mapping"])
    if not target.eq(dev.target).all():
        raise ValueError("Development labels differ from the shared split.")

    out.mkdir(parents=True, exist_ok=False)
    missing_tokens = {"", "unknown", "na", "unknown or other"}
    cleaned = frame.apply(lambda col: col.astype("string").str.strip())
    missing = cleaned.isna() | cleaned.apply(lambda col: col.str.lower().isin(missing_tokens))
    profile = pd.DataFrame({"missing_count": missing.sum(), "missing_pct": missing.mean() * 100,
                            "distinct_nonmissing": cleaned.mask(missing).nunique()})
    profile = profile.drop(index="Accident_severity").sort_values("missing_count", ascending=False)
    profile.to_csv(out / "ece_eda_missingness.csv", index_label="column")
    positive = target.eq("Serious")
    counts = target.value_counts()
    counts.rename("count").to_csv(out / "ece_eda_class_counts.csv", index_label="class")

    tables = {}
    for feature in ("Light_conditions", "Road_surface_conditions"):
        groups = cleaned[feature].mask(missing[feature], "Missing")
        rates = positive.groupby(groups).agg(records="size", serious="sum")
        rates["serious_pct"] = rates.serious / rates.records * 100
        tables[feature] = rates.sort_values("records", ascending=False)
    pd.concat(tables, names=["feature", "category"]).to_csv(out / "ece_eda_serious_rates.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    counts.plot.bar(ax=axes[0, 0], color=["#33658a", "#c05a32"], rot=0, xlabel="")
    axes[0, 0].set(title="Development class counts", ylabel="Records")
    profile.head(7).missing_pct.sort_values().plot.barh(ax=axes[0, 1], color="#33658a")
    axes[0, 1].set(title="Columns with the most missing values", xlabel="Missing (%)")
    for ax, (feature, rates) in zip(axes[1], tables.items()):
        rates = rates.iloc[::-1]
        labels = [f"{name} (n={n:,})" for name, n in zip(rates.index, rates.records)]
        ax.barh(labels, rates.serious_pct, color="#33658a")
        ax.axvline(positive.mean() * 100, color="#c05a32", linestyle="--", label="Development average")
        ax.set(title=feature.replace("_", " "), xlabel="Serious + Fatal (%)", xlim=(0, max(25, rates.serious_pct.max() * 1.15)))
        ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "ece_eda_overview.png", dpi=180)
    plt.close(fig)

    lines = [
        "# Exploratory analysis for model evaluation", "",
        f"The raw dataset contains {len(raw):,} rows and {raw.shape[1]} columns. "
        f"The shared development split contains {len(frame):,} rows. All figures and tables below use that split.", "",
        f"Serious + Fatal accounts for **{positive.sum():,} records ({positive.mean():.1%})**. "
        f"An always-Slight classifier would reach {(~positive).mean():.1%} accuracy with zero Serious recall. "
        "Report positive-class precision and recall alongside ROC-AUC and F1.", "",
        "Missingness includes blank cells and the team's configured unknown/NA markers. "
        "The model handles retained missing values as a category and learns preprocessing inside each training fold. "
        "Some highly incomplete fields describe casualties. Consult the locked preprocessing settings for exclusions.", "",
        "| Column | Missing records | Missing share |", "|---|---:|---:|",
    ]
    for name, row in profile.head(7).iterrows():
        lines.append(f"| {name} | {row.missing_count:,.0f} | {row.missing_pct:.1f}% |")
    for feature, rates in tables.items():
        lines += ["", f"## {feature.replace('_', ' ')}", "",
                  "| Category | Records | Serious + Fatal | Share |", "|---|---:|---:|---:|"]
        for name, row in rates.iterrows():
            lines.append(f"| {name} | {row.records:,.0f} | {row.serious:,.0f} | {row.serious_pct:.1f}% |")
    lines += ["", "These are descriptive rates. Small groups can have unstable percentages, and group differences do not establish causation.",
              "", "![Development split overview](ece_eda_overview.png)", "",
              "Reproduce from the repository root with a fresh output path:", "", "```bash",
              'python experiments/ece_eda.py --data "data/RTA Dataset.csv" --split outputs/ece_shared_split_v1/splits.csv --out outputs/ece_eda_v1',
              "```", ""]
    (out / "ece_eda_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "split", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    main(args.data, args.split, args.out)
