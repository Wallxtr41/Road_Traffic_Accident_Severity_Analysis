"""
preprocessing.py - Ham veriyi modellere uygun formata getirir.
=================================================================

Adimlar (sirasiyla, hepsi config.PREPROCESSING ile kontrol edilir):
  1. Yazim hatalarini duzelt                  (fix_typos)
  1b. Sadece secilen ham sutunlari tut        (include_columns)
  1c. Elle kategori birlestirme               (category_mapping)
  2. Hedef degiskeni olustur                  (binary / multiclass)
  3. Saat -> gun dilimi                       (time_bins)
  4. Sayisal sutunlari araliklara bol         (numeric_bins)
  5. Gizli eksikleri NaN yap                  ("Unknown", "na" ...)
  6. Istenmeyen sutunlari cikar               (casualty / outcome-like / elle)
  7. Eksik orani yuksek sutunlari cikar       (missing_drop_threshold)
  8. Kalan eksikleri doldur                   (category / mode / drop_rows)
  9. Nadir kategorileri birlestir             (rare_category_min_count)

Cikti: tum ozellikleri KATEGORIK (metin) olan bir DataFrame +
       'target' (modelin hedefi) ve 'severity_original' (ham 3 sinif) sutunlari.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .utils import cramers_v, log, save_fig, save_json, save_table, set_plot_style, COLORS

TARGET = "target"
SEVERITY_ORIGINAL = "severity_original"


@dataclass
class ProcessedData:
    df: pd.DataFrame                    # ozellikler + target + severity_original
    feature_cols: list[str]             # modele girecek ozellik sutunlari
    report: dict = field(default_factory=dict)

    @property
    def X(self) -> pd.DataFrame:
        return self.df[self.feature_cols]

    @property
    def y(self) -> pd.Series:
        return self.df[TARGET]


# -----------------------------------------------------------------------------
# Tek tek adimlar (her biri bagimsiz test edilebilir)
# -----------------------------------------------------------------------------
TYPO_FIXES = {
    "statioNot a Pedestrianry": "stationary",   # veride bul-degistir hatasi
    "NormalNormal": "Normal",
    "Rural village areasOffice areas": "Rural village areas",
}


def fix_typos(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        s = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        for bad, good in TYPO_FIXES.items():
            s = s.str.replace(bad, good, regex=False)
        df[col] = s.astype(object).where(s.notna(), np.nan)
    return df


def apply_category_mapping(df: pd.DataFrame, mapping: dict) -> tuple[pd.DataFrame, dict]:
    """Elle kategori birlestirme / yeniden adlandirma.
    mapping = {"Light_conditions": {"Darkness - lights lit": "Darkness", ...}, ...}"""
    df = df.copy()
    applied = {}
    for col, mp in (mapping or {}).items():
        if col not in df.columns:
            raise ValueError(f"category_mapping: '{col}' sutunu veride yok. Sutunlar: {list(df.columns)}")
        present = set(df[col].dropna().astype(str).unique())
        missing_vals = [v for v in mp if v not in present]
        if missing_vals:
            log(f"  ! category_mapping[{col}]: bu degerler veride yok (yazimi kontrol edin): {missing_vals}")
        df[col] = df[col].replace(mp)
        applied[col] = {k: v for k, v in mp.items() if k in present}
    return df, applied


def make_target(raw_severity: pd.Series, mode: str, mapping: dict) -> pd.Series:
    if mode not in mapping:
        raise ValueError(f"TARGET_MODE '{mode}' gecersiz. Secenekler: {list(mapping)}")
    target = raw_severity.map(mapping[mode])
    if target.isna().any():
        unknown = raw_severity[target.isna()].unique()
        raise ValueError(f"Hedefte eslenmeyen degerler var: {unknown}")
    return target


def time_to_period(time_col: pd.Series, bins: dict) -> pd.Series:
    hours = pd.to_datetime(time_col, format="%H:%M:%S", errors="coerce").dt.hour
    out = pd.Series(np.nan, index=time_col.index, dtype=object)
    for label, (start, end) in bins.items():
        out[(hours >= start) & (hours < end)] = label
    return out


def bin_numeric(series: pd.Series, edges, labels) -> pd.Series:
    return pd.cut(series, bins=edges, labels=labels).astype(object)


def recode_hidden_missing(df: pd.DataFrame, cols, tokens, treat_other: bool) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    tokens = set(tokens) | ({"Other", "other"} if treat_other else set())
    counts = {}
    for col in cols:
        mask = df[col].isin(tokens)
        if mask.any():
            counts[col] = int(mask.sum())
            df.loc[mask, col] = np.nan
    return df, counts


def group_rare(df: pd.DataFrame, cols, min_count: int, rare_label: str, keep=()) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    grouped = {}
    if min_count <= 0:
        return df, grouped
    for col in cols:
        vc = df[col].value_counts()
        rare = [v for v in vc[vc < min_count].index if v not in keep]
        if len(rare) >= 1:
            df.loc[df[col].isin(rare), col] = rare_label
            grouped[col] = {str(v): int(vc[v]) for v in rare}
    return df, grouped


def missing_table(df: pd.DataFrame, cols) -> pd.DataFrame:
    miss = df[cols].isna().mean().mul(100).round(1)
    return miss[miss > 0].sort_values(ascending=False).rename("missing_%").reset_index().rename(columns={"index": "feature"})


# -----------------------------------------------------------------------------
# Ana fonksiyon
# -----------------------------------------------------------------------------
def preprocess(raw: pd.DataFrame, target_column: str, target_mode: str, target_mapping: dict,
               settings: dict) -> ProcessedData:
    s = settings
    steps = []

    def record(name, df_, note=""):
        n_feat = len([c for c in df_.columns if c not in (TARGET, SEVERITY_ORIGINAL)])
        steps.append({"step": name, "rows": len(df_), "features": n_feat, "note": note})

    # 1. Yazim hatalari
    df = fix_typos(raw) if s.get("fix_typos", True) else raw.copy()
    record("0. raw data", df.drop(columns=[target_column]), "original columns")

    # 1b. Sadece secilen sutunlar (include_columns)
    include = s.get("include_columns")
    if include:
        unknown = [c for c in include if c not in df.columns]
        if unknown:
            raise ValueError(f"include_columns: bu sutunlar ham veride yok: {unknown}\n"
                             f"  Ham sutunlar: {[c for c in df.columns if c != target_column]}")
        df = df[[c for c in df.columns if c in include or c == target_column]]
        record("0b. include_columns", df.drop(columns=[target_column]), f"{len(include)} columns selected")

    # 1c. Elle kategori birlestirme (category_mapping)
    df, mapped = apply_category_mapping(df, s.get("category_mapping") or {})
    if mapped:
        record("0c. category_mapping", df.drop(columns=[target_column]),
               f"{sum(len(v) for v in mapped.values())} values remapped in {len(mapped)} columns")

    # 2. Hedef
    df[SEVERITY_ORIGINAL] = df[target_column]
    df[TARGET] = make_target(df[target_column], target_mode, target_mapping)
    df = df.drop(columns=[target_column])

    # 3. Saat -> gun dilimi
    if "Time" in df.columns:
        if s.get("time_bins"):
            df["Time_period"] = time_to_period(df["Time"], s["time_bins"])
            note = f"Time -> Time_period ({len(s['time_bins'])} periods)"
        else:
            note = "Time dropped (time_bins=None)"
        df = df.drop(columns=["Time"])
        record("1. time discretization", df, note)

    # 4. Sayisal sutunlar -> araliklar
    for col, (edges, labels) in (s.get("numeric_bins") or {}).items():
        if col in df.columns:
            df[col] = bin_numeric(df[col], edges, labels)
    record("2. numeric binning", df, ", ".join(s.get("numeric_bins") or {}))

    feature_cols = [c for c in df.columns if c not in (TARGET, SEVERITY_ORIGINAL)]

    # 5. Gizli eksikler
    missing_before = df[feature_cols].isna().mean()
    df, hidden_counts = recode_hidden_missing(df, feature_cols, s["hidden_missing_tokens"],
                                              s.get("treat_other_as_missing", False))
    missing_after_recode = missing_table(df, feature_cols)
    record("3. hidden missing -> NaN", df, f"{sum(hidden_counts.values()):,} cells recoded")

    # 6. Istenmeyen sutunlar
    to_drop = {c: "listed in drop_columns" for c in s.get("drop_columns", []) if c in df.columns}
    explicitly_included = set(include or [])   # include_columns'ta elle secilenler bu toggle'lardan etkilenmez
    if s.get("drop_casualty_columns", True):
        to_drop.update({c: "casualty column" for c in s.get("casualty_columns", [])
                        if c in df.columns and c not in explicitly_included})
    if s.get("drop_outcome_like_columns", False):
        to_drop.update({c: "outcome-like column" for c in s.get("outcome_like_columns", [])
                        if c in df.columns and c not in explicitly_included})
    df = df.drop(columns=list(to_drop))
    record("4. drop selected columns", df, f"{len(to_drop)} dropped")

    # 7. Eksik orani yuksek sutunlar
    feature_cols = [c for c in df.columns if c not in (TARGET, SEVERITY_ORIGINAL)]
    miss = df[feature_cols].isna().mean()
    high = miss[miss > s["missing_drop_threshold"]]
    for c, r in high.items():
        to_drop[c] = f"missing {r:.1%} > threshold {s['missing_drop_threshold']:.0%}"
    df = df.drop(columns=list(high.index))
    record("5. drop high-missing columns", df, ", ".join(high.index) or "none")

    # 8. Kalan eksikler
    feature_cols = [c for c in df.columns if c not in (TARGET, SEVERITY_ORIGINAL)]
    per_col = s.get("missing_strategy_per_column", {}) or {}
    rows_before = len(df)
    drop_row_cols = []
    for col in feature_cols:
        if not df[col].isna().any():
            continue
        strategy = per_col.get(col, s["missing_strategy"])
        if strategy == "category":
            df[col] = df[col].fillna(s["missing_label"])
        elif strategy == "mode":
            df[col] = df[col].fillna(df[col].mode().iloc[0])
        elif strategy == "drop_rows":
            drop_row_cols.append(col)
        else:
            raise ValueError(f"Bilinmeyen missing_strategy: {strategy}")
    if drop_row_cols:
        df = df.dropna(subset=drop_row_cols).reset_index(drop=True)
    record("6. handle remaining missing", df,
           f"strategy={s['missing_strategy']}; rows removed={rows_before - len(df)}")

    # 9. Nadir kategoriler
    df, rare_groups = group_rare(df, feature_cols, s.get("rare_category_min_count", 0),
                                 s.get("rare_label", "Rare"), keep=(s["missing_label"],))
    record("7. group rare categories", df,
           f"{sum(len(v) for v in rare_groups.values())} categories -> '{s.get('rare_label', 'Rare')}'")

    df[feature_cols] = df[feature_cols].astype(str)

    report = {
        "steps": steps,
        "category_mapping_applied": mapped,
        "dropped_columns": to_drop,
        "hidden_missing_recoded": hidden_counts,
        "missing_after_recode": missing_after_recode,
        "missing_raw_nan_%": (missing_before[missing_before > 0] * 100).round(1).to_dict(),
        "rare_categories_grouped": rare_groups,
        "target_distribution": df[TARGET].value_counts().to_dict(),
    }
    return ProcessedData(df=df.reset_index(drop=True), feature_cols=feature_cols, report=report)


# -----------------------------------------------------------------------------
# Rapor kaydetme
# -----------------------------------------------------------------------------
def save_preprocessing_outputs(data: ProcessedData, out_dir) -> None:
    rep = data.report
    steps = pd.DataFrame(rep["steps"])
    save_table(steps, out_dir / "preprocessing_steps.csv")
    save_table(rep["missing_after_recode"], out_dir / "missing_after_hidden_recode.csv")
    save_table(pd.DataFrame([{"column": k, "reason": v} for k, v in rep["dropped_columns"].items()]),
               out_dir / "dropped_columns.csv")
    save_json(rep["rare_categories_grouped"], out_dir / "rare_categories_grouped.json")
    save_table(data.df, out_dir / "processed_data.csv")

    # Islenmis veri ozeti: her ozelligin kategori sayisi, modu ve hedefle iliskisi
    rows = []
    for col in data.feature_cols:
        vc = data.df[col].value_counts()
        v, p, _ = cramers_v(data.df[col], data.df[TARGET])
        rows.append({"feature": col, "n_categories": len(vc), "mode": vc.index[0],
                     "mode_share_%": round(vc.iloc[0] / len(data.df) * 100, 1),
                     "cramers_v_with_target": round(v, 3), "chi2_p_value": p})
    summary = pd.DataFrame(rows).sort_values("cramers_v_with_target", ascending=False)
    save_table(summary, out_dir / "processed_feature_summary.csv")

    # Grafik: eksik oranlari (gizli eksikler NaN yapildiktan sonra)
    mt = rep["missing_after_recode"].sort_values("missing_%")
    if len(mt):
        set_plot_style()
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(mt) + 1.2))
        dropped = set(rep["dropped_columns"])
        colors = [COLORS["neutral"] if f in dropped else COLORS["series"][0] for f in mt["feature"]]
        ax.barh(mt["feature"], mt["missing_%"], color=colors, height=0.7)
        for y, (val, f) in enumerate(zip(mt["missing_%"], mt["feature"])):
            ax.text(val + 0.5, y, f"{val:.1f}%" + ("  (dropped)" if f in dropped else ""),
                    va="center", fontsize=8, color=COLORS["muted"])
        ax.set_xlabel("Missing values (%) after recoding 'Unknown' / 'na'")
        ax.set_title("Missing values per feature")
        ax.grid(axis="y", visible=False)
        save_fig(fig, out_dir / "missing_values.png")

    lines = ["PREPROCESSING SUMMARY", "=" * 60, steps.to_string(index=False), "",
             "Dropped columns:"]
    lines += [f"  - {k}: {v}" for k, v in rep["dropped_columns"].items()]
    lines += ["", f"Final: {len(data.df):,} rows, {len(data.feature_cols)} features",
              f"Target distribution: {rep['target_distribution']}"]
    from .utils import save_text
    save_text("\n".join(lines), out_dir / "preprocessing_summary.txt")
    log("\n".join(lines))
