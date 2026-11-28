"""
utils.py - Tum modullerin ortak kullandigi yardimci fonksiyonlar.
(Kayit, grafik stili, Cramer's V, coklu test duzeltmesi vb.)
Bu dosyada genelde degistirmeniz gereken bir sey yoktur.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Ekran olmadan grafik kaydetmek icin
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

# -----------------------------------------------------------------------------
# Grafik stili - tum grafikler ayni gorunsun
# -----------------------------------------------------------------------------
COLORS = {
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"],
    "text": "#191919",
    "muted": "#666666",
    "grid": "#e6e6e6",
    "neutral": "#9aa3ae",
}

# Sinif renkleri her grafikte ayni kalsin (renk = sinif, sira degil)
CLASS_COLORS = {
    "Slight": "#257de0", "Slight Injury": "#257de0",
    "Serious": "#f47230", "Serious Injury": "#f47230",
    "Fatal": "#b4500f", "Fatal injury": "#b4500f",
}


def set_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": COLORS["text"],
        "axes.edgecolor": COLORS["muted"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "text.color": COLORS["text"],
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Dosya islemleri
# -----------------------------------------------------------------------------
def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_table(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")  # utf-8-sig: Excel'de Turkce karakter sorunu olmasin


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def log(msg: str) -> None:
    print(msg, flush=True)


def header(title: str) -> None:
    log("\n" + "=" * 70 + f"\n  {title}\n" + "=" * 70)


# -----------------------------------------------------------------------------
# Istatistik yardimcilari
# -----------------------------------------------------------------------------
def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    """Iki kategorik degisken arasindaki iliski gucu.
    Doner: (Cramer's V, chi-square p-degeri, serbestlik derecesi)
    V = 0 -> iliski yok, V = 1 -> tam iliski."""
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0, 1.0, 0
    chi2, p, dof, _ = chi2_contingency(table)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return float(v), float(p), int(dof)


def bh_adjust(pvalues) -> np.ndarray:
    """Benjamini-Hochberg duzeltmesi (cok sayida test yapildiginda yanlis pozitifleri kontrol eder)."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def select_features(available, spec: dict | None, where: str = "") -> list[str]:
    """Ozellik secimi. spec = {"include": None | [liste], "exclude": [liste]}
      include = None -> mevcut tum ozellikler; liste -> SADECE bunlar
      exclude        -> include'dan sonra bunlar cikarilir
    Yanlis yazilmis bir isim varsa, kullanilabilir ozellikleri listeleyen bir hata verir."""
    available = list(available)
    spec = spec or {}
    include = spec.get("include")
    exclude = list(spec.get("exclude") or [])
    unknown = [f for f in list(include or []) + exclude if f not in available]
    if unknown:
        raise ValueError(
            f"[{where}] Bu ozellik(ler) islenmis veride yok: {unknown}\n"
            f"  (Onislemede cikarilmis olabilir; outputs/<run>/02_preprocessing/dropped_columns.csv'ye bakin.)\n"
            f"  Kullanilabilir ozellikler: {available}")
    cols = [f for f in available if (include is None or f in include) and f not in exclude]
    if not cols:
        raise ValueError(f"[{where}] Ozellik secimi sonucunda hic ozellik kalmadi.")
    return cols


def deep_merge(base: dict, overrides: dict) -> dict:
    """Ic ice sozlukleri birlestirir (overrides, base'in ustune yazar)."""
    out = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
