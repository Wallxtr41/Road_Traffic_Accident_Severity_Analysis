"""
data_loader.py - Orijinal (ham) dataseti okur ve temel kontrolleri yapar.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import log


def load_raw(path: Path, target_column: str) -> pd.DataFrame:
    """Ham CSV'yi HICBIR degisiklik yapmadan okur.
    Tum degerler oldugu gibi kalir; temizlik preprocessing.py'de yapilir."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset bulunamadi: {path}\n"
            "Orijinal 'RTA Dataset.csv' dosyasini data/ klasorune koyun "
            "(Mendeley Data, doi:10.17632/xytv86278f)."
        )
    df = pd.read_csv(path)
    if target_column not in df.columns:
        raise ValueError(f"Hedef sutun '{target_column}' veride yok. Sutunlar: {list(df.columns)}")
    log(f"Ham veri yuklendi: {df.shape[0]:,} satir x {df.shape[1]} sutun  ({path.name})")
    return df
