"""Export or post-process computed tables and spectra."""
from pathlib import Path

import pandas as pd

from src.utils import TABLES_DIR


if __name__ == "__main__":
    for csv_path in TABLES_DIR.glob("*.csv"):
        df = pd.read_csv(csv_path)
        print(f"Loaded {csv_path.name}: {len(df)} rows")
