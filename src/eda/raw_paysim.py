"""Load only the raw PaySim columns that the P2 analyses need.

Hypothesis tests (task 21), RFM (task 19) and the raw-column EDA (task 7) use only
original PaySim columns. Reading them straight from the Kaggle CSV keeps these
analyses independent of the synthetic data version (v1/v2) and of the processing
pipeline, and needs well under 1 GB of RAM.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

import pandas as pd

from src.config import DATA_VERSION, OUT_ROOT, RAW_DATA_PATH

# P2 output paths (kept here so src/config.py, owned by P1, does not need to change)
REPORTS_DIR = f"{OUT_ROOT}/reports"
FIGURES_DIR = f"{OUT_ROOT}/reports/figures"
DOCS_DIR = f"{OUT_ROOT}/docs"

_DTYPES = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def report_metadata() -> dict[str, str]:
    return {"data_version": DATA_VERSION, "created_at": datetime.now(timezone.utc).isoformat()}


def load_raw(
    columns: Iterable[str] = ("step", "type", "amount", "isFraud"),
    max_step: Optional[int] = None,
    path: str = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Read selected PaySim columns in file order (file order = time order within a step)."""
    cols = list(dict.fromkeys(list(columns) + (["step"] if max_step is not None else [])))
    df = pd.read_csv(path, usecols=cols, dtype={c: _DTYPES[c] for c in cols})
    if max_step is not None:
        df = df.loc[df["step"] <= max_step].reset_index(drop=True)
    return df
