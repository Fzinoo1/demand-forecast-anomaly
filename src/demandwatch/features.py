"""Calendar features only.

No lagged values. A lag-based model has to predict its own inputs to reach day 14,
and the errors compound in a way that is awkward to explain and easy to get wrong.
Every feature here is known for any future date, so a forecast at horizon 1 and a
forecast at horizon 14 use exactly the same information: what was observable at the
forecast origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FOURIER_ORDER = 3
TREND_SCALE = 365.25
DOW_COLUMNS = [f"dow_{i}" for i in range(1, 7)]  # Monday is the reference level


def build(df: pd.DataFrame, origin_ordinal: float | None = None) -> pd.DataFrame:
    """Feature matrix for the rows in df.

    origin_ordinal anchors the trend so that training and prediction share a scale.
    """
    dates = pd.to_datetime(df["date"])
    base = dates.map(lambda d: d.toordinal()).to_numpy(dtype=float)
    anchor = base[0] if origin_ordinal is None else origin_ordinal

    out = pd.DataFrame(index=df.index)
    out["trend"] = (base - anchor) / TREND_SCALE

    dow = dates.dt.day_of_week.to_numpy()
    for i, col in enumerate(DOW_COLUMNS, start=1):
        out[col] = (dow == i).astype(float)

    doy = dates.dt.day_of_year.to_numpy(dtype=float)
    for k in range(1, FOURIER_ORDER + 1):
        ang = 2 * np.pi * k * doy / 365.25
        out[f"sin_{k}"] = np.sin(ang)
        out[f"cos_{k}"] = np.cos(ang)

    out["is_holiday"] = df["is_holiday"].astype(float).to_numpy()
    out["is_day_after_holiday"] = df["is_day_after_holiday"].astype(float).to_numpy()
    return out
