"""Synthetic daily contact volumes for a service desk, with labelled anomalies.

The series is invented. It is built from parts that are stated here rather than
fitted to anything, so every property the models are asked to learn is known:

  level + trend
  weekly seasonality      Monday heaviest, weekend light
  annual seasonality      winter peak, August trough
  bank holiday effect     sharp drop on the day, bounce on the next working day
  overdispersed counts    Gamma-Poisson, so the variance exceeds the mean

Anomalies are injected at fixed dates with a recorded cause, and the labels are
written to the CSV. Without labels an anomaly detector can only be eyeballed, and
"the red dots look about right" is not a result.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from demandwatch.holidays import holidays_between

START = date(2021, 1, 1)
END = date(2026, 11, 30)
SEED = 20261211

BASE_LEVEL = 420.0
TREND_PER_DAY = 0.030
DOW_MULTIPLIER = {0: 1.28, 1: 1.14, 2: 1.06, 3: 1.02, 4: 0.95, 5: 0.46, 6: 0.38}
ANNUAL_AMPLITUDE = 0.11
HOLIDAY_MULTIPLIER = 0.32
DAY_AFTER_HOLIDAY_MULTIPLIER = 1.22
DISPERSION_K = 60.0  # larger is closer to Poisson


@dataclass(frozen=True)
class Anomaly:
    start: date
    days: int
    multiplier: float
    cause: str


ANOMALIES: tuple[Anomaly, ...] = (
    Anomaly(date(2021, 4, 13), 2, 1.79, "upstream payment system outage"),
    Anomaly(date(2021, 11, 25), 1, 0.42, "telephony failure"),
    Anomaly(date(2022, 5, 17), 2, 1.85, "upstream payment system outage"),
    Anomaly(date(2022, 12, 12), 1, 0.44, "snow, site closed"),
    Anomaly(date(2023, 3, 21), 3, 1.62, "billing error, mass contact"),
    Anomaly(date(2023, 9, 6), 1, 0.41, "telephony failure"),
    Anomaly(date(2023, 11, 14), 4, 1.31, "tariff change, sustained"),
    Anomaly(date(2024, 2, 14), 2, 1.74, "upstream payment system outage"),
    Anomaly(date(2024, 7, 2), 5, 1.38, "product recall, sustained"),
    Anomaly(date(2024, 11, 19), 1, 0.38, "telephony failure"),
    Anomaly(date(2025, 1, 28), 2, 1.92, "security incident, mass contact"),
    Anomaly(date(2025, 6, 10), 4, 1.34, "pricing change, sustained"),
    Anomaly(date(2025, 10, 7), 1, 0.43, "snow, site closed"),
    Anomaly(date(2026, 3, 3), 2, 1.68, "billing error, mass contact"),
    Anomaly(date(2026, 6, 23), 1, 0.40, "telephony failure"),
    Anomaly(date(2026, 9, 15), 3, 1.45, "service migration, sustained"),
)


def _annual_component(day_of_year: np.ndarray) -> np.ndarray:
    """One cosine, peaking in early January and troughing in early July."""
    return 1.0 + ANNUAL_AMPLITUDE * np.cos(2 * np.pi * (day_of_year - 5) / 365.25)


def generate(start: date = START, end: date = END, seed: int = SEED) -> pd.DataFrame:
    """Build the series. Reproducible for a given seed."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    n = len(days)

    hol = holidays_between(start, end)
    hol_dates = set(hol)

    t = np.arange(n, dtype=float)
    dow = np.array([d.weekday() for d in days])
    doy = np.array([d.timetuple().tm_yday for d in days], dtype=float)

    mu = (BASE_LEVEL + TREND_PER_DAY * t) * np.array([DOW_MULTIPLIER[w] for w in dow])
    mu *= _annual_component(doy)

    is_holiday = np.array([d.date() in hol_dates for d in days])
    mu = np.where(is_holiday, mu * HOLIDAY_MULTIPLIER, mu)

    # The working day after a bank holiday absorbs the deferred contacts.
    after = np.zeros(n, dtype=bool)
    for i in range(1, n):
        prev = days[i - 1].date()
        if prev in hol_dates and not is_holiday[i] and dow[i] < 5:
            after[i] = True
    mu = np.where(after, mu * DAY_AFTER_HOLIDAY_MULTIPLIER, mu)

    # Injected anomalies, recorded so the detector can be scored.
    label = np.zeros(n, dtype=bool)
    cause = np.array([""] * n, dtype=object)
    index = {d.date(): i for i, d in enumerate(days)}
    for a in ANOMALIES:
        for k in range(a.days):
            d = a.start + timedelta(days=k)
            i = index.get(d)
            if i is None:
                continue
            mu[i] *= a.multiplier
            label[i] = True
            cause[i] = a.cause

    # Gamma-Poisson: counts with more spread than a Poisson of the same mean.
    rate = rng.gamma(shape=DISPERSION_K, scale=mu / DISPERSION_K)
    contacts = rng.poisson(rate)

    return pd.DataFrame(
        {
            "date": days,
            "contacts": contacts.astype(int),
            "is_holiday": is_holiday,
            "is_day_after_holiday": after,
            "is_anomaly": label,
            "anomaly_cause": cause,
        }
    )


def write_csv(path: str | Path, df: pd.DataFrame | None = None) -> Path:
    df = generate() if df is None else df
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(p, index=False)
    return p


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["anomaly_cause"] = df["anomaly_cause"].fillna("")
    return df
