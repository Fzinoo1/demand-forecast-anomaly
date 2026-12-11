"""Rolling-origin backtest.

A single train/test split on a time series measures one draw of one period. This
refits at every origin and forecasts the next fortnight, which is how the model
would be used, and gives 50-odd forecasts to average over.

Intervals are conformal and strictly out of sample: the quantiles applied to fold i
come from the residuals of folds before it, never from fold i and never from the
training data. In-sample residuals would be far too narrow.

Residuals are relative, (actual - predicted) / predicted, because these are counts:
the spread on a Monday of 550 is not the spread on a Sunday of 170, and an absolute
interval would be too wide on quiet days and too tight on busy ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from demandwatch.models import SEASON, Forecaster, default_models

HORIZON = 14
STEP = 14
BURN_IN = 730  # two years before the first forecast origin


def seasonal_naive_scale(history: pd.DataFrame, season: int = SEASON) -> float:
    """In-sample mean absolute seasonal difference: the denominator of MASE."""
    y = history["contacts"].to_numpy(dtype=float)
    if len(y) <= season:
        return float("nan")
    return float(np.mean(np.abs(y[season:] - y[:-season])))


def run(
    df: pd.DataFrame,
    models: list[Forecaster] | None = None,
    horizon: int = HORIZON,
    step: int = STEP,
    burn_in: int = BURN_IN,
) -> pd.DataFrame:
    """One row per (fold, model, forecast date)."""
    models = default_models() if models is None else models
    df = df.sort_values("date").reset_index(drop=True)
    rows = []

    fold = 0
    origin = burn_in
    while origin + horizon <= len(df):
        train = df.iloc[:origin]
        future = df.iloc[origin : origin + horizon]
        scale = seasonal_naive_scale(train)

        for model in models:
            model.fit(train)
            pred = model.predict(future)
            for k in range(len(future)):
                actual = float(future["contacts"].iloc[k])
                rows.append(
                    {
                        "fold": fold,
                        "model": model.name,
                        "date": future["date"].iloc[k],
                        "horizon_step": k + 1,
                        "actual": actual,
                        "predicted": float(pred[k]),
                        "scale": scale,
                        "is_anomaly": bool(future["is_anomaly"].iloc[k]),
                    }
                )
        fold += 1
        origin += step

    out = pd.DataFrame(rows)
    out["error"] = out["actual"] - out["predicted"]
    out["abs_error"] = out["error"].abs()
    out["scaled_error"] = out["abs_error"] / out["scale"]
    out["relative_error"] = out["error"] / out["predicted"].clip(lower=1.0)
    return out


def add_intervals(preds: pd.DataFrame, level: float = 0.90, min_folds: int = 4) -> pd.DataFrame:
    """Conformal interval per row from the relative residuals of earlier folds only.

    Rows in the first min_folds folds get no interval: there is not yet enough
    out-of-sample evidence to calibrate one, and inventing one would be worse.
    """
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    out = preds.sort_values(["model", "fold", "horizon_step"]).copy()
    out["lower"] = np.nan
    out["upper"] = np.nan

    for model, block in out.groupby("model", sort=False):
        folds = sorted(block["fold"].unique())
        for f in folds:
            if f < folds[0] + min_folds:
                continue
            past = block[block["fold"] < f]["relative_error"].to_numpy()
            if past.size < 30:
                continue
            lo, hi = np.quantile(past, [lo_q, hi_q])
            mask = (out["model"] == model) & (out["fold"] == f)
            p = out.loc[mask, "predicted"]
            out.loc[mask, "lower"] = (p * (1 + lo)).clip(lower=0)
            out.loc[mask, "upper"] = p * (1 + hi)

    covered = (out["actual"] >= out["lower"]) & (out["actual"] <= out["upper"])
    out["covered"] = covered.astype("boolean")
    out.loc[out["lower"].isna(), "covered"] = pd.NA
    return out


@dataclass(frozen=True)
class ModelSummary:
    model: str
    mae: float
    mase: float
    bias: float
    mape: float
    coverage: float
    coverage_normal_days: float
    n: int


def summarise(preds: pd.DataFrame, level: float = 0.90) -> pd.DataFrame:
    """Per-model accuracy. Anomaly days are excluded from the accuracy figures.

    Nobody expects a calendar model to predict a telephony failure. Leaving those
    days in would measure the size of the injected anomalies, not forecast quality.
    They are kept for coverage, where they are the point.
    """
    rows = []
    for model, block in preds.groupby("model", sort=False):
        clean = block[~block["is_anomaly"]]
        scored = block[block["lower"].notna()] if "lower" in block else block.iloc[0:0]
        scored_clean = scored[~scored["is_anomaly"]] if len(scored) else scored
        rows.append(
            ModelSummary(
                model=model,
                mae=float(clean["abs_error"].mean()),
                mase=float(clean["scaled_error"].mean()),
                bias=float(clean["error"].mean()),
                mape=float((clean["abs_error"] / clean["actual"]).mean() * 100),
                coverage=float(scored["covered"].mean()) if len(scored) else float("nan"),
                coverage_normal_days=(
                    float(scored_clean["covered"].mean()) if len(scored_clean) else float("nan")
                ),
                n=int(len(clean)),
            ).__dict__
        )
    return pd.DataFrame(rows).sort_values("mase").reset_index(drop=True)


def error_by_horizon(preds: pd.DataFrame) -> pd.DataFrame:
    """Percentage error by horizon step. Expected to be flat: the features are calendar
    only, so nothing is fed back in and a day-14 forecast is no harder than a day-1 one.

    Read this table with care. The step between origins is 14 days, a whole number of
    weeks, so horizon step 1 is always a Monday, step 7 always a Sunday, and so on.
    Horizon is perfectly confounded with day of week. Absolute error therefore appears
    to fall across the fortnight purely because step 14 is a Sunday with a third of
    Monday's volume. Percentage error is used here to take most of that out, but the
    confound cannot be removed without changing the step to a value coprime with 7.
    """
    clean = preds[~preds["is_anomaly"]].copy()
    clean["pct_error"] = clean["abs_error"] / clean["actual"] * 100
    out = clean.groupby(["model", "horizon_step"])["pct_error"].mean().unstack("model")
    out["weekday"] = clean.groupby("horizon_step")["date"].first().dt.day_name()
    return out.round(2)
