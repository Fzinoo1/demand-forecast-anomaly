"""The backtest is where this project is either honest or worthless.

The tests that matter here are the ones that would catch leakage: an interval
calibrated on the fold it is scoring, or a model fitted on data after the origin,
would both make the numbers look good and mean nothing.
"""

import numpy as np
import pandas as pd
import pytest

from demandwatch import backtest as bt
from demandwatch.data import generate


@pytest.fixture(scope="module")
def series():
    return generate()


@pytest.fixture(scope="module")
def raw(series):
    return bt.run(series)


@pytest.fixture(scope="module")
def preds(raw):
    return bt.add_intervals(raw, level=0.90)


def test_folds_are_contiguous_and_do_not_overlap(raw):
    one = raw[raw["model"] == "seasonal_naive"].sort_values(["fold", "horizon_step"])
    dates = one.groupby("fold")["date"].agg(["min", "max"])
    assert (dates["min"].shift(-1).dropna() > dates["max"][:-1]).all()


def test_every_fold_forecasts_the_full_horizon(raw):
    counts = raw.groupby(["model", "fold"]).size().unique()
    assert set(counts) == {bt.HORIZON}


def test_forecasts_only_ever_cover_dates_after_the_origin(series, raw):
    """A fold's forecast dates must all sit beyond its training window."""
    one = raw[raw["model"] == "fourier_ridge"]
    for fold, block in one.groupby("fold"):
        origin_index = bt.BURN_IN + fold * bt.STEP
        last_train_date = series["date"].iloc[origin_index - 1]
        assert block["date"].min() > last_train_date


def test_seasonal_naive_scores_mase_of_about_one(preds):
    """MASE is scaled by in-sample seasonal-naive error, so that model must score ~1.

    This is the arithmetic check on the metric itself. If this drifts, MASE is wrong
    and every other number in the report is being compared against a broken yardstick.
    """
    summary = bt.summarise(preds).set_index("model")
    assert summary.loc["seasonal_naive", "mase"] == pytest.approx(1.0, abs=0.08)


def test_the_feature_models_beat_the_baseline(preds):
    summary = bt.summarise(preds).set_index("model")
    naive = summary.loc["seasonal_naive", "mase"]
    assert summary.loc["fourier_ridge", "mase"] < naive
    assert summary.loc["gradient_boosted", "mase"] < naive


def test_mase_scale_matches_the_training_window(series):
    train = series.iloc[:800]
    y = train["contacts"].to_numpy(dtype=float)
    expected = np.mean(np.abs(y[7:] - y[:-7]))
    assert bt.seasonal_naive_scale(train) == pytest.approx(expected)


def test_scale_is_undefined_for_a_window_shorter_than_the_season(series):
    assert np.isnan(bt.seasonal_naive_scale(series.iloc[:5]))


def test_early_folds_get_no_interval(preds):
    """Before there are out-of-sample residuals there is nothing to calibrate from."""
    first = preds["fold"].min()
    early = preds[preds["fold"] < first + 4]
    assert early["lower"].isna().all()
    assert early["covered"].isna().all()


def test_intervals_use_only_earlier_folds(raw):
    """Recompute one fold's bounds by hand from the folds before it."""
    out = bt.add_intervals(raw, level=0.90)
    block = out[out["model"] == "fourier_ridge"]
    fold = sorted(block.loc[block["lower"].notna(), "fold"].unique())[3]

    past = block[block["fold"] < fold]["relative_error"].to_numpy()
    lo_q, hi_q = np.quantile(past, [0.05, 0.95])

    row = block[block["fold"] == fold].iloc[0]
    assert row["lower"] == pytest.approx(max(row["predicted"] * (1 + lo_q), 0.0))
    assert row["upper"] == pytest.approx(row["predicted"] * (1 + hi_q))


def test_later_data_cannot_change_an_earlier_interval(raw):
    """Truncating the future leaves earlier folds' intervals untouched."""
    full = bt.add_intervals(raw, level=0.90)
    cut_fold = raw["fold"].max() - 10
    truncated = bt.add_intervals(raw[raw["fold"] <= cut_fold].copy(), level=0.90)

    key = ["model", "fold", "horizon_step"]
    a = full[full["fold"] <= cut_fold].set_index(key)["lower"].dropna()
    b = truncated.set_index(key)["lower"].dropna()
    common = a.index.intersection(b.index)
    assert len(common) > 100
    np.testing.assert_allclose(a.loc[common].to_numpy(), b.loc[common].to_numpy())


def test_coverage_lands_near_the_nominal_level(preds):
    summary = bt.summarise(preds).set_index("model")
    cov = summary.loc["fourier_ridge", "coverage_normal_days"]
    assert 0.85 <= cov <= 0.95, f"90% interval covered {cov:.1%} of normal days"


def test_a_wider_level_gives_a_wider_interval(raw):
    narrow = bt.add_intervals(raw, level=0.80)
    wide = bt.add_intervals(raw, level=0.99)
    key = ["model", "fold", "horizon_step"]
    n = narrow.set_index(key)[["lower", "upper"]].dropna()
    w = wide.set_index(key)[["lower", "upper"]].dropna()
    common = n.index.intersection(w.index)
    assert (w.loc[common, "upper"] >= n.loc[common, "upper"] - 1e-9).all()
    assert (w.loc[common, "lower"] <= n.loc[common, "lower"] + 1e-9).all()


def test_accuracy_excludes_anomalous_days(preds):
    summary = bt.summarise(preds).set_index("model")
    clean = int((~preds[preds["model"] == "fourier_ridge"]["is_anomaly"]).sum())
    assert summary.loc["fourier_ridge", "n"] == clean


def test_horizon_is_confounded_with_weekday(raw):
    """Documents the trap the report warns about, so nobody quietly 'fixes' the step.

    The step between origins is a whole number of weeks, so each horizon step always
    lands on the same weekday. Any reading of error across horizon is also reading
    error across weekday.
    """
    one = raw[raw["model"] == "fourier_ridge"].copy()
    one["dow"] = pd.to_datetime(one["date"]).dt.day_of_week
    assert bt.STEP % 7 == 0
    assert (one.groupby("horizon_step")["dow"].nunique() == 1).all()


def test_error_by_horizon_names_the_weekday(preds):
    table = bt.error_by_horizon(preds)
    assert "weekday" in table.columns
    assert len(table) == bt.HORIZON
