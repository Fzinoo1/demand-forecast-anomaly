"""Each forecaster has to do what its name says, and the baseline has to be real."""

import numpy as np
import pandas as pd
import pytest

from demandwatch.data import generate
from demandwatch.features import DOW_COLUMNS, build
from demandwatch.models import FourierRidge, GradientBoosted, SeasonalNaive, default_models


@pytest.fixture(scope="module")
def series():
    return generate()


def test_features_have_no_missing_values(series):
    X = build(series)
    assert X.notna().all().all()
    assert len(X) == len(series)


def test_weekday_dummies_are_one_hot_with_monday_as_reference(series):
    X = build(series)
    rows = X[DOW_COLUMNS].sum(axis=1)
    assert set(rows.unique()) <= {0.0, 1.0}
    mondays = pd.to_datetime(series["date"]).dt.day_of_week == 0
    assert (rows[mondays.to_numpy()] == 0).all()


def test_features_need_nothing_but_the_calendar(series):
    """Future rows produce features without any observed value, so no recursion is needed."""
    future = series.iloc[-10:].drop(columns=["contacts"])
    future = future.assign(contacts=np.nan)
    X = build(future)
    assert X.notna().all().all()


def test_seasonal_naive_repeats_the_last_matching_weekday(series):
    train = series.iloc[:400]
    future = series.iloc[400:414]
    model = SeasonalNaive().fit(train)
    pred = model.predict(future)
    for i in range(len(future)):
        dow = pd.Timestamp(future["date"].iloc[i]).day_of_week
        same = train[pd.to_datetime(train["date"]).dt.day_of_week == dow]
        assert pred[i] == pytest.approx(float(same["contacts"].iloc[-1]))


def test_feature_models_beat_the_baseline_on_a_holdout(series):
    train, test = series.iloc[:-56], series.iloc[-56:]
    actual = test["contacts"].to_numpy(dtype=float)
    naive_mae = np.abs(SeasonalNaive().fit(train).predict(test) - actual).mean()
    for model in (FourierRidge(), GradientBoosted()):
        mae = np.abs(model.fit(train).predict(test) - actual).mean()
        assert mae < naive_mae, f"{model.name} did not beat seasonal naive"


def test_predictions_are_never_negative(series):
    train, test = series.iloc[:-56], series.iloc[-56:]
    for model in default_models():
        assert (model.fit(train).predict(test) >= 0).all()


def test_models_are_deterministic(series):
    train, test = series.iloc[:-56], series.iloc[-56:]
    for factory in (SeasonalNaive, FourierRidge, GradientBoosted):
        a = factory().fit(train).predict(test)
        b = factory().fit(train).predict(test)
        np.testing.assert_allclose(a, b)


def test_every_default_model_has_a_distinct_name():
    names = [m.name for m in default_models()]
    assert len(names) == len(set(names)) == 3
