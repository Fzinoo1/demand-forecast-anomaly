"""Three forecasters sharing one interface, so the backtest treats them alike.

SeasonalNaive is the baseline and is not window dressing. A forecast that cannot
beat "the same weekday last week" has earned nothing, and on strongly weekly data
that baseline is harder to beat than people expect.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from demandwatch.features import build

SEASON = 7


class Forecaster(Protocol):
    name: str

    def fit(self, history: pd.DataFrame) -> Forecaster: ...
    def predict(self, future: pd.DataFrame) -> np.ndarray: ...


class SeasonalNaive:
    """Predict the most recent observation on the same weekday."""

    name = "seasonal_naive"

    def __init__(self, season: int = SEASON) -> None:
        self.season = season
        self._by_dow: dict[int, float] = {}

    def fit(self, history: pd.DataFrame) -> SeasonalNaive:
        h = history.sort_values("date")
        dates = pd.to_datetime(h["date"])
        self._by_dow = {}
        for dow, group in h.groupby(dates.dt.day_of_week):
            self._by_dow[int(dow)] = float(group["contacts"].iloc[-1])
        self._fallback = float(h["contacts"].iloc[-1])
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        dow = pd.to_datetime(future["date"]).dt.day_of_week.to_numpy()
        return np.array([self._by_dow.get(int(d), self._fallback) for d in dow])


class _FeatureModel:
    name = "feature_model"

    def __init__(self, estimator) -> None:
        self.estimator = estimator
        self._anchor: float | None = None

    def fit(self, history: pd.DataFrame) -> _FeatureModel:
        self._anchor = float(pd.to_datetime(history["date"]).iloc[0].toordinal())
        X = build(history, self._anchor)
        y = history["contacts"].to_numpy(dtype=float)
        self.estimator.fit(X, y)
        return self

    def predict(self, future: pd.DataFrame) -> np.ndarray:
        X = build(future, self._anchor)
        return np.clip(self.estimator.predict(X), 0, None)


class FourierRidge(_FeatureModel):
    """Ridge regression on weekday, annual Fourier terms, trend and holiday flags."""

    name = "fourier_ridge"

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__(Ridge(alpha=alpha))


class GradientBoosted(_FeatureModel):
    """Gradient boosting on the same features, to see whether the extra flexibility pays."""

    name = "gradient_boosted"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(
            HistGradientBoostingRegressor(
                max_depth=4,
                max_iter=300,
                learning_rate=0.06,
                min_samples_leaf=15,
                random_state=seed,
            )
        )


def default_models() -> list[Forecaster]:
    return [SeasonalNaive(), FourierRidge(), GradientBoosted()]
