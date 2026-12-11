# demandwatch

Daily contact-demand forecasting with interval-based anomaly detection, backtested
against a seasonal-naive baseline. Synthetic data. Python 3.11+.

## Layout

- `src/demandwatch/data.py`: the synthetic generator. Anomalies are injected at fixed
  dates and labelled, so the detector can be scored rather than eyeballed.
- `src/demandwatch/features.py`: calendar features only, no lags, so a day-14 forecast
  uses exactly what a day-1 forecast uses.
- `src/demandwatch/models.py`: `SeasonalNaive` (the baseline), `FourierRidge`,
  `GradientBoosted`. One interface.
- `src/demandwatch/backtest.py`: rolling origin, MASE, conformal intervals from
  earlier folds only.
- `src/demandwatch/anomaly.py`: detection is "outside the forecast interval"; scoring
  is day level and incident level.
- `src/demandwatch/report.py`: writes `reports/results.md` and both charts.

## Commands

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
demandwatch generate     # rewrite data/contacts.csv
demandwatch backtest     # accuracy table and error by horizon
demandwatch detect       # precision and recall across interval widths
demandwatch report       # rebuild reports/results.md and the charts
```

## Rules

- Run ruff and pytest before every commit.
- Never put a number in `reports/results.md` by hand. Everything there is computed by
  `report.py`, and CI fails if regenerating produces a diff.
- The seasonal-naive baseline stays in every comparison. A model that cannot beat
  "the same weekday last week" has earned nothing.
- Intervals are calibrated only from folds before the one being scored. Two tests
  guard this (`test_intervals_use_only_earlier_folds`,
  `test_later_data_cannot_change_an_earlier_interval`). Do not weaken them.
- `STEP` is a multiple of 7, so horizon step is perfectly confounded with day of week.
  `test_horizon_is_confounded_with_weekday` records this on purpose. If you change
  `STEP`, update that test and the warning in the report rather than deleting either.
- Accuracy figures exclude anomalous days; coverage and detection keep them.
- Anything added to the limitations section stays until it is actually fixed.
- British English in docs and user-facing text.
