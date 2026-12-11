"""Detection maths on hand-built cases, then the real sweep for behaviour."""

import pandas as pd
import pytest

from demandwatch import anomaly as an
from demandwatch import backtest as bt
from demandwatch.data import generate


def _frame(rows) -> pd.DataFrame:
    """Minimal frame shaped like detect() output, for checking the scoring arithmetic."""
    df = pd.DataFrame(rows)
    df["model"] = "m"
    df["lower"] = 0.0
    df["upper"] = 1.0
    return df


def test_episode_grouping_joins_consecutive_days():
    dates = pd.Series(pd.date_range("2025-01-01", periods=10, freq="D"))
    mask = pd.Series([True, True, False, False, True, False, False, True, True, True])
    spans = an._episodes(dates, mask)
    assert [(s.date().isoformat(), e.date().isoformat()) for s, e in spans] == [
        ("2025-01-01", "2025-01-02"),
        ("2025-01-05", "2025-01-05"),
        ("2025-01-08", "2025-01-10"),
    ]


def test_episode_grouping_handles_nothing_flagged():
    dates = pd.Series(pd.date_range("2025-01-01", periods=3, freq="D"))
    assert an._episodes(dates, pd.Series([False, False, False])) == []


def test_scoring_arithmetic_on_a_known_case():
    dates = pd.date_range("2025-01-01", periods=8, freq="D")
    #                 0      1      2      3      4      5      6      7
    truth = [False, True, True, False, False, True, False, False]
    flags = [False, True, False, True, False, False, False, False]
    df = _frame({"date": dates, "is_anomaly": truth, "flagged": flags})

    s = an.score(df, "m")
    assert (s["precision"], s["recall_day"]) == (pytest.approx(0.5), pytest.approx(1 / 3))
    assert s["episodes_total"] == 2  # days 1-2, and day 5
    assert s["episodes_caught"] == 1  # the first, caught on day 1
    assert s["recall_episode"] == pytest.approx(0.5)
    assert s["false_alarms"] == 1
    assert s["days_evaluated"] == 8


def test_a_multi_day_incident_caught_once_counts_as_caught():
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    df = _frame(
        {
            "date": dates,
            "is_anomaly": [True, True, True, True, False],
            "flagged": [False, False, False, True, False],
        }
    )
    s = an.score(df, "m")
    assert s["recall_day"] == pytest.approx(0.25)
    assert s["recall_episode"] == pytest.approx(1.0)


def test_rows_without_an_interval_are_not_scored():
    dates = pd.date_range("2025-01-01", periods=4, freq="D")
    df = _frame({"date": dates, "is_anomaly": [True] * 4, "flagged": [True] * 4})
    df.loc[:1, "lower"] = None
    assert an.score(df, "m")["days_evaluated"] == 2


def test_unknown_model_scores_nothing():
    dates = pd.date_range("2025-01-01", periods=2, freq="D")
    df = _frame({"date": dates, "is_anomaly": [False, False], "flagged": [False, False]})
    assert an.score(df, "other") == {}


@pytest.fixture(scope="module")
def raw():
    return bt.run(generate())


class TestAgainstTheRealSeries:
    def test_direction_matches_which_bound_was_crossed(self, raw):
        d = an.detect(raw, level=0.99)
        hit = d[d["flagged"]]
        assert len(hit) > 0
        spikes = hit[hit["direction"] == "spike"]
        drops = hit[hit["direction"] == "drop"]
        assert (spikes["actual"] > spikes["upper"]).all()
        assert (drops["actual"] < drops["lower"]).all()
        assert (hit[~hit["flagged"].isna()]["direction"] != "").all()

    def test_unflagged_rows_carry_no_direction(self, raw):
        d = an.detect(raw, level=0.99)
        assert (d.loc[~d["flagged"], "direction"] == "").all()

    def test_widening_the_interval_trades_recall_for_precision(self, raw):
        sweep = an.sweep(raw, "fourier_ridge", levels=(0.95, 0.98, 0.99, 0.995))
        assert sweep["precision"].is_monotonic_increasing
        assert sweep["recall_day"].is_monotonic_decreasing
        assert sweep["false_alarms_per_year"].is_monotonic_decreasing

    def test_the_detector_finds_most_incidents_at_the_operating_level(self, raw):
        s = an.score(an.detect(raw, level=0.98), "fourier_ridge")
        assert s["episodes_total"] >= 10
        assert s["recall_episode"] >= 0.75
        assert s["false_alarms_per_year"] < 10

    def test_bank_holidays_are_not_reported_as_incidents(self, raw):
        """The point of detecting on forecast residuals rather than a rolling mean."""
        df = generate().set_index("date")
        d = an.detect(raw, level=0.98)
        d = d[(d["model"] == "fourier_ridge") & d["flagged"]]
        holiday_flags = df.loc[pd.to_datetime(d["date"]), "is_holiday"]
        assert holiday_flags.mean() < 0.15
