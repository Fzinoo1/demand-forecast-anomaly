"""The generator has to be reproducible and has to label what it injects."""

from datetime import date

import numpy as np
import pandas as pd

from demandwatch.data import ANOMALIES, END, START, generate, load_csv, write_csv


def test_is_reproducible_for_a_seed():
    a, b = generate(), generate()
    pd.testing.assert_frame_equal(a, b)


def test_a_different_seed_gives_a_different_series():
    assert not generate().equals(generate(seed=1))


def test_covers_the_declared_range():
    df = generate()
    assert df["date"].min().date() == START
    assert df["date"].max().date() == END
    assert len(df) == (END - START).days + 1


def test_every_injected_anomaly_day_is_labelled():
    df = generate().set_index("date")
    expected = 0
    for a in ANOMALIES:
        for k in range(a.days):
            d = pd.Timestamp(a.start) + pd.Timedelta(days=k)
            if START <= d.date() <= END:
                assert bool(df.loc[d, "is_anomaly"]), f"{d.date()} not labelled"
                assert df.loc[d, "anomaly_cause"] == a.cause
                expected += 1
    assert int(df["is_anomaly"].sum()) == expected


def test_no_day_is_labelled_without_an_injected_cause():
    df = generate()
    flagged = df[df["is_anomaly"]]
    assert (flagged["anomaly_cause"].str.len() > 0).all()


def test_anomalies_are_a_small_minority():
    df = generate()
    assert 0 < df["is_anomaly"].mean() < 0.05


def test_weekends_are_quieter_than_weekdays():
    df = generate()
    dow = df["date"].dt.day_of_week
    assert df.loc[dow >= 5, "contacts"].mean() < df.loc[dow < 5, "contacts"].mean() * 0.7


def test_bank_holidays_are_quieter_than_ordinary_days():
    df = generate()
    ordinary = df[~df["is_holiday"] & ~df["is_anomaly"] & (df["date"].dt.day_of_week < 5)]
    holiday = df[df["is_holiday"] & ~df["is_anomaly"]]
    assert holiday["contacts"].mean() < ordinary["contacts"].mean() * 0.6


def test_counts_are_overdispersed_relative_to_poisson():
    """Gamma-Poisson, so within a weekday the variance should exceed the mean."""
    df = generate()
    mondays = df[(df["date"].dt.day_of_week == 0) & ~df["is_anomaly"] & ~df["is_holiday"]]
    assert mondays["contacts"].var() > mondays["contacts"].mean()


def test_counts_are_non_negative_integers():
    c = generate()["contacts"]
    assert (c >= 0).all()
    assert c.dtype.kind in "iu"


def test_csv_round_trip(tmp_path):
    df = generate()
    p = write_csv(tmp_path / "contacts.csv", df)
    back = load_csv(p)
    assert len(back) == len(df)
    assert back["is_anomaly"].sum() == df["is_anomaly"].sum()
    assert np.array_equal(back["contacts"].to_numpy(), df["contacts"].to_numpy())


def test_anomaly_dates_are_inside_the_series():
    for a in ANOMALIES:
        assert START <= a.start <= END, a
    assert isinstance(ANOMALIES[0].start, date)
