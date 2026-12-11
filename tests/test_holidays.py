"""Bank holidays are computed, so the computation gets tested against known dates."""

from datetime import date

import pytest

from demandwatch.holidays import bank_holidays, easter_sunday, holidays_between

KNOWN_EASTER = {
    2021: date(2021, 4, 4),
    2022: date(2022, 4, 17),
    2023: date(2023, 4, 9),
    2024: date(2024, 3, 31),
    2025: date(2025, 4, 20),
    2026: date(2026, 4, 5),
    2027: date(2027, 3, 28),
}


@pytest.mark.parametrize("year,expected", sorted(KNOWN_EASTER.items()))
def test_easter_matches_known_dates(year, expected):
    assert easter_sunday(year) == expected


def test_2025_holidays_match_the_published_dates():
    assert sorted(bank_holidays(2025)) == [
        date(2025, 1, 1),
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 5),
        date(2025, 5, 26),
        date(2025, 8, 25),
        date(2025, 12, 25),
        date(2025, 12, 26),
    ]


def test_new_year_substitutes_when_it_falls_at_a_weekend():
    # 1 January 2022 was a Saturday.
    assert date(2022, 1, 3) in bank_holidays(2022)
    assert date(2022, 1, 1) not in bank_holidays(2022)


def test_christmas_pair_never_collides():
    """Whatever the weekday, the two December holidays land on two distinct weekdays."""
    for year in range(2021, 2036):
        dec = sorted(d for d in bank_holidays(year) if d.month == 12)
        assert len(dec) == 2
        assert len(set(dec)) == 2
        assert all(d.weekday() < 5 for d in dec)


def test_always_eight_standard_holidays():
    for year in range(2021, 2036):
        assert len(bank_holidays(year)) == 8


def test_holidays_between_filters_to_the_window():
    out = holidays_between(date(2025, 4, 1), date(2025, 5, 31))
    assert sorted(out) == [
        date(2025, 4, 18),
        date(2025, 4, 21),
        date(2025, 5, 5),
        date(2025, 5, 26),
    ]
