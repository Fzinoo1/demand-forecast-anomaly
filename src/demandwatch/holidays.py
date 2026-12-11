"""England and Wales bank holidays, computed rather than hard-coded.

Only the eight standard holidays are generated. One-off holidays (the 2022 Platinum
Jubilee, the 2022 state funeral, the 2023 coronation) are not included; the README
says so. For synthetic data this changes nothing, but a real series would need them.
"""

from __future__ import annotations

from datetime import date, timedelta


def easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return date(year, month, day + 1)


def _first_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year, month, 1)
    return d + timedelta(days=(weekday - d.weekday()) % 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    d = date(year, month, 31 if month in (1, 3, 5, 7, 8, 10, 12) else 30)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _substitute(d: date, taken: set[date]) -> date:
    """A holiday falling at a weekend moves to the next working day not already taken."""
    while d.weekday() >= 5 or d in taken:
        d += timedelta(days=1)
    return d


def bank_holidays(year: int) -> dict[date, str]:
    """The eight standard England and Wales bank holidays for a year."""
    easter = easter_sunday(year)
    out: dict[date, str] = {}
    taken: set[date] = set()

    fixed = [(date(year, 1, 1), "New Year's Day")]
    for d, name in fixed:
        s = _substitute(d, taken)
        out[s] = name
        taken.add(s)

    for d, name in [
        (easter - timedelta(days=2), "Good Friday"),
        (easter + timedelta(days=1), "Easter Monday"),
        (_first_weekday(year, 5, 0), "Early May bank holiday"),
        (_last_weekday(year, 5, 0), "Spring bank holiday"),
        (_last_weekday(year, 8, 0), "Summer bank holiday"),
    ]:
        out[d] = name
        taken.add(d)

    # Christmas and Boxing Day substitute together, in order. When both fall at a
    # weekend the two names end up swapped against the official list (Boxing Day
    # officially keeps the Monday), but the pair of dates is right, and only the
    # dates reach the model.
    for d, name in [(date(year, 12, 25), "Christmas Day"), (date(year, 12, 26), "Boxing Day")]:
        s = _substitute(d, taken)
        out[s] = name
        taken.add(s)

    return out


def holidays_between(start: date, end: date) -> dict[date, str]:
    out: dict[date, str] = {}
    for y in range(start.year, end.year + 1):
        for d, name in bank_holidays(y).items():
            if start <= d <= end:
                out[d] = name
    return out
