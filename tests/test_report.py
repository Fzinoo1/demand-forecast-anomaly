"""The report is generated, so the generator is tested. CI checks it has no diff."""

import pandas as pd
import pytest

from demandwatch import cli
from demandwatch.report import OPERATING_LEVEL, build


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("report")
    return build(root), root


def test_writes_the_report_and_both_charts(built):
    out, root = built
    assert out.exists() and out.name == "results.md"
    assert (root / "reports" / "forecast.png").stat().st_size > 10_000
    assert (root / "reports" / "anomalies.png").stat().st_size > 10_000


def test_report_states_the_headline_numbers(built):
    text = built[0].read_text(encoding="utf-8")
    for expected in ("MASE", "seasonal_naive", "fourier_ridge", "Limitations", "incidents"):
        assert expected in text


def test_report_keeps_the_weekday_warning(built):
    """The horizon confound must stay in writing; it is the easiest thing to misread."""
    text = built[0].read_text(encoding="utf-8").lower()
    assert "confounded" in text and "weekday" in text


def test_report_is_deterministic(tmp_path):
    a = build(tmp_path / "a").read_text(encoding="utf-8")
    b = build(tmp_path / "b").read_text(encoding="utf-8")
    assert a == b


def test_operating_level_is_one_of_the_swept_levels():
    from demandwatch import anomaly as an
    from demandwatch import backtest as bt
    from demandwatch.data import generate

    sweep = an.sweep(bt.run(generate()), "fourier_ridge")
    assert OPERATING_LEVEL in set(sweep["level"])


def test_cli_generate_writes_a_loadable_csv(tmp_path):
    out = tmp_path / "contacts.csv"
    cli.main(["generate", "--out", str(out)])
    df = pd.read_csv(out, parse_dates=["date"])
    assert len(df) > 2000
    assert {"contacts", "is_anomaly", "anomaly_cause"} <= set(df.columns)


def test_cli_rejects_an_unknown_command():
    with pytest.raises(SystemExit):
        cli.main(["nonsense"])
