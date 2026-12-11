"""Command line entry point: generate, backtest, detect, report."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from demandwatch import anomaly as an
from demandwatch import backtest as bt
from demandwatch.data import generate, load_csv, write_csv
from demandwatch.report import BEST_MODEL, OPERATING_LEVEL, build

ROOT = Path(__file__).resolve().parents[2]


def _load(path: str | None) -> pd.DataFrame:
    return load_csv(path) if path else generate()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="demandwatch", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write the synthetic series to CSV")
    g.add_argument("--out", default=str(ROOT / "data" / "contacts.csv"))

    b = sub.add_parser("backtest", help="rolling-origin backtest and accuracy table")
    b.add_argument("--data", default=None)
    b.add_argument("--level", type=float, default=0.90)

    d = sub.add_parser("detect", help="anomaly detection across interval widths")
    d.add_argument("--data", default=None)
    d.add_argument("--model", default=BEST_MODEL)

    r = sub.add_parser("report", help="rebuild reports/results.md and the charts")
    r.add_argument("--root", default=str(ROOT))

    a = p.parse_args(argv)

    if a.command == "generate":
        out = write_csv(a.out)
        print(f"wrote {out}")

    elif a.command == "backtest":
        preds = bt.add_intervals(bt.run(_load(a.data)), level=a.level)
        print(bt.summarise(preds).round(3).to_string(index=False))
        print()
        print(bt.error_by_horizon(preds).to_string())

    elif a.command == "detect":
        raw = bt.run(_load(a.data))
        print(an.sweep(raw, a.model).round(3).to_string(index=False))
        print()
        s = an.score(an.detect(raw, level=OPERATING_LEVEL), a.model)
        print(
            f"At {OPERATING_LEVEL:.0%}: {s['episodes_caught']}/{s['episodes_total']} incidents, "
            f"precision {s['precision']:.0%}, {s['false_alarms_per_year']:.1f} false alarms a year."
        )

    elif a.command == "report":
        print(f"wrote {build(a.root)}")


if __name__ == "__main__":
    main()
