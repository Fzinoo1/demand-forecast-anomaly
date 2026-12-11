"""Builds reports/results.md and the two charts from the backtest.

Everything in the report is computed here. No number is typed into the markdown by
hand, so the committed report and the code cannot drift apart, and CI checks that
regenerating it produces no diff.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from demandwatch import anomaly as an  # noqa: E402
from demandwatch import backtest as bt  # noqa: E402
from demandwatch.data import ANOMALIES, generate  # noqa: E402

# Validated two-hue categorical palette (blue, orange): adjacent CVD dE 26.6,
# normal-vision dE 35.2. Orange sits below 3:1 on white, so both lines carry
# direct end labels rather than relying on a legend swatch.
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, INK_2, GRID = "#191919", "#666666", "#e4e4e4"
BEST_MODEL = "fourier_ridge"
OPERATING_LEVEL = 0.98


def _style(ax) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(1.0)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)


def forecast_chart(preds: pd.DataFrame, path: Path, days: int = 56) -> Path:
    block = preds[preds["model"] == BEST_MODEL].sort_values("date").tail(days)
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
    _style(ax)

    d = pd.to_datetime(block["date"])
    ax.fill_between(
        d,
        block["lower"],
        block["upper"],
        color=ORANGE,
        alpha=0.14,
        linewidth=0,
        label="90% interval",
    )
    ax.plot(d, block["actual"], color=BLUE, linewidth=2.0, label="Actual")
    ax.plot(d, block["predicted"], color=ORANGE, linewidth=2.0, label="Forecast")

    # Direct end labels, nudged apart so the two never collide.
    ends = [
        ("Actual", BLUE, float(block["actual"].iloc[-1])),
        ("Forecast", ORANGE, float(block["predicted"].iloc[-1])),
    ]
    ends.sort(key=lambda e: e[2])
    for (name, colour, y), dy in zip(ends, (-9, 9), strict=True):
        ax.annotate(
            name,
            xy=(d.iloc[-1], y),
            xytext=(8, dy),
            textcoords="offset points",
            color=colour,
            fontsize=9,
            fontweight="bold",
            va="center",
        )

    ax.set_title(
        f"Contact volume: actual against {BEST_MODEL.replace('_', ' ')} forecast",
        color=INK,
        fontsize=12,
        loc="left",
        pad=12,
    )
    ax.set_ylabel("Contacts per day", color=INK_2, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    ax.margins(x=0.08)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    plt.close(fig)
    return path


def anomaly_chart(detected: pd.DataFrame, path: Path) -> Path:
    """Plotted as deviation from forecast, not raw volume.

    Four years of daily counts drawn raw is a comb: the weekly cycle swamps
    everything and a one-day incident is invisible. Dividing through by the
    forecast removes the weekday, seasonal and holiday structure the model
    already explains, and what is left is the part the detector actually sees.
    The band is the decision boundary, so a flag is a point outside it.
    """
    block = detected[(detected["model"] == BEST_MODEL) & detected["lower"].notna()].sort_values(
        "date"
    )
    fig, ax = plt.subplots(figsize=(11, 4.4), dpi=160)
    _style(ax)

    d = pd.to_datetime(block["date"])
    pred = block["predicted"].clip(lower=1.0)
    dev = (block["actual"] - pred) / pred * 100
    lo = (block["lower"] - pred) / pred * 100
    hi = (block["upper"] - pred) / pred * 100

    first = True
    for a in ANOMALIES:
        s0 = pd.Timestamp(a.start)
        e0 = s0 + pd.Timedelta(days=a.days - 1)
        if e0 < d.min() or s0 > d.max():
            continue
        ax.axvspan(
            s0 - pd.Timedelta(days=3),
            e0 + pd.Timedelta(days=3),
            color=INK_2,
            alpha=0.18,
            linewidth=0,
            label="Injected incident (true)" if first else None,
        )
        first = False

    ax.fill_between(
        d,
        lo,
        hi,
        color=ORANGE,
        alpha=0.16,
        linewidth=0,
        label=f"{int(OPERATING_LEVEL * 100)}% interval (decision boundary)",
    )
    ax.axhline(0, color=GRID, linewidth=1.0)
    ax.plot(d, dev, color=BLUE, linewidth=0.7, label="Deviation from forecast")

    hit = block[block["flagged"]]
    ax.scatter(
        pd.to_datetime(hit["date"]),
        (hit["actual"] - hit["predicted"]) / hit["predicted"] * 100,
        marker="x",
        s=42,
        color=RED,
        linewidths=1.7,
        zorder=5,
        label="Flagged",
    )

    ax.set_title(
        "Detector output: deviation from forecast against the injected incidents",
        color=INK,
        fontsize=12,
        loc="left",
        pad=28,
    )
    ax.set_ylabel("Actual vs forecast (%)", color=INK_2, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    leg = ax.legend(
        frameon=False,
        fontsize=9,
        ncols=4,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        borderaxespad=0,
    )
    for t in leg.get_texts():
        t.set_color(INK_2)
    ax.margins(x=0.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    plt.close(fig)
    return path


def _md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def build(root: str | Path = ".") -> Path:
    root = Path(root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    df = generate()
    raw = bt.run(df)
    preds = bt.add_intervals(raw, level=0.90)
    summary = bt.summarise(preds)
    horizon = bt.error_by_horizon(preds).reset_index()
    sweep = an.sweep(raw, BEST_MODEL)
    detected = an.detect(raw, level=OPERATING_LEVEL)
    op = an.score(detected, BEST_MODEL)

    forecast_chart(preds, reports / "forecast.png")
    anomaly_chart(detected, reports / "anomalies.png")

    acc = summary.rename(
        columns={
            "model": "Model",
            "mae": "MAE",
            "mase": "MASE",
            "bias": "Bias",
            "mape": "MAPE %",
            "coverage": "Coverage (all)",
            "coverage_normal_days": "Coverage (normal days)",
            "n": "Days",
        }
    ).round(3)

    sw = sweep.rename(
        columns={
            "level": "Interval",
            "precision": "Precision",
            "recall_day": "Recall (days)",
            "recall_episode": "Recall (incidents)",
            "episodes_caught": "Caught",
            "episodes_total": "Incidents",
            "false_alarms_per_year": "False alarms/yr",
        }
    ).round(3)

    hz = horizon.rename(columns={"horizon_step": "Step", "weekday": "Weekday"}).round(2)

    folds = int(raw["fold"].nunique())
    start, end = df["date"].min().date(), df["date"].max().date()
    ev_start = preds.loc[preds["lower"].notna(), "date"].min().date()

    text = f"""# Results

Generated by `python -m demandwatch.report`. Every figure below is computed; none is
typed in. CI regenerates this file and fails if the committed copy differs.

Series: {start} to {end} ({len(df)} days, synthetic). Backtest: {folds} rolling origins,
14-day horizon, refit at every origin. Intervals are calibrated from earlier folds only
and begin {ev_start}.

## Forecast accuracy

Anomalous days are excluded from the accuracy figures. A calendar model is not meant to
predict a telephony failure, and leaving those days in would measure the size of the
injected incidents rather than the quality of the forecast.

{_md_table(acc)}

MASE is scaled by the in-sample seasonal-naive error, so 1.0 is the baseline. Seasonal
naive scoring {float(summary.loc[summary.Model.eq("seasonal_naive") if "Model" in summary else summary.model.eq("seasonal_naive"), "mase"].iloc[0]):.3f} is the arithmetic working: that model should
score 1 by construction, and it does.

The ridge on Fourier terms beats gradient boosting. The extra flexibility had nothing
to find: the series is weekday, season, trend and holidays, and that is a linear model's
natural shape. Reporting the simpler model as the winner is the result, not a shortfall.

![Actual against forecast](forecast.png)

## Error by horizon step

{_md_table(hz)}

Flat across the fortnight, as expected: the features are calendar only, so nothing is
fed back in and day 14 is no harder than day 1.

The weekday column is there as a warning. Origins step 14 days, a whole number of weeks,
so horizon step 1 is always a Monday and step 7 always a Sunday. Horizon is perfectly
confounded with day of week. In absolute error this reads as accuracy improving across
the fortnight, which is false: step 14 is a Sunday carrying a third of Monday's volume.
Percentage error removes most of it; only a step coprime with 7 removes it properly.

## Anomaly detection

A day is flagged when the actual falls outside the forecast interval. Nothing else is
fitted, so the detector inherits the model's handling of weekday, season and bank
holidays. A detector built on a rolling mean reports every Christmas Day as an incident.

{_md_table(sw)}

Two recall figures, because they answer different questions. Day level asks how many
anomalous days were flagged. Incident level asks how many incidents were noticed at
all. A five-day incident caught on day one is a success to an operations team and 20%
to day-level recall.

At the {int(OPERATING_LEVEL * 100)}% interval the detector catches {op["episodes_caught"]} of {op["episodes_total"]} incidents, at
{op["precision"]:.0%} precision and {op["false_alarms_per_year"]:.1f} false alarms a year, roughly one every
{52 / max(op["false_alarms_per_year"], 1e-9):.0f} weeks. There is no correct row in that table. A wider interval misses
incidents; a narrower one buries the team. The table is the decision.

![Detector output](anomalies.png)

## Limitations

- **The data is invented.** Every pattern the models recover was put there on purpose.
  Real contact data has effects this does not: marketing campaigns, weather, staffing,
  queue abandonment, and incidents that build over weeks rather than starting on a
  Tuesday. Performance here is an upper bound.
- **{op["episodes_total"]} incidents is a small denominator.** Incident recall moves in steps of
  {1 / op["episodes_total"]:.2f}. The precision and recall figures carry wide uncertainty and should be
  read as the shape of the trade-off, not as point estimates.
- **The calibration data contains anomalies.** Residuals from earlier folds include the
  incidents in those folds, which widens the quantiles and makes the detector more
  conservative than it would be on clean history. This is deliberate: a real system
  calibrating on its own past has the same problem, and removing the anomalies would
  need the labels it is trying to predict.
- **Interval width is pooled across horizon steps.** Justified by the flat error above,
  but it would be wrong for any model that feeds its own predictions back in.
- **Nothing here is causal.** The model says a Monday in January after a bank holiday is
  busy. It does not say why, and it cannot answer what happens if opening hours change.
- **Sustained incidents are the weak case.** A gradual shift stays inside the interval
  until it is large, and once it persists past the calibration window it starts to look
  like the new normal. Detecting those needs a changepoint method, not this.
"""
    out = reports / "results.md"
    out.write_text(text, encoding="utf-8")
    return out


def main() -> None:
    p = build(Path(__file__).resolve().parents[2])
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
