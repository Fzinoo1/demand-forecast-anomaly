"""Anomaly detection as a consequence of the forecast, not a second model.

A day is anomalous when the actual volume falls outside the forecast's prediction
interval. Nothing else is fitted. The detector inherits the forecast's handling of
weekday, season and bank holidays, so a quiet Christmas Day is not reported as an
incident, which is the failure mode of a detector built on a rolling mean.

Two recall figures are reported because they answer different questions:

  day level      of the anomalous days, how many were flagged
  episode level  of the incidents, how many were noticed at all

An incident lasting five days that is flagged on its first day has been caught.
Day-level recall scores that as 20%, which understates what an operations team
would call a success. Both are given; neither alone is the answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from demandwatch.backtest import add_intervals


def detect(preds: pd.DataFrame, level: float = 0.99) -> pd.DataFrame:
    """Flag rows whose actual lies outside the interval at the given level."""
    out = add_intervals(preds, level=level)
    out["flagged"] = out["lower"].notna() & (
        (out["actual"] < out["lower"]) | (out["actual"] > out["upper"])
    )
    out["direction"] = np.where(
        ~out["flagged"], "", np.where(out["actual"] > out["upper"], "spike", "drop")
    )
    return out


def _episodes(dates: pd.Series, mask: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Group consecutive flagged or labelled days into episodes."""
    d = pd.to_datetime(dates[mask]).sort_values().to_list()
    if not d:
        return []
    spans, start, prev = [], d[0], d[0]
    for cur in d[1:]:
        if (cur - prev).days > 1:
            spans.append((start, prev))
            start = cur
        prev = cur
    spans.append((start, prev))
    return spans


def score(detected: pd.DataFrame, model: str) -> dict:
    """Precision, recall and false-alarm rate for one model's flags."""
    block = detected[(detected["model"] == model) & detected["lower"].notna()].copy()
    if block.empty:
        return {}

    tp = int((block["flagged"] & block["is_anomaly"]).sum())
    fp = int((block["flagged"] & ~block["is_anomaly"]).sum())
    fn = int((~block["flagged"] & block["is_anomaly"]).sum())

    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0

    true_eps = _episodes(block["date"], block["is_anomaly"])
    flagged_days = set(pd.to_datetime(block.loc[block["flagged"], "date"]))
    caught = sum(
        1 for s, e in true_eps if any(d in flagged_days for d in pd.date_range(s, e, freq="D"))
    )

    days = (block["date"].max() - block["date"].min()).days + 1
    years = days / 365.25
    normal_days = int((~block["is_anomaly"]).sum())

    return {
        "model": model,
        "precision": precision,
        "recall_day": recall,
        "f1_day": f1,
        "episodes_total": len(true_eps),
        "episodes_caught": caught,
        "recall_episode": caught / len(true_eps) if true_eps else float("nan"),
        "false_alarms": fp,
        "false_alarms_per_year": fp / years if years else float("nan"),
        "false_alarm_rate": fp / normal_days if normal_days else float("nan"),
        "days_evaluated": int(len(block)),
    }


def sweep(preds: pd.DataFrame, model: str, levels=(0.95, 0.98, 0.99, 0.995)) -> pd.DataFrame:
    """The precision and recall you get at each interval width.

    There is no correct level. A wider interval misses more incidents; a narrower one
    buries the team in false alarms. The table is the decision, not the number.
    """
    rows = []
    for lv in levels:
        s = score(detect(preds, level=lv), model)
        if s:
            s["level"] = lv
            rows.append(s)
    cols = [
        "level",
        "precision",
        "recall_day",
        "recall_episode",
        "episodes_caught",
        "episodes_total",
        "false_alarms_per_year",
    ]
    return pd.DataFrame(rows)[cols]
