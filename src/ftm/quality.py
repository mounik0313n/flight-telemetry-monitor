"""Per-flight data-quality checks: completeness, gaps, duplicates, quarantined rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

DQ_COLUMNS = [
    "flight_id",
    "rows_raw",
    "rows_valid",
    "rows_quarantined",
    "duplicates_removed",
    "duration_s",
    "expected_rows",
    "completeness_pct",
    "gap_count",
    "max_gap_s",
    "gps_no_fix_pct",
    "status",
]


def find_gaps(t_s: pd.Series, hz: float, factor: float = 1.5) -> pd.DataFrame:
    """Return gaps where consecutive samples are more than ``factor`` periods apart."""
    t = np.sort(t_s.to_numpy(dtype=float))
    if len(t) < 2:
        return pd.DataFrame(columns=["gap_start_s", "gap_end_s", "gap_s"])
    d = np.diff(t)
    idx = np.flatnonzero(d > factor / hz)
    return pd.DataFrame({"gap_start_s": t[idx], "gap_end_s": t[idx + 1], "gap_s": d[idx]})


def quality_report(
    raw: pd.DataFrame,
    valid: pd.DataFrame,
    quarantine: pd.DataFrame,
    duplicates: pd.DataFrame,
    hz: float,
) -> pd.DataFrame:
    rows = []
    for fid, g in valid.groupby("flight_id", sort=True):
        duration = float(g["t_s"].max() - g["t_s"].min())
        expected = int(round(duration * hz)) + 1
        gaps = find_gaps(g["t_s"], hz)
        n_q = int((quarantine["flight_id"] == fid).sum()) if len(quarantine) else 0
        n_dup = int((duplicates["flight_id"] == fid).sum()) if len(duplicates) else 0
        completeness = 100.0 * len(g) / expected if expected else 0.0
        max_gap = float(gaps["gap_s"].max()) if len(gaps) else 0.0
        status = "ok"
        if completeness < 97.0 or max_gap > 5.0 or n_q > 0:
            status = "warn"
        if completeness < 90.0 or max_gap > 30.0:
            status = "fail"
        rows.append(
            {
                "flight_id": fid,
                "rows_raw": int((raw["flight_id"] == fid).sum()),
                "rows_valid": len(g),
                "rows_quarantined": n_q,
                "duplicates_removed": n_dup,
                "duration_s": round(duration, 1),
                "expected_rows": expected,
                "completeness_pct": round(completeness, 2),
                "gap_count": len(gaps),
                "max_gap_s": round(max_gap, 2),
                "gps_no_fix_pct": round(100.0 * float((~g["gps_fix"].astype(bool)).mean()), 2),
                "status": status,
            }
        )
    return pd.DataFrame(rows, columns=DQ_COLUMNS)
