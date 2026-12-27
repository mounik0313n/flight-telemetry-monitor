"""Read-only query functions exposed over MCP. Plain functions so they are easy to test.

All functions open the DuckDB file read-only per call, use parameterised SQL, and return
JSON-serialisable dicts/lists.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd

from ftm.config import FAULT_TYPES, default_paths
from ftm.db import connect, read_table, table_exists
from ftm.detect import SIGNATURES
from ftm.health import SEVERITIES, flight_health
from ftm.summary import template_summary

WINDOW_COLUMNS = [
    "t_s",
    "altitude_m",
    "vertical_speed_ms",
    "airspeed_ms",
    "battery_voltage_v",
    "battery_current_a",
    "motor_rpm_1",
    "motor_rpm_2",
    "motor_rpm_3",
    "motor_rpm_4",
    "gps_fix",
    "gps_sats",
    "gps_hdop",
    "vibration_ms2",
]


def db_path() -> Path:
    return Path(os.environ["FTM_DB"]) if os.environ.get("FTM_DB") else default_paths().db


def _clean(records: list[dict]) -> list[dict]:
    """NaN -> None and numpy scalars -> Python, so the result is valid JSON."""
    out = []
    for r in records:
        row = {}
        for k, v in r.items():
            if hasattr(v, "item"):
                v = v.item()
            if isinstance(v, float) and math.isnan(v):
                v = None
            row[k] = v
        out.append(row)
    return out


def _events(con) -> pd.DataFrame:
    if not table_exists(con, "events"):
        raise RuntimeError("no events table - run `python -m ftm detect` first")
    return read_table(con, "events")


def list_flights(db: Path | None = None) -> list[dict]:
    """Every flight with duration, data-quality status and event counts by severity."""
    with connect(db or db_path(), read_only=True) as con:
        base = con.execute(
            "SELECT flight_id, round(max(t_s) - min(t_s), 1) AS duration_s, count(*) AS samples "
            "FROM telemetry GROUP BY flight_id ORDER BY flight_id"
        ).df()
        ev = _events(con)
        dq = read_table(con, "dq_report")[["flight_id", "status"]].rename(columns={"status": "dq_status"})
    counts = (
        ev.pivot_table(index="flight_id", columns="severity", values="event_id", aggfunc="count")
        .reindex(columns=list(SEVERITIES))
        .fillna(0)
        .astype(int)
        .reset_index()
        if len(ev)
        else pd.DataFrame({"flight_id": [], **{s: [] for s in SEVERITIES}})
    )
    df = base.merge(dq, on="flight_id", how="left").merge(counts, on="flight_id", how="left")
    for s in SEVERITIES:
        df[s] = df[s].fillna(0).astype(int)
    df["status"] = df.apply(
        lambda r: "CRITICAL" if r["critical"] else ("ATTENTION" if r["warning"] else "OK"), axis=1
    )
    return _clean(df.to_dict(orient="records"))


def get_flight_summary(flight_id: str, db: Path | None = None) -> dict:
    """Health facts, the deterministic summary (every line cites event IDs) and the events."""
    with connect(db or db_path(), read_only=True) as con:
        tel = read_table(con, "telemetry", "flight_id = ?", [flight_id])
        if tel.empty:
            raise ValueError(f"unknown flight_id {flight_id!r}")
        ev = read_table(con, "events", "flight_id = ?", [flight_id])
        dq = read_table(con, "dq_report", "flight_id = ?", [flight_id])
    health = flight_health(tel, ev, dq)
    return {
        "health": health,
        "summary": template_summary(health, ev).to_dict(),
        "events": _clean(ev.to_dict(orient="records")),
    }


def query_anomalies(
    flight_id: str | None = None,
    severity: str | None = None,
    fault_type: str | None = None,
    limit: int = 100,
    db: Path | None = None,
) -> list[dict]:
    """Detected events, optionally filtered by flight, minimum severity and fault type.

    ``severity`` is a minimum: "warning" returns warning and critical events.
    """
    rank = {"info": 0, "warning": 1, "critical": 2}
    if severity is not None and severity not in rank:
        raise ValueError(f"severity must be one of {list(rank)}")
    if fault_type is not None and fault_type not in FAULT_TYPES:
        raise ValueError(f"fault_type must be one of {list(FAULT_TYPES)}")
    with connect(db or db_path(), read_only=True) as con:
        ev = _events(con)
    if flight_id:
        ev = ev[ev["flight_id"] == flight_id]
    if severity:
        ev = ev[ev["severity"].map(rank) >= rank[severity]]
    if fault_type:
        ev = ev[ev["fault_type"] == fault_type]
    ev = ev.sort_values(["flight_id", "start_s"]).head(max(1, min(int(limit), 1000)))
    return _clean(ev.to_dict(orient="records"))


def explain_event(
    event_id: str, padding_s: float = 10.0, max_points: int = 120, db: Path | None = None
) -> dict:
    """The event, why it fired (feature vs rule threshold and flight baseline) and the
    telemetry window around it (downsampled to at most ``max_points`` rows)."""
    with connect(db or db_path(), read_only=True) as con:
        ev = read_table(con, "events", "event_id = ?", [event_id])
        if ev.empty:
            raise ValueError(f"unknown event_id {event_id!r}")
        e = ev.iloc[0]
        lo, hi = float(e["start_s"]) - padding_s, float(e["end_s"]) + padding_s
        win = con.execute(
            "SELECT " + ", ".join(WINDOW_COLUMNS) + " FROM telemetry "
            "WHERE flight_id = ? AND t_s BETWEEN ? AND ? ORDER BY t_s",
            [e["flight_id"], lo, hi],
        ).df()
        col = str(e["peak_feature"])
        feat = con.execute(
            f'SELECT t_s, "{col}" AS value FROM features WHERE flight_id = ? ORDER BY t_s',
            [e["flight_id"]],
        ).df()
    _, sign, thr, crit, _ = SIGNATURES[str(e["fault_type"])]
    inside = feat[(feat["t_s"] >= e["start_s"]) & (feat["t_s"] <= e["end_s"])]["value"]
    outside = feat[(feat["t_s"] < lo) | (feat["t_s"] > hi)]["value"]
    step = max(1, math.ceil(len(win) / max_points))
    return {
        "event": _clean([e.to_dict()])[0],
        "why": {
            "feature": col,
            "direction": "higher is worse" if sign > 0 else "lower is worse",
            "rule_threshold": thr,
            "critical_threshold": crit,
            "event_peak": float(inside.max() if sign > 0 else inside.min()) if len(inside) else None,
            "flight_baseline_median": float(outside.median()) if len(outside) else None,
            "detectors": str(e["detectors"]).split(","),
        },
        "window": {
            "from_s": lo,
            "to_s": hi,
            "downsample_step": step,
            "rows": _clean(win.iloc[::step].to_dict(orient="records")),
        },
    }
