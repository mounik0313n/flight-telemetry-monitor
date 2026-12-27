"""Deterministic per-flight health facts. Shared by the dashboard, reports and MCP tools."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEVERITIES = ("critical", "warning", "info")


def _track_km(g: pd.DataFrame) -> float:
    pos = g[["gps_lat", "gps_lon"]].dropna().to_numpy(float)
    if len(pos) < 2:
        return 0.0
    lat = np.radians(pos[:, 0])
    lon = np.radians(pos[:, 1])
    dlat, dlon = np.diff(lat), np.diff(lon)
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(dlon / 2) ** 2
    return float(np.sum(2 * 6371.0 * np.arcsin(np.sqrt(a))))


def flight_health(telemetry: pd.DataFrame, events: pd.DataFrame, dq: pd.DataFrame | None = None) -> dict:
    """Summary facts for ONE flight. ``telemetry`` and ``events`` are already filtered."""
    g = telemetry.sort_values("t_s")
    t = g["t_s"].to_numpy(float)
    dt = np.diff(t, prepend=t[0])
    counts = {s: int((events["severity"] == s).sum()) if len(events) else 0 for s in SEVERITIES}
    if counts["critical"]:
        status = "CRITICAL"
    elif counts["warning"]:
        status = "ATTENTION"
    else:
        status = "OK"
    out = {
        "flight_id": str(g["flight_id"].iloc[0]),
        "status": status,
        "duration_s": round(float(t[-1] - t[0]), 1),
        "max_altitude_m": round(float(g["altitude_m"].max()), 1),
        "distance_km": round(_track_km(g), 2),
        "max_airspeed_ms": round(float(g["airspeed_ms"].max()), 1),
        "battery_start_v": round(float(g["battery_voltage_v"].iloc[:10].median()), 2),
        "battery_end_v": round(float(g["battery_voltage_v"].iloc[-10:].median()), 2),
        "battery_min_v": round(float(g["battery_voltage_v"].min()), 2),
        "charge_used_ah": round(float(np.sum(g["battery_current_a"].to_numpy(float) * dt) / 3600), 2),
        "battery_max_temp_c": round(float(g["battery_temp_c"].max()), 1),
        "max_vibration_ms2": round(float(g["vibration_ms2"].max()), 1),
        "gps_no_fix_pct": round(100 * float((~g["gps_fix"].astype(bool)).mean()), 2),
        "events_total": int(len(events)),
        "events_by_severity": counts,
        "events_by_type": events["fault_type"].value_counts().to_dict() if len(events) else {},
    }
    if dq is not None and len(dq):
        row = dq.iloc[0]
        out["data_quality"] = {
            "status": str(row["status"]),
            "completeness_pct": float(row["completeness_pct"]),
            "gap_count": int(row["gap_count"]),
            "max_gap_s": float(row["max_gap_s"]),
            "rows_quarantined": int(row["rows_quarantined"]),
        }
    return out
