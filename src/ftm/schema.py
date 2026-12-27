"""Telemetry contract: column types and physically plausible ranges (pandera).

Ranges are deliberately generous - they reject sensor glitches and corrupt packets
(e.g. a 655.35 V reading, a -9999 m altitude), not unusual-but-real flight states. Real
anomalies are the detectors' job, not the schema's.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from ftm.config import FAULT_TYPES, NO_FAULT

RANGES: dict[str, tuple[float, float]] = {
    "t_s": (0.0, 24 * 3600.0),
    "altitude_m": (-50.0, 2000.0),
    "vertical_speed_ms": (-30.0, 30.0),
    "airspeed_ms": (0.0, 60.0),
    "battery_voltage_v": (18.0, 26.0),  # 6S pack: 3.0-4.33 V per cell
    "battery_current_a": (0.0, 150.0),
    "battery_temp_c": (-30.0, 90.0),
    "motor_rpm_1": (0.0, 15000.0),
    "motor_rpm_2": (0.0, 15000.0),
    "motor_rpm_3": (0.0, 15000.0),
    "motor_rpm_4": (0.0, 15000.0),
    "gps_sats": (0, 40),
    "gps_hdop": (0.0, 100.0),
    "roll_deg": (-90.0, 90.0),
    "pitch_deg": (-90.0, 90.0),
    "yaw_deg": (0.0, 360.0),
    "vibration_ms2": (0.0, 200.0),
}


def _num(col: str, nullable: bool = False, dtype=float) -> pa.Column:
    lo, hi = RANGES[col]
    return pa.Column(dtype, pa.Check.in_range(lo, hi), nullable=nullable, coerce=True)


TELEMETRY_SCHEMA = pa.DataFrameSchema(
    {
        "flight_id": pa.Column(str, pa.Check.str_matches(r"^FLT-\d{4}$")),
        "timestamp": pa.Column("datetime64[ns, UTC]", coerce=True),
        "t_s": _num("t_s"),
        "altitude_m": _num("altitude_m"),
        "vertical_speed_ms": _num("vertical_speed_ms"),
        "airspeed_ms": _num("airspeed_ms"),
        "battery_voltage_v": _num("battery_voltage_v"),
        "battery_current_a": _num("battery_current_a"),
        "battery_temp_c": _num("battery_temp_c"),
        "motor_rpm_1": _num("motor_rpm_1"),
        "motor_rpm_2": _num("motor_rpm_2"),
        "motor_rpm_3": _num("motor_rpm_3"),
        "motor_rpm_4": _num("motor_rpm_4"),
        "gps_lat": pa.Column(float, pa.Check.in_range(-90, 90), nullable=True, coerce=True),
        "gps_lon": pa.Column(float, pa.Check.in_range(-180, 180), nullable=True, coerce=True),
        "gps_fix": pa.Column(bool, coerce=True),
        "gps_sats": _num("gps_sats", dtype=int),
        "gps_hdop": _num("gps_hdop"),
        "roll_deg": _num("roll_deg"),
        "pitch_deg": _num("pitch_deg"),
        "yaw_deg": _num("yaw_deg"),
        "vibration_ms2": _num("vibration_ms2"),
        # Ground-truth label from the simulator. Real logs would not carry it; it is kept
        # only so evaluation can join on it, and is never read by a detector.
        "fault_label": pa.Column(str, pa.Check.isin([NO_FAULT, *FAULT_TYPES]), required=False),
    },
    strict=False,
    ordered=False,
)


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into (valid rows, quarantined rows with a ``reason`` column).

    Column-level failures (missing column, wrong type that cannot be coerced) raise;
    row-level range failures quarantine just the offending rows.
    """
    try:
        valid = TELEMETRY_SCHEMA.validate(df, lazy=True)
        return valid, df.iloc[0:0].assign(reason=pd.Series(dtype=str))
    except pa.errors.SchemaErrors as exc:
        cases = exc.failure_cases
        if cases["index"].isna().any():
            # A schema-wide failure (missing column, uncoercible dtype): not fixable per row.
            raise
        row_cases = cases
        bad_idx = row_cases["index"].astype(int)
        reasons = (
            row_cases.assign(index=bad_idx)
            .groupby("index")
            .apply(
                lambda g: "; ".join(f"{c}={v}" for c, v in zip(g["column"], g["failure_case"], strict=True)),
                include_groups=False,
            )
        )
        quarantine = df.loc[reasons.index].assign(reason=reasons.values)
        valid = TELEMETRY_SCHEMA.validate(df.drop(index=reasons.index))
        return valid, quarantine
