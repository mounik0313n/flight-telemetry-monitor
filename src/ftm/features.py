"""Physics-informed features computed per flight. Detectors only ever see these.

Each feature isolates one failure mode from normal manoeuvring:

* ``v_resid``   battery voltage minus a per-flight fit of V ~ f(charge used, current).
                Normal load sag (current x internal resistance) is explained by the fit;
                an extra drop is not.
* ``rpm_asym``  max |motor - mean| minus the median |motor - mean|. Roll/pitch/yaw
                commands move motors in symmetric pairs (low asym); a single motor
                working harder than the rest (damaged prop, weak motor) is asymmetric.
* ``vz_hp_std`` rolling std of high-passed vertical speed. Climbs and descents are
                slow ramps and are filtered out; a hunting altitude controller is not.
* ``vibration_ms2``, ``gps_hdop``, ``gps_sats``, ``gps_fix`` are used as-is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["v_resid", "rpm_asym", "vz_hp_std", "vibration_ms2", "gps_hdop", "gps_sats"]
RPM_COLS = ["motor_rpm_1", "motor_rpm_2", "motor_rpm_3", "motor_rpm_4"]
AIRBORNE_RPM = 3000.0


def _fit_voltage_residual(g: pd.DataFrame) -> np.ndarray:
    t = g["t_s"].to_numpy(float)
    i = g["battery_current_a"].to_numpy(float)
    v = g["battery_voltage_v"].to_numpy(float)
    dt = np.diff(t, prepend=t[0])
    ah = np.cumsum(i * dt) / 3600.0
    X = np.column_stack([np.ones_like(ah), ah, ah**2, i])
    mask = np.ones(len(v), dtype=bool)
    resid = np.zeros_like(v)
    for _ in range(3):  # iteratively reweighted: drop outliers (e.g. a sag) and refit
        coef, *_ = np.linalg.lstsq(X[mask], v[mask], rcond=None)
        resid = v - X @ coef
        mad = np.median(np.abs(resid[mask] - np.median(resid[mask]))) * 1.4826
        mask = np.abs(resid) < max(3.5 * mad, 0.15)
    return resid


def flight_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("t_s").reset_index(drop=True)
    out = g[["flight_id", "t_s", "gps_hdop", "gps_sats", "gps_fix", "vibration_ms2"]].copy()
    idx = pd.to_datetime(g["t_s"], unit="s")

    rpm = g[RPM_COLS].to_numpy(float)
    dev = np.abs(rpm - rpm.mean(axis=1, keepdims=True))
    out["rpm_mean"] = rpm.mean(axis=1)
    out["rpm_asym"] = dev.max(axis=1) - np.median(dev, axis=1)
    out["airborne"] = out["rpm_mean"] > AIRBORNE_RPM

    vz = pd.Series(g["vertical_speed_ms"].to_numpy(float), index=idx)
    vz_hp = vz - vz.rolling("10s", center=True, min_periods=3).mean()
    out["vz_hp_std"] = vz_hp.rolling("8s", center=True, min_periods=4).std().fillna(0).to_numpy()

    out["v_resid"] = _fit_voltage_residual(g)
    out["battery_voltage_v"] = g["battery_voltage_v"].to_numpy()
    return out


def compute_features(telemetry: pd.DataFrame) -> pd.DataFrame:
    parts = [flight_features(g) for _, g in telemetry.groupby("flight_id", sort=True)]
    return pd.concat(parts, ignore_index=True)
