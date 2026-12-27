"""Three detectors over the engineered features, merged into scored events.

1. ``rule``     fixed engineering thresholds (explainable, the primary signal)
2. ``zscore``   robust rolling z-score against each flight's own trailing 2-minute
                baseline (catches deviations that are small in absolute terms)
3. ``iforest``  IsolationForest over the joint feature vector, fleet-wide. It flags
                *that* a sample is unusual; the fault type is attributed to the feature
                with the largest standardised deviation in its fault direction.

Each detector emits point flags ``(flight_id, t_s, fault_type, detector, score)``. Flags
are merged per flight and fault type into events with a start, end, the set of detectors
that agreed, peak values and a severity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ftm.config import FAULT_TYPES

# fault type -> (feature, direction, rule threshold, critical threshold, z-scale floor)
# direction +1: fault makes the feature larger; -1: smaller.
SIGNATURES: dict[str, tuple[str, int, float, float, float]] = {
    "battery_sag": ("v_resid", -1, -0.45, -1.5, 0.08),
    "motor_imbalance": ("rpm_asym", +1, 130.0, 350.0, 25.0),
    "gps_dropout": ("gps_hdop", +1, 3.0, 5.0, 0.5),
    "vibration_spike": ("vibration_ms2", +1, 28.0, 45.0, 3.0),
    "altitude_oscillation": ("vz_hp_std", +1, 0.5, 1.5, 0.1),
}

# Persistence filter: an event must last this long before it is reported. Manoeuvres,
# turbulence and thermals are short; the faults we care about are sustained.
MIN_EVENT_S = {
    "battery_sag": 5.0,
    "motor_imbalance": 8.0,
    "gps_dropout": 3.0,
    "vibration_spike": 2.0,
    "altitude_oscillation": 10.0,
}
MERGE_GAP_S = 4.0
Z_THRESHOLD = 6.0
IFOREST_CONTAMINATION = 0.03
POINT_COLUMNS = ["flight_id", "t_s", "fault_type", "detector", "score"]
EVENT_COLUMNS = [
    "event_id",
    "flight_id",
    "fault_type",
    "start_s",
    "end_s",
    "duration_s",
    "detectors",
    "n_detectors",
    "peak_feature",
    "peak_value",
    "severity",
    "description",
]


@dataclass(frozen=True)
class DetectConfig:
    z_threshold: float = Z_THRESHOLD
    iforest_contamination: float = IFOREST_CONTAMINATION
    seed: int = 0
    use: tuple[str, ...] = ("rule", "zscore", "iforest")


def _points(df: pd.DataFrame, mask: np.ndarray, ftype: str, det: str, score) -> pd.DataFrame:
    sel = df.loc[mask, ["flight_id", "t_s"]].copy()
    sel["fault_type"] = ftype
    sel["detector"] = det
    sel["score"] = np.asarray(score)[mask] if np.ndim(score) else score
    return sel


def rule_detector(feat: pd.DataFrame) -> pd.DataFrame:
    air = feat["airborne"].to_numpy()
    out = []
    for ftype, (col, sign, thr, _crit, _floor) in SIGNATURES.items():
        x = feat[col].to_numpy(float)
        mask = (sign * x > sign * thr) & air
        if ftype == "gps_dropout":
            mask |= (~feat["gps_fix"].to_numpy(bool) | (feat["gps_sats"].to_numpy() < 6)) & air
        out.append(_points(feat, mask, ftype, "rule", np.abs(x - thr)))
    return pd.concat(out, ignore_index=True)


def robust_z(feat: pd.DataFrame, col: str, floor: float, window: str = "120s") -> np.ndarray:
    """Z-score vs the trailing window *before* each sample (median / MAD, per flight)."""
    z = np.zeros(len(feat))
    for _, g in feat.groupby("flight_id", sort=False):
        s = pd.Series(g[col].to_numpy(float), index=pd.to_datetime(g["t_s"], unit="s"))
        roll = s.rolling(window, min_periods=20, closed="left")
        med = roll.median()
        mad = (s - med).abs().rolling(window, min_periods=20, closed="left").median()
        scale = np.maximum(1.4826 * mad.to_numpy(), floor)
        z[g.index.to_numpy()] = np.nan_to_num((s.to_numpy() - med.to_numpy()) / scale)
    return z


def zscore_detector(feat: pd.DataFrame, threshold: float = Z_THRESHOLD) -> pd.DataFrame:
    air = feat["airborne"].to_numpy()
    out = []
    for ftype, (col, sign, _thr, _crit, floor) in SIGNATURES.items():
        z = sign * robust_z(feat, col, floor)
        out.append(_points(feat, (z > threshold) & air, ftype, "zscore", z))
    return pd.concat(out, ignore_index=True)


def iforest_detector(
    feat: pd.DataFrame, contamination: float = IFOREST_CONTAMINATION, seed: int = 0
) -> pd.DataFrame:
    air = feat["airborne"].to_numpy()
    cols = [SIGNATURES[f][0] for f in FAULT_TYPES]
    X = feat.loc[air, cols].to_numpy(float)
    if len(X) < 50:
        return pd.DataFrame(columns=POINT_COLUMNS)
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826
    floors = np.array([SIGNATURES[f][4] for f in FAULT_TYPES])
    Z = (X - med) / np.maximum(mad, floors)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    pred = model.fit_predict(Z)
    score = -model.score_samples(Z)
    signs = np.array([SIGNATURES[f][1] for f in FAULT_TYPES])
    attributed = np.argmax(Z * signs, axis=1)
    sub = feat.loc[air, ["flight_id", "t_s"]].reset_index(drop=True)
    sub["fault_type"] = np.array(FAULT_TYPES)[attributed]
    sub["detector"] = "iforest"
    sub["score"] = score
    # only keep outliers whose attributed feature actually moved in the fault direction
    moved = (Z * signs)[np.arange(len(Z)), attributed] > 2.0
    return sub[(pred == -1) & moved].reset_index(drop=True)


def detect_points(feat: pd.DataFrame, cfg: DetectConfig | None = None) -> pd.DataFrame:
    cfg = cfg or DetectConfig()
    feat = feat.reset_index(drop=True)
    parts = []
    if "rule" in cfg.use:
        parts.append(rule_detector(feat))
    if "zscore" in cfg.use:
        parts.append(zscore_detector(feat, cfg.z_threshold))
    if "iforest" in cfg.use:
        parts.append(iforest_detector(feat, cfg.iforest_contamination, cfg.seed))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=POINT_COLUMNS)
    return pd.concat(parts, ignore_index=True)[POINT_COLUMNS]


def _severity(ftype: str, detectors: set[str], peak: float, duration: float) -> str:
    _col, sign, thr, crit, _ = SIGNATURES[ftype]
    beyond_crit = sign * peak >= sign * crit
    if "rule" in detectors and (beyond_crit or (len(detectors) >= 2 and duration >= 20)):
        return "critical"
    if "rule" in detectors or len(detectors) >= 2:
        return "warning"
    return "info"


_DESCRIBE = {
    "battery_sag": "Battery voltage {v:.2f} V below the load-compensated expectation",
    "motor_imbalance": "Single-motor RPM asymmetry up to {v:.0f} RPM",
    "gps_dropout": "GPS degraded (HDOP up to {v:.1f}, fix lost or few satellites)",
    "vibration_spike": "Vibration peaked at {v:.1f} m/s^2",
    "altitude_oscillation": "Altitude-hold oscillation, vertical-speed std {v:.2f} m/s",
}


def merge_events(points: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """Group point flags into events per (flight, fault type)."""
    if points.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    rows = []
    feat_by_flight = {fid: g for fid, g in feat.groupby("flight_id", sort=False)}
    for (fid, ftype), g in points.groupby(["flight_id", "fault_type"], sort=True):
        g = g.sort_values("t_s")
        t = g["t_s"].to_numpy()
        seg_id = np.concatenate([[0], np.cumsum(np.diff(t) > MERGE_GAP_S)])
        fg = feat_by_flight[fid]
        col, sign, *_ = SIGNATURES[ftype]
        for _, seg in g.groupby(seg_id):
            start, end = float(seg["t_s"].min()), float(seg["t_s"].max())
            dets = set(seg["detector"])
            if end - start < MIN_EVENT_S[ftype]:
                continue
            win = fg[(fg["t_s"] >= start) & (fg["t_s"] <= end)][col]
            peak = float(win.max() if sign > 0 else win.min()) if len(win) else float("nan")
            rows.append(
                {
                    "flight_id": fid,
                    "fault_type": ftype,
                    "start_s": start,
                    "end_s": end,
                    "duration_s": round(end - start, 2),
                    "detectors": ",".join(sorted(dets)),
                    "n_detectors": len(dets),
                    "peak_feature": col,
                    "peak_value": round(peak, 3),
                    "severity": _severity(ftype, dets, peak, end - start),
                    "description": _DESCRIBE[ftype].format(v=abs(peak) if sign < 0 else peak),
                }
            )
    ev = pd.DataFrame(rows)
    if ev.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    ev = ev.sort_values(["flight_id", "start_s"]).reset_index(drop=True)
    ev["event_id"] = ev.groupby("flight_id").cumcount().add(1)
    ev["event_id"] = ev["flight_id"] + "-E" + ev["event_id"].astype(str).str.zfill(2)
    return ev[EVENT_COLUMNS]


def run_detection(
    telemetry: pd.DataFrame, cfg: DetectConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (features, point flags, events)."""
    from ftm.features import compute_features

    feat = compute_features(telemetry)
    pts = detect_points(feat, cfg)
    return feat, pts, merge_events(pts, feat)
