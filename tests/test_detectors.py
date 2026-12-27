import numpy as np
import pandas as pd
import pytest
from conftest import make_features

from ftm.db import connect, read_table
from ftm.detect import detect_points, merge_events, robust_z, rule_detector
from ftm.features import compute_features
from ftm.simulator import SimConfig, simulate


def _window(df, start, end, col, value):
    m = (df["t_s"] >= start) & (df["t_s"] <= end)
    df.loc[m, col] = value
    return df


@pytest.mark.parametrize(
    ("ftype", "col", "value"),
    [
        ("battery_sag", "v_resid", -1.2),
        ("motor_imbalance", "rpm_asym", 400.0),
        ("vibration_spike", "vibration_ms2", 50.0),
        ("altitude_oscillation", "vz_hp_std", 1.8),
        ("gps_dropout", "gps_hdop", 8.0),
    ],
)
def test_each_fault_signature_becomes_one_event(ftype, col, value):
    feat = _window(make_features(), 40, 70, col, value)
    events = merge_events(detect_points(feat), feat)
    assert events["fault_type"].tolist() == [ftype]
    e = events.iloc[0]
    assert 39 <= e["start_s"] <= 42 and 68 <= e["end_s"] <= 71
    assert "rule" in e["detectors"]
    assert e["severity"] == "critical"  # value is beyond the critical threshold
    assert e["event_id"] == "FLT-0001-E01"


def test_gps_fix_loss_alone_triggers():
    feat = _window(make_features(), 30, 45, "gps_fix", False)
    pts = rule_detector(feat)
    assert set(pts["fault_type"]) == {"gps_dropout"}


def test_short_blips_are_suppressed_by_persistence_filter():
    feat = _window(make_features(), 50, 52, "rpm_asym", 400.0)  # 2 s < 8 s minimum
    assert merge_events(detect_points(feat), feat).empty


def test_ground_samples_are_ignored():
    feat = make_features(airborne=False)
    feat = _window(feat, 10, 40, "vibration_ms2", 80.0)
    assert merge_events(detect_points(feat), feat).empty


def test_quiet_flight_has_no_events():
    rng = np.random.default_rng(0)
    feat = make_features(n=600)
    feat["vibration_ms2"] = 10 + rng.normal(0, 1, len(feat))
    assert merge_events(detect_points(feat), feat).empty


def test_robust_z_flags_step_change():
    feat = make_features(n=400)
    feat.loc[feat["t_s"] >= 150, "vibration_ms2"] = 40.0
    z = robust_z(feat, "vibration_ms2", floor=3.0)
    assert z[feat["t_s"] < 149].max() < 1
    assert z[(feat["t_s"] >= 150) & (feat["t_s"] < 155)].min() > 6


def test_detector_on_simulated_telemetry_finds_strong_faults():
    """End to end from raw telemetry: a strong injected vibration spike must be found."""
    sim = simulate(SimConfig(n_flights=1, seed=21, p_clean_flight=1.0, glitch_rate=0.0))
    tel = sim.telemetry.drop_duplicates(["flight_id", "t_s"]).reset_index(drop=True)
    m = tel["t_s"].between(200, 210)
    tel.loc[m, "vibration_ms2"] += 45
    feat = compute_features(tel)
    ev = merge_events(detect_points(feat), feat)
    hit = ev[(ev["fault_type"] == "vibration_spike") & (ev["start_s"] <= 210) & (ev["end_s"] >= 200)]
    assert len(hit) == 1


def test_detection_never_reads_ground_truth(workspace):
    with connect(workspace.db, read_only=True) as con:
        feat = read_table(con, "features")
        events = read_table(con, "events")
    assert "fault_label" not in feat.columns
    assert events["event_id"].is_unique
    assert set(events["severity"]) <= {"critical", "warning", "info"}
    assert (events["end_s"] >= events["start_s"]).all()


def test_merge_keeps_detector_agreement():
    feat = make_features()
    pts = pd.DataFrame(
        {
            "flight_id": "FLT-0001",
            "t_s": [10.0, 10.5, 11.0, 12.0, 13.0, 14.0, 15.0],
            "fault_type": "vibration_spike",
            "detector": ["rule", "zscore", "rule", "iforest", "rule", "rule", "zscore"],
            "score": 1.0,
        }
    )
    ev = merge_events(pts, feat)
    assert len(ev) == 1
    assert ev.iloc[0]["detectors"] == "iforest,rule,zscore"
    assert ev.iloc[0]["n_detectors"] == 3
