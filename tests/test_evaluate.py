import json

import pandas as pd
import pytest

from ftm.evaluate import check_thresholds, evaluate


def _faults():
    return pd.DataFrame(
        [
            ("F1", "FLT-0001", "battery_sag", 100.0, 150.0, 1.0),
            ("F2", "FLT-0001", "gps_dropout", 300.0, 320.0, 1.0),
            ("F3", "FLT-0002", "battery_sag", 50.0, 90.0, 1.0),
            ("F4", "FLT-0002", "vibration_spike", 200.0, 210.0, 1.0),
        ],
        columns=["fault_id", "flight_id", "fault_type", "start_s", "end_s", "magnitude"],
    )


def _events():
    return pd.DataFrame(
        [
            # correct type, overlaps F1 (latency 5 s)
            ("E1", "FLT-0001", "battery_sag", 105.0, 140.0, "critical"),
            # battery_sag false positive (no fault there)
            ("E2", "FLT-0001", "battery_sag", 400.0, 420.0, "warning"),
            # wrong type over a real fault: FP for motor_imbalance, no credit for F2
            ("E3", "FLT-0001", "motor_imbalance", 300.0, 318.0, "warning"),
            # matches F3, starts 1 s early (inside tolerance)
            ("E4", "FLT-0002", "battery_sag", 49.0, 95.0, "info"),
        ],
        columns=["event_id", "flight_id", "fault_type", "start_s", "end_s", "severity"],
    )


def row(m, ftype):
    return m[m["fault_type"] == ftype].iloc[0]


def test_precision_recall_f1_by_hand():
    m = evaluate(_events(), _faults())
    bs = row(m, "battery_sag")
    assert (bs.injected, bs.detected_events, bs.true_positive_events, bs.faults_found) == (2, 3, 2, 2)
    assert bs.precision == pytest.approx(2 / 3, abs=1e-3)
    assert bs.recall == 1.0
    assert bs.f1 == pytest.approx(0.8, abs=1e-3)
    assert bs.median_latency_s == pytest.approx((5 + -1) / 2)

    gps = row(m, "gps_dropout")
    assert (gps.recall, gps.precision, gps.f1) == (0.0, 0.0, 0.0)

    mi = row(m, "motor_imbalance")
    assert (mi.injected, mi.detected_events, mi.false_positive_events) == (0, 1, 1)

    micro = row(m, "micro")
    assert micro.precision == pytest.approx(2 / 4)
    assert micro.recall == pytest.approx(2 / 4)


def test_severity_filter_drops_info_events():
    m = evaluate(_events(), _faults(), min_severity="warning")
    bs = row(m, "battery_sag")
    assert bs.detected_events == 2
    assert bs.recall == 0.5


def test_empty_events():
    m = evaluate(_events().iloc[0:0], _faults())
    assert (m["recall"] == 0).all()


def test_threshold_check_ignores_types_with_no_injected_faults():
    m = evaluate(_events(), _faults())
    failures = check_thresholds(m, 0.5)
    assert any(f.startswith("gps_dropout") for f in failures)
    assert any(f.startswith("vibration_spike") for f in failures)
    assert not any(f.startswith("motor_imbalance") for f in failures)


def test_pipeline_evaluation_outputs(workspace):
    data = json.loads((workspace.reports / "evaluation.json").read_text())
    dets = {r["detector"] for r in data["metrics"]}
    assert dets == {"rule", "zscore", "iforest", "merged"}
    merged_micro = next(
        r for r in data["metrics"] if r["detector"] == "merged" and r["fault_type"] == "micro"
    )
    assert 0.0 <= merged_micro["precision"] <= 1.0 and merged_micro["injected"] > 0
    assert (workspace.reports / "evaluation.md").read_text().startswith("# Detection evaluation")
