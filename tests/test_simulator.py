import numpy as np
import pandas as pd

from ftm.config import FAULT_TYPES, NO_FAULT
from ftm.simulator import TELEMETRY_COLUMNS, SimConfig, simulate, simulate_flight


def test_same_seed_is_identical():
    a = simulate(SimConfig(n_flights=3, seed=11))
    b = simulate(SimConfig(n_flights=3, seed=11))
    pd.testing.assert_frame_equal(a.telemetry, b.telemetry)
    pd.testing.assert_frame_equal(a.faults, b.faults)


def test_different_seed_differs():
    a = simulate(SimConfig(n_flights=2, seed=1)).telemetry
    b = simulate(SimConfig(n_flights=2, seed=2)).telemetry
    assert len(a) != len(b) or not np.allclose(a["altitude_m"], b["altitude_m"])


def test_flight_does_not_depend_on_fleet_size():
    small = simulate(SimConfig(n_flights=2, seed=5)).telemetry
    big = simulate(SimConfig(n_flights=6, seed=5)).telemetry
    f2_small = small[small["flight_id"] == "FLT-0002"].reset_index(drop=True)
    f2_big = big[big["flight_id"] == "FLT-0002"].reset_index(drop=True)
    pd.testing.assert_frame_equal(f2_small, f2_big)


def test_columns_and_labels_are_consistent():
    df, faults, meta = simulate_flight(0, SimConfig(seed=42, p_clean_flight=0.0))
    assert list(df.columns) == TELEMETRY_COLUMNS
    assert set(df["fault_label"]) <= {NO_FAULT, *FAULT_TYPES}
    assert faults, "p_clean_flight=0 must inject at least one fault"
    assert meta["n_injected_faults"] == len(faults)
    for f in faults:
        inside = df[(df["t_s"] >= f["start_s"]) & (df["t_s"] <= f["end_s"])]
        assert (inside["fault_label"] == f["fault_type"]).mean() > 0.95
        assert f["end_s"] > f["start_s"]


def test_faults_do_not_overlap():
    res = simulate(SimConfig(n_flights=10, seed=3))
    for _, g in res.faults.groupby("flight_id"):
        g = g.sort_values("start_s")
        assert (g["start_s"].to_numpy()[1:] > g["end_s"].to_numpy()[:-1]).all()


def test_physically_plausible_ranges_mostly_hold():
    df = simulate(SimConfig(n_flights=2, seed=9, glitch_rate=0.0)).telemetry
    assert df["altitude_m"].between(0, 200).all()
    assert df["battery_voltage_v"].between(19, 26).all()
    assert df["gps_sats"].between(0, 30).all()
