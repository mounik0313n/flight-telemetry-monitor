import pandera.pandas as pa
import pytest

from ftm.db import connect, read_table
from ftm.quality import find_gaps
from ftm.schema import validate
from ftm.simulator import SimConfig, simulate


def _clean_frame():
    return (
        simulate(SimConfig(n_flights=1, seed=4, glitch_rate=0.0))
        .telemetry.drop_duplicates(["flight_id", "t_s"])
        .reset_index(drop=True)
    )


def test_clean_frame_passes():
    df = _clean_frame()
    valid, quarantine = validate(df)
    assert len(valid) == len(df)
    assert quarantine.empty


def test_out_of_range_rows_are_quarantined_with_reason():
    df = _clean_frame()
    df.loc[10, "battery_voltage_v"] = 655.35
    df.loc[20, "altitude_m"] = -9999.0
    df.loc[30, "motor_rpm_3"] = -5.0
    valid, quarantine = validate(df)
    assert len(valid) == len(df) - 3
    assert sorted(quarantine.index) == [10, 20, 30]
    reasons = " ".join(quarantine["reason"])
    assert "battery_voltage_v" in reasons and "altitude_m" in reasons and "motor_rpm_3" in reasons


def test_missing_column_is_a_hard_failure():
    df = _clean_frame().drop(columns=["battery_voltage_v"])
    with pytest.raises(pa.errors.SchemaErrors):
        validate(df)


def test_find_gaps():
    import pandas as pd

    t = pd.Series([0, 0.5, 1.0, 4.0, 4.5, 5.0, 10.0])
    gaps = find_gaps(t, hz=2.0)
    assert gaps["gap_s"].tolist() == [3.0, 5.0]


def test_ingest_tables_and_dq_report(workspace):
    with connect(workspace.db, read_only=True) as con:
        tel = read_table(con, "telemetry")
        dq = read_table(con, "dq_report")
        quarantine = read_table(con, "quarantine")
    assert not tel.duplicated(["flight_id", "t_s"]).any()
    assert len(dq) == tel["flight_id"].nunique() == 12
    assert set(dq["status"]) <= {"ok", "warn", "fail"}
    assert (dq["completeness_pct"] > 90).all()
    # the simulator injects link-loss gaps and corrupt values; ingestion must catch them
    assert dq["gap_count"].sum() > 0
    assert len(quarantine) > 0 and quarantine["reason"].str.len().gt(0).all()
    assert (workspace.staging / "telemetry_clean.parquet").exists()
