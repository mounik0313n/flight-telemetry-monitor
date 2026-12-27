from __future__ import annotations

import pandas as pd
import pytest

from ftm import pipeline
from ftm.config import Paths
from ftm.simulator import SimConfig


@pytest.fixture(scope="session")
def workspace(tmp_path_factory) -> Paths:
    """A full pipeline run (simulate -> ingest -> detect -> evaluate) on 12 flights."""
    paths = Paths(tmp_path_factory.mktemp("ftm")).ensure()
    pipeline.stage_simulate(paths, SimConfig(n_flights=12, seed=42))
    pipeline.stage_ingest(paths)
    pipeline.stage_detect(paths)
    pipeline.stage_evaluate(paths)
    return paths


def make_features(n: int = 200, hz: float = 2.0, **overrides) -> pd.DataFrame:
    """A quiet, airborne feature frame for one flight; override columns per test."""
    t = [i / hz for i in range(n)]
    df = pd.DataFrame(
        {
            "flight_id": "FLT-0001",
            "t_s": t,
            "gps_hdop": 0.8,
            "gps_sats": 15,
            "gps_fix": True,
            "vibration_ms2": 10.0,
            "rpm_mean": 5000.0,
            "rpm_asym": 20.0,
            "airborne": True,
            "vz_hp_std": 0.12,
            "v_resid": 0.0,
            "battery_voltage_v": 24.0,
        }
    )
    for k, v in overrides.items():
        df[k] = v
    return df
