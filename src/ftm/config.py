"""Paths, constants and environment-driven settings shared by every stage."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

FAULT_TYPES: tuple[str, ...] = (
    "battery_sag",
    "motor_imbalance",
    "gps_dropout",
    "vibration_spike",
    "altitude_oscillation",
)

NO_FAULT = "none"

# Default home position: the PX4 SITL default home (a public, neutral test location).
HOME_LAT = 47.397742
HOME_LON = 8.545594

CELLS = 6  # simulated 6S LiPo pack


@dataclass(frozen=True)
class Paths:
    """Filesystem layout for one pipeline workspace (default: ./data and ./reports)."""

    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def staging(self) -> Path:
        return self.data / "staging"

    @property
    def db(self) -> Path:
        return self.data / "ftm.duckdb"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> Paths:
        for p in (self.raw, self.staging, self.reports):
            p.mkdir(parents=True, exist_ok=True)
        return self


def default_paths() -> Paths:
    """Workspace root from FTM_HOME, else the current working directory."""
    return Paths(Path(os.environ.get("FTM_HOME", ".")).resolve())


def llm_model() -> str:
    return os.environ.get("FTM_MODEL", "claude-opus-5-6")


def llm_effort() -> str:
    return os.environ.get("FTM_EFFORT", "low")
