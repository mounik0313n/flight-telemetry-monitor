"""Raw Parquet -> dedupe -> validate -> staging Parquet -> DuckDB tables."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ftm.config import Paths
from ftm.db import connect, replace_table, replace_table_from_parquet
from ftm.quality import quality_report
from ftm.schema import validate
from ftm.simulator import SimResult


def write_raw(result: SimResult, paths: Paths) -> None:
    """Persist simulator output as the 'raw landing zone' an ingestion job would read."""
    paths.ensure()
    result.telemetry.to_parquet(paths.raw / "telemetry.parquet", index=False)
    result.faults.to_parquet(paths.raw / "fault_labels.parquet", index=False)
    result.flights.to_parquet(paths.raw / "flights.parquet", index=False)


@dataclass
class IngestSummary:
    rows_raw: int
    rows_valid: int
    rows_quarantined: int
    duplicates_removed: int
    flights: int
    dq_warn: int
    dq_fail: int


def ingest(paths: Paths, hz: float = 2.0) -> IngestSummary:
    raw_path = paths.raw / "telemetry.parquet"
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found - run `python -m ftm simulate` first")
    raw = pd.read_parquet(raw_path)

    dup_mask = raw.duplicated(subset=["flight_id", "t_s"], keep="first")
    duplicates = raw[dup_mask]
    deduped = raw[~dup_mask].reset_index(drop=True)

    valid, quarantine = validate(deduped)
    valid = valid.sort_values(["flight_id", "t_s"]).reset_index(drop=True)
    dq = quality_report(raw, valid, quarantine, duplicates, hz=hz)

    paths.ensure()
    staging = paths.staging / "telemetry_clean.parquet"
    valid.to_parquet(staging, index=False)

    with connect(paths.db) as con:
        replace_table_from_parquet(con, "telemetry", staging)
        replace_table(con, "quarantine", quarantine.reset_index(drop=True))
        replace_table(con, "dq_report", dq)
        for name in ("fault_labels", "flights"):
            p = paths.raw / f"{name}.parquet"
            if p.exists():
                replace_table_from_parquet(con, name, p)

    return IngestSummary(
        rows_raw=len(raw),
        rows_valid=len(valid),
        rows_quarantined=len(quarantine),
        duplicates_removed=len(duplicates),
        flights=int(valid["flight_id"].nunique()),
        dq_warn=int((dq["status"] == "warn").sum()),
        dq_fail=int((dq["status"] == "fail").sum()),
    )
