"""Stage functions behind the CLI. Each reads its inputs from disk/DuckDB and writes outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ftm.config import Paths
from ftm.db import connect, read_table, replace_table, table_exists
from ftm.detect import DetectConfig, detect_points, merge_events
from ftm.evaluate import check_thresholds, evaluate
from ftm.features import compute_features
from ftm.health import flight_health
from ftm.ingest import IngestSummary, ingest, write_raw
from ftm.simulator import SimConfig, simulate
from ftm.summary import FlightSummary, summarize

ABLATIONS = {
    "rule": ("rule",),
    "zscore": ("zscore",),
    "iforest": ("iforest",),
    "merged": ("rule", "zscore", "iforest"),
}


def stage_simulate(paths: Paths, cfg: SimConfig) -> dict:
    result = simulate(cfg)
    write_raw(result, paths)
    return {
        "flights": cfg.n_flights,
        "rows": len(result.telemetry),
        "injected_faults": len(result.faults),
        "seed": cfg.seed,
        "out": str(paths.raw),
    }


def stage_ingest(paths: Paths, hz: float = 2.0) -> IngestSummary:
    return ingest(paths, hz=hz)


def stage_detect(paths: Paths, cfg: DetectConfig | None = None) -> dict:
    with connect(paths.db) as con:
        if not table_exists(con, "telemetry"):
            raise RuntimeError("no telemetry table - run `python -m ftm ingest` first")
        tel = read_table(con, "telemetry")
        # The ground-truth label never reaches a detector.
        feat = compute_features(tel.drop(columns=["fault_label"], errors="ignore"))
        pts = detect_points(feat, cfg)
        events = merge_events(pts, feat)
        replace_table(con, "features", feat)
        replace_table(con, "anomaly_points", pts)
        replace_table(con, "events", events)
    return {
        "points": len(pts),
        "events": len(events),
        "by_severity": events["severity"].value_counts().to_dict() if len(events) else {},
    }


def stage_evaluate(paths: Paths, min_f1: float | None = None) -> tuple[pd.DataFrame, list[str]]:
    with connect(paths.db) as con:
        faults = read_table(con, "fault_labels")
        feat = read_table(con, "features")
        pts = read_table(con, "anomaly_points")
        events = read_table(con, "events")
        frames = []
        for name, dets in ABLATIONS.items():
            ev = events if name == "merged" else merge_events(pts[pts["detector"].isin(dets)], feat)
            frames.append(evaluate(ev, faults).assign(detector=name))
        metrics = pd.concat(frames, ignore_index=True)
        replace_table(con, "eval_metrics", metrics)
    merged = metrics[metrics["detector"] == "merged"]
    failures = check_thresholds(merged, min_f1) if min_f1 is not None else []
    paths.ensure()
    (paths.reports / "evaluation.json").write_text(
        json.dumps(
            {"metrics": metrics.to_dict(orient="records"), "min_f1": min_f1, "failures": failures},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    (paths.reports / "evaluation.md").write_text(metrics_markdown(metrics), encoding="utf-8")
    return metrics, failures


def stage_sweep(paths: Paths, seeds: list[int], n_flights: int = 40) -> pd.DataFrame:
    """Robustness check: simulate + validate + detect + evaluate in memory for many seeds.

    Returns per-seed, per-type metrics and writes reports/sweep.csv plus pooled totals in
    reports/sweep.md. Does not touch the DuckDB file.
    """
    from ftm.detect import run_detection
    from ftm.schema import validate

    frames = []
    for seed in seeds:
        sim = simulate(SimConfig(n_flights=n_flights, seed=seed))
        tel, _ = validate(sim.telemetry.drop_duplicates(["flight_id", "t_s"]).reset_index(drop=True))
        _, _, ev = run_detection(tel.drop(columns=["fault_label"]))
        frames.append(evaluate(ev, sim.faults).assign(seed=seed))
    per_seed = pd.concat(frames, ignore_index=True)
    pooled = per_seed.groupby("fault_type", sort=False)[
        ["injected", "detected_events", "true_positive_events", "faults_found"]
    ].sum()
    pooled["precision"] = pooled["true_positive_events"] / pooled["detected_events"].where(
        pooled["detected_events"] > 0
    )
    pooled["recall"] = pooled["faults_found"] / pooled["injected"].where(pooled["injected"] > 0)
    pooled["f1"] = 2 * pooled["precision"] * pooled["recall"] / (pooled["precision"] + pooled["recall"])
    paths.ensure()
    per_seed.to_csv(paths.reports / "sweep.csv", index=False)
    lines = [
        f"# Seed sweep: {len(seeds)} seeds x {n_flights} flights (merged detector, pooled)",
        "",
        "| fault type | injected | detected | precision | recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ft, r in pooled.fillna(0).iterrows():
        lines.append(
            f"| {ft} | {int(r.injected)} | {int(r.detected_events)} | {r.precision:.3f} "
            f"| {r.recall:.3f} | {r.f1:.3f} |"
        )
    micro = per_seed[per_seed["fault_type"] == "micro"]["f1"]
    lines += ["", f"Per-seed micro F1: mean {micro.mean():.3f}, min {micro.min():.3f}, max {micro.max():.3f}"]
    (paths.reports / "sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return per_seed


def metrics_markdown(metrics: pd.DataFrame) -> str:
    out = ["# Detection evaluation (event level)", ""]
    for det, g in metrics.groupby("detector", sort=False):
        out += [
            f"## {det}",
            "",
            "| fault type | injected | detected | precision | recall | F1 | median latency (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in g.itertuples():
            lat = (
                "-"
                if r.median_latency_s is None or pd.isna(r.median_latency_s)
                else f"{r.median_latency_s:.1f}"
            )
            out.append(
                f"| {r.fault_type} | {r.injected} | {r.detected_events} | {r.precision:.3f} "
                f"| {r.recall:.3f} | {r.f1:.3f} | {lat} |"
            )
        out.append("")
    return "\n".join(out)


def load_flight(con, flight_id: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tel = read_table(con, "telemetry", "flight_id = ?", [flight_id])
    ev = (
        read_table(con, "events", "flight_id = ?", [flight_id])
        if table_exists(con, "events")
        else pd.DataFrame()
    )
    dq = (
        read_table(con, "dq_report", "flight_id = ?", [flight_id]) if table_exists(con, "dq_report") else None
    )
    return tel, ev, dq


def stage_report(
    paths: Paths, flight_ids: list[str] | None = None, use_llm: bool | None = None
) -> list[Path]:
    paths.ensure()
    written: list[Path] = []
    summaries: list[FlightSummary] = []
    with connect(paths.db, read_only=True) as con:
        ids = flight_ids or [
            r[0] for r in con.execute("SELECT DISTINCT flight_id FROM telemetry ORDER BY 1").fetchall()
        ]
        for fid in ids:
            tel, ev, dq = load_flight(con, fid)
            if tel.empty:
                raise KeyError(f"unknown flight {fid}")
            health = flight_health(tel, ev, dq)
            s = summarize(health, ev, use_llm=use_llm)
            summaries.append(s)
            p = paths.reports / f"{fid}.md"
            p.write_text(_flight_report(health, s, ev), encoding="utf-8")
            written.append(p)
    fleet = paths.reports / "fleet_summary.md"
    fleet.write_text(
        "# Fleet post-flight summary\n\n" + "\n".join(s.to_markdown() for s in summaries), encoding="utf-8"
    )
    (paths.reports / "summaries.json").write_text(
        json.dumps([s.to_dict() for s in summaries], indent=2), encoding="utf-8"
    )
    return [fleet, *written]


def _flight_report(health: dict, s: FlightSummary, ev: pd.DataFrame) -> str:
    facts = "\n".join(f"| {k} | {v} |" for k, v in health.items() if not isinstance(v, dict))
    table = "_No events._"
    if len(ev):
        cols = ["event_id", "fault_type", "severity", "start_s", "end_s", "detectors", "description"]
        rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        rows += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in ev[cols].iterrows()]
        table = "\n".join(rows)
    return (
        f"# Flight {health['flight_id']} - {health['status']}\n\n"
        "Synthetic data from the ftm simulator.\n\n"
        f"## Summary\n\n{s.to_markdown()}\n## Flight facts\n\n| fact | value |\n|---|---|\n{facts}\n\n"
        f"## Detected events\n\n{table}\n"
    )
