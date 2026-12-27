"""Command line: python -m ftm {simulate,ingest,detect,evaluate,report,all}."""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from ftm.config import default_paths
from ftm.detect import DetectConfig
from ftm.simulator import SimConfig


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # optional
        pass


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ftm", description="UAV flight telemetry monitor (synthetic data).")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="generate synthetic flights with labelled faults")
    s.add_argument("--flights", type=int, default=40)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--hz", type=float, default=2.0)

    i = sub.add_parser("ingest", help="validate raw parquet and load DuckDB")
    i.add_argument("--hz", type=float, default=2.0)

    d = sub.add_parser("detect", help="run rule, z-score and IsolationForest detectors")
    d.add_argument("--z-threshold", type=float, default=DetectConfig.z_threshold)
    d.add_argument("--contamination", type=float, default=DetectConfig.iforest_contamination)

    e = sub.add_parser("evaluate", help="precision/recall/F1 per fault type vs injected labels")
    e.add_argument("--min-f1", type=float, default=None, help="exit 1 if any fault type is below this")

    r = sub.add_parser("report", help="write per-flight reports with an AI or template summary")
    r.add_argument("--flight", action="append", help="flight id (repeatable); default all")
    r.add_argument("--no-llm", action="store_true", help="force the deterministic template")

    w = sub.add_parser("sweep", help="evaluate over many seeds (in memory) for a robustness check")
    w.add_argument("--start", type=int, default=100)
    w.add_argument("--count", type=int, default=10)
    w.add_argument("--flights", type=int, default=40)

    a = sub.add_parser("all", help="simulate -> ingest -> detect -> evaluate -> report")
    a.add_argument("--flights", type=int, default=40)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--min-f1", type=float, default=None)
    a.add_argument("--no-llm", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = build_parser().parse_args(argv)
    paths = default_paths().ensure()
    from ftm import pipeline

    if args.cmd == "sweep":
        pipeline.stage_sweep(paths, list(range(args.start, args.start + args.count)), args.flights)
        print((paths.reports / "sweep.md").read_text(encoding="utf-8"))
        return 0
    if args.cmd in ("simulate", "all"):
        hz = getattr(args, "hz", 2.0)
        print(
            "simulate:",
            pipeline.stage_simulate(paths, SimConfig(n_flights=args.flights, seed=args.seed, hz=hz)),
        )
    if args.cmd in ("ingest", "all"):
        print("ingest:", pipeline.stage_ingest(paths, hz=getattr(args, "hz", 2.0)))
    if args.cmd in ("detect", "all"):
        cfg = DetectConfig(
            z_threshold=getattr(args, "z_threshold", DetectConfig.z_threshold),
            iforest_contamination=getattr(args, "contamination", DetectConfig.iforest_contamination),
        )
        print("detect:", pipeline.stage_detect(paths, cfg))
    failures: list[str] = []
    if args.cmd in ("evaluate", "all"):
        metrics, failures = pipeline.stage_evaluate(paths, args.min_f1)
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            cols = [
                "detector",
                "fault_type",
                "injected",
                "detected_events",
                "precision",
                "recall",
                "f1",
                "median_latency_s",
            ]
            print(metrics[cols].to_string(index=False))
        for f in failures:
            print("THRESHOLD FAILED:", f, file=sys.stderr)
    if args.cmd in ("report", "all"):
        use_llm = False if args.no_llm else None
        out = pipeline.stage_report(paths, getattr(args, "flight", None), use_llm=use_llm)
        print(f"report: wrote {len(out)} files to {paths.reports}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
