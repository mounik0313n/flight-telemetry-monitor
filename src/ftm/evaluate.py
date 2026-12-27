"""Score detected events against the simulator's injected fault windows.

Event-level matching: a detected event and an injected fault match when they are in the
same flight, have the same fault type and their time windows overlap (with a small
tolerance). Then, per fault type:

* precision = detected events that match some injected fault / all detected events
* recall    = injected faults matched by some detected event / all injected faults
* F1        = harmonic mean of the two
* latency   = median (event start - fault start) over matched faults, in seconds

A detected event of the wrong type that overlaps a real fault is a false positive for the
type it claims, and does not count towards recall of the real one.
"""

from __future__ import annotations

import pandas as pd

from ftm.config import FAULT_TYPES

TOLERANCE_S = 2.0
SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}


def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def match_events(
    events: pd.DataFrame, faults: pd.DataFrame, tolerance_s: float = TOLERANCE_S
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (event matched?, fault matched?, fault detection latency in s)."""
    ev_hit = pd.Series(False, index=events.index)
    f_hit = pd.Series(False, index=faults.index)
    latency = pd.Series(float("nan"), index=faults.index)
    for fi, f in faults.iterrows():
        cand = events[
            (events["flight_id"] == f["flight_id"])
            & (events["fault_type"] == f["fault_type"])
            & (events["start_s"] <= f["end_s"] + tolerance_s)
            & (events["end_s"] >= f["start_s"] - tolerance_s)
        ]
        if len(cand):
            f_hit[fi] = True
            ev_hit[cand.index] = True
            latency[fi] = float(cand["start_s"].min() - f["start_s"])
    return ev_hit, f_hit, latency


def evaluate(
    events: pd.DataFrame,
    faults: pd.DataFrame,
    min_severity: str = "info",
    tolerance_s: float = TOLERANCE_S,
) -> pd.DataFrame:
    """Per-fault-type precision / recall / F1, plus a ``micro`` (all types) row."""
    if len(events):
        keep = events["severity"].map(SEVERITY_RANK) >= SEVERITY_RANK[min_severity]
        events = events[keep]
    ev_hit, f_hit, latency = match_events(events, faults, tolerance_s)
    rows = []
    for ftype in [*FAULT_TYPES, "micro"]:
        if ftype == "micro":
            em = pd.Series(True, index=events.index)
            fm = pd.Series(True, index=faults.index)
        else:
            em = events["fault_type"] == ftype
            fm = faults["fault_type"] == ftype
        n_det, n_true = int(em.sum()), int(fm.sum())
        tp_e, tp_f = int(ev_hit[em].sum()), int(f_hit[fm].sum())
        p = tp_e / n_det if n_det else 0.0
        r = tp_f / n_true if n_true else 0.0
        lat = latency[fm & f_hit]
        rows.append(
            {
                "fault_type": ftype,
                "injected": n_true,
                "detected_events": n_det,
                "true_positive_events": tp_e,
                "false_positive_events": n_det - tp_e,
                "faults_found": tp_f,
                "precision": round(p, 3),
                "recall": round(r, 3),
                "f1": round(_f1(p, r), 3),
                "median_latency_s": round(float(lat.median()), 2) if len(lat) else None,
            }
        )
    return pd.DataFrame(rows)


def check_thresholds(metrics: pd.DataFrame, min_f1: float) -> list[str]:
    """Fault types (with at least one injected instance) whose F1 is below ``min_f1``."""
    m = metrics[(metrics["fault_type"] != "micro") & (metrics["injected"] > 0)]
    return [f"{r.fault_type}: F1={r.f1:.3f} < {min_f1}" for r in m.itertuples() if r.f1 < min_f1]
