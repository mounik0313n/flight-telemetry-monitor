"""Streamlit monitoring dashboard.  Run:  streamlit run app/dashboard.py

Reads the DuckDB file written by the pipeline (read-only). The replay slider shows the
flight "as it happened": charts, map and live readouts only include data up to the cursor,
and an event appears once its start time has passed.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import streamlit as st

from ftm.config import default_paths
from ftm.db import connect, read_table, table_exists
from ftm.health import flight_health
from ftm.mcp_tools import db_path
from ftm.summary import llm_available, summarize, template_summary
from ftm.viz import SEVERITY_COLORS, map_figure, timeseries_figure

st.set_page_config(page_title="Flight Telemetry Monitor", layout="wide")


@st.cache_data(show_spinner=False)
def load_all(db: str, mtime: float) -> dict[str, pd.DataFrame]:
    with connect(Path(db), read_only=True) as con:
        out = {
            name: read_table(con, name)
            for name in ("telemetry", "events", "dq_report", "fault_labels", "eval_metrics")
            if table_exists(con, name)
        }
    return out


def badge(status: str) -> str:
    color = {"CRITICAL": SEVERITY_COLORS["critical"], "ATTENTION": SEVERITY_COLORS["warning"]}.get(
        status, "#2ca02c"
    )
    return (
        f"<span style='background:{color};color:white;padding:3px 10px;border-radius:4px;"
        f"font-weight:600'>{status}</span>"
    )


db = db_path()
if not db.exists():
    st.error(f"No database at `{db}`. Run `python -m ftm all` first (see README).")
    st.stop()

data = load_all(str(db), db.stat().st_mtime)
tel_all, ev_all = data["telemetry"], data.get("events", pd.DataFrame())
dq_all, truth_all = data.get("dq_report", pd.DataFrame()), data.get("fault_labels", pd.DataFrame())

st.title("Flight Telemetry Monitor")
st.caption(
    "All data is synthetic, produced by the project's seeded simulator. "
    f"Database: `{db.relative_to(default_paths().root) if db.is_relative_to(default_paths().root) else db}`"
)

flights = sorted(tel_all["flight_id"].unique())
status_of = {}
for fid in flights:
    sev = set(ev_all.loc[ev_all["flight_id"] == fid, "severity"]) if len(ev_all) else set()
    status_of[fid] = "CRITICAL" if "critical" in sev else ("ATTENTION" if "warning" in sev else "OK")

with st.sidebar:
    st.header("Flight")
    # Optional deep link: ?flight=FLT-0005&t=420&truth=1
    qp = st.query_params
    default_idx = next((i for i, f in enumerate(flights) if status_of[f] == "CRITICAL"), 0)
    if qp.get("flight") in flights:
        default_idx = flights.index(qp["flight"])
    fid = st.selectbox("Flight", flights, index=default_idx, format_func=lambda f: f"{f}  [{status_of[f]}]")
    tel = tel_all[tel_all["flight_id"] == fid].sort_values("t_s")
    ev = ev_all[ev_all["flight_id"] == fid].sort_values("start_s") if len(ev_all) else ev_all
    t_max = float(tel["t_s"].max())

    st.header("Replay")
    key = f"now_{fid}"
    if key not in st.session_state:
        try:
            st.session_state[key] = min(t_max, max(0.0, round(float(qp.get("t", t_max)) * 2) / 2))
        except ValueError:
            st.session_state[key] = t_max
    playing = st.toggle("Play (simulated live stream)", value=False, key=f"play_{fid}")
    speed = st.select_slider("Speed (s of flight per tick)", options=[2, 5, 10, 20, 40], value=10)
    if playing:  # advance the cursor before the slider widget is created
        if st.session_state[key] >= t_max:
            st.session_state[key] = 0.0
        else:
            st.session_state[key] = min(t_max, st.session_state[key] + speed)
    now = st.slider("Flight time (s)", 0.0, t_max, step=0.5, key=key)
    show_truth = st.checkbox("Overlay injected fault windows (ground truth)", value=qp.get("truth") == "1")
    st.caption(
        "Shaded bands = detected events (red critical, orange warning, blue info). "
        "Dotted outlines = simulator's injected faults."
    )

tab_flight, tab_fleet, tab_eval = st.tabs(["Flight monitor", "Fleet", "Detector evaluation"])

with tab_flight:
    live = tel[tel["t_s"] <= now]
    # an event is only "known" once it has started, and only up to the cursor
    ev_live = ev[ev["start_s"] <= now].copy() if len(ev) else ev
    if len(ev_live):
        ev_live["active"] = ev_live["end_s"] >= now
        ev_live["end_s"] = ev_live["end_s"].clip(upper=now)
        ev_live["duration_s"] = ev_live["end_s"] - ev_live["start_s"]
    dq = dq_all[dq_all["flight_id"] == fid] if len(dq_all) else None
    health = flight_health(live if len(live) > 10 else tel, ev_live, dq)

    head_l, head_r = st.columns([3, 1])
    head_l.markdown(f"### {fid} &nbsp; {badge(health['status'])}", unsafe_allow_html=True)
    head_r.markdown(f"**t = {now:.1f} s** of {t_max:.0f} s")

    cur = live.iloc[-1] if len(live) else tel.iloc[0]
    prev = live[live["t_s"] <= now - 10].iloc[-1] if len(live[live["t_s"] <= now - 10]) else cur
    c = st.columns(7)
    c[0].metric("Altitude", f"{cur['altitude_m']:.1f} m", f"{cur['altitude_m'] - prev['altitude_m']:+.1f}")
    c[1].metric("Airspeed", f"{cur['airspeed_ms']:.1f} m/s")
    c[2].metric(
        "Battery",
        f"{cur['battery_voltage_v']:.2f} V",
        f"{cur['battery_voltage_v'] - prev['battery_voltage_v']:+.2f}",
    )
    c[3].metric("Current", f"{cur['battery_current_a']:.1f} A")
    c[4].metric("Vibration", f"{cur['vibration_ms2']:.1f} m/s²")
    c[5].metric("GPS", f"{int(cur['gps_sats'])} sats" if cur["gps_fix"] else "NO FIX")
    c[6].metric("Events so far", f"{len(ev_live)}")

    st.markdown("#### Flight health")
    h = st.columns(6)
    h[0].metric("Distance", f"{health['distance_km']:.2f} km")
    h[1].metric("Max altitude", f"{health['max_altitude_m']:.0f} m")
    h[2].metric("Charge used", f"{health['charge_used_ah']:.2f} Ah")
    h[3].metric("Min voltage", f"{health['battery_min_v']:.2f} V")
    h[4].metric("Max vibration", f"{health['max_vibration_ms2']:.0f} m/s²")
    dqs = health.get("data_quality", {})
    h[5].metric(
        "Data quality",
        dqs.get("status", "n/a").upper(),
        f"{dqs.get('completeness_pct', 0):.1f}% complete",
        delta_color="off",
    )

    left, right = st.columns([3, 2])
    with left:
        truth = None
        if show_truth and len(truth_all):
            truth = truth_all[(truth_all["flight_id"] == fid) & (truth_all["start_s"] <= now)].copy()
            truth["end_s"] = truth["end_s"].clip(upper=now)
        st.plotly_chart(timeseries_figure(live, ev_live, now_s=now, truth=truth, x_max=t_max))
    with right:
        st.markdown("#### Ground track")
        st.plotly_chart(map_figure(live, ev_live, full_track=tel))
        st.markdown("#### Detected events")
        if len(ev_live):
            view = ev_live[
                [
                    "event_id",
                    "fault_type",
                    "severity",
                    "start_s",
                    "end_s",
                    "detectors",
                    "active",
                    "description",
                ]
            ]
            st.dataframe(view, hide_index=True)
        else:
            st.info("No events detected up to this point.")

        st.markdown("#### Post-flight summary")
        if now < t_max:
            st.caption("Summary covers events up to the replay cursor.")
        sum_key = f"summary_{fid}_{len(ev_live)}"
        if llm_available():
            if st.button("Generate AI summary (Claude)"):
                with st.spinner("Asking Claude..."):
                    st.session_state[sum_key] = summarize(health, ev_live, use_llm=True)
        else:
            st.caption("Set ANTHROPIC_API_KEY to enable the Claude-written summary; showing the template.")
        s = st.session_state.get(sum_key) or template_summary(health, ev_live)
        st.markdown(s.to_markdown(heading=""))

with tab_fleet:
    rows = []
    for f in flights:
        e = ev_all[ev_all["flight_id"] == f] if len(ev_all) else ev_all
        d = dq_all[dq_all["flight_id"] == f] if len(dq_all) else pd.DataFrame()
        rows.append(
            {
                "flight_id": f,
                "status": status_of[f],
                "critical": int((e["severity"] == "critical").sum()) if len(e) else 0,
                "warning": int((e["severity"] == "warning").sum()) if len(e) else 0,
                "info": int((e["severity"] == "info").sum()) if len(e) else 0,
                "fault_types": ", ".join(sorted(set(e["fault_type"]))) if len(e) else "",
                "dq_status": d["status"].iloc[0] if len(d) else "",
                "completeness_pct": d["completeness_pct"].iloc[0] if len(d) else None,
                "max_gap_s": d["max_gap_s"].iloc[0] if len(d) else None,
            }
        )
    fleet = pd.DataFrame(rows)
    k = st.columns(4)
    k[0].metric("Flights", len(fleet))
    k[1].metric("Critical", int((fleet["status"] == "CRITICAL").sum()))
    k[2].metric("Attention", int((fleet["status"] == "ATTENTION").sum()))
    k[3].metric("OK", int((fleet["status"] == "OK").sum()))
    st.dataframe(fleet, hide_index=True)

with tab_eval:
    m = data.get("eval_metrics")
    if m is None or m.empty:
        st.info("Run `python -m ftm evaluate` to score detectors against the injected faults.")
    else:
        st.markdown(
            "Event-level precision / recall / F1 against the simulator's injected fault "
            "windows. `merged` is what the dashboard shows; the others are single-detector "
            "ablations."
        )
        det = st.radio(
            "Detector",
            list(m["detector"].unique()),
            index=list(m["detector"].unique()).index("merged"),
            horizontal=True,
        )
        st.dataframe(m[m["detector"] == det].drop(columns=["detector"]), hide_index=True)

if playing and now < t_max:
    time.sleep(0.4)
    st.rerun()
