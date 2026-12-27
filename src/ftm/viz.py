"""Plotly figure builders for the dashboard (kept out of the Streamlit script so they are testable)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SEVERITY_COLORS = {"critical": "#d62728", "warning": "#ff9f1c", "info": "#1f77b4"}
MOTOR_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]

PANELS = [
    ("Altitude (m)", [("altitude_m", "altitude", "#4c78a8")]),
    ("Vertical speed (m/s)", [("vertical_speed_ms", "vertical speed", "#72b7b2")]),
    (
        "Battery (V / A)",
        [("battery_voltage_v", "voltage", "#54a24b"), ("battery_current_a", "current", "#e45756")],
    ),
    ("Motor RPM", [(f"motor_rpm_{i}", f"motor {i}", MOTOR_COLORS[i - 1]) for i in range(1, 5)]),
    ("Vibration (m/s^2)", [("vibration_ms2", "vibration", "#9d755d")]),
    ("GPS HDOP / sats", [("gps_hdop", "HDOP", "#b279a2"), ("gps_sats", "satellites", "#bab0ac")]),
]


def timeseries_figure(
    tel: pd.DataFrame,
    events: pd.DataFrame,
    now_s: float | None = None,
    truth: pd.DataFrame | None = None,
    x_max: float | None = None,
) -> go.Figure:
    """Stacked, x-linked panels. Detected events are shaded by severity; optional ground
    truth fault windows are drawn as dotted outlines; ``now_s`` draws the replay cursor."""
    fig = make_subplots(
        rows=len(PANELS),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        subplot_titles=[p[0] for p in PANELS],
    )
    for row, (_title, series) in enumerate(PANELS, start=1):
        for col, name, color in series:
            fig.add_trace(
                go.Scattergl(
                    x=tel["t_s"],
                    y=tel[col],
                    name=name,
                    mode="lines",
                    line={"width": 1.4, "color": color},
                    legendgroup=str(row),
                ),
                row=row,
                col=1,
            )
    for e in events.itertuples() if len(events) else []:
        fig.add_vrect(
            x0=e.start_s,
            x1=max(e.end_s, e.start_s + 1),
            fillcolor=SEVERITY_COLORS.get(e.severity, "#888"),
            opacity=0.18,
            line_width=0,
            row="all",
            col=1,
        )
        fig.add_annotation(
            x=e.start_s,
            y=1.0,
            yref="paper",
            text=e.event_id.split("-")[-1],
            showarrow=False,
            font={"size": 10, "color": SEVERITY_COLORS.get(e.severity, "#888")},
            xanchor="left",
        )
    if truth is not None and len(truth):
        for f in truth.itertuples():
            fig.add_vrect(
                x0=f.start_s,
                x1=f.end_s,
                line={"dash": "dot", "width": 1, "color": "#555"},
                fillcolor="rgba(0,0,0,0)",
                row="all",
                col=1,
            )
    if now_s is not None:
        fig.add_vline(x=now_s, line={"color": "#111", "width": 1.5, "dash": "dash"})
    fig.update_layout(
        height=1050,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.06},
        template="plotly_white",
    )
    fig.update_xaxes(title_text="flight time (s)", row=len(PANELS), col=1)
    if x_max is not None:
        fig.update_xaxes(range=[0, x_max])
    return fig


def map_figure(tel: pd.DataFrame, events: pd.DataFrame, full_track: pd.DataFrame | None = None) -> go.Figure:
    """Ground track up to the replay cursor, the current position, and event locations."""
    fig = go.Figure()
    pos = tel.dropna(subset=["gps_lat", "gps_lon"])
    if full_track is not None:
        ft = full_track.dropna(subset=["gps_lat", "gps_lon"])
        fig.add_trace(
            go.Scattermap(
                lat=ft["gps_lat"],
                lon=ft["gps_lon"],
                mode="lines",
                name="planned/full",
                line={"width": 1, "color": "#bbbbbb"},
            )
        )
    fig.add_trace(
        go.Scattermap(
            lat=pos["gps_lat"],
            lon=pos["gps_lon"],
            mode="lines",
            name="track",
            line={"width": 3, "color": "#4c78a8"},
        )
    )
    if len(pos):
        last = pos.iloc[-1]
        fig.add_trace(
            go.Scattermap(
                lat=[last["gps_lat"]],
                lon=[last["gps_lon"]],
                mode="markers",
                name="aircraft",
                marker={"size": 14, "color": "#111"},
            )
        )
    for e in events.itertuples() if len(events) else []:
        seg = pos[(pos["t_s"] >= e.start_s) & (pos["t_s"] <= e.end_s)]
        if len(seg):
            fig.add_trace(
                go.Scattermap(
                    lat=seg["gps_lat"],
                    lon=seg["gps_lon"],
                    mode="markers",
                    name=e.event_id,
                    marker={"size": 7, "color": SEVERITY_COLORS.get(e.severity, "#888")},
                    hovertext=f"{e.event_id} {e.fault_type} ({e.severity})",
                    showlegend=False,
                )
            )
    ref = full_track if full_track is not None and len(full_track.dropna(subset=["gps_lat"])) else pos
    ref = ref.dropna(subset=["gps_lat", "gps_lon"])
    center = {"lat": float(ref["gps_lat"].mean()), "lon": float(ref["gps_lon"].mean())} if len(ref) else None
    fig.update_layout(
        map={"style": "open-street-map", "zoom": 14.3, **({"center": center} if center else {})},
        height=420,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        legend={"orientation": "h", "y": 0},
    )
    return fig
