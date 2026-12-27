from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

from ftm.db import connect, read_table  # noqa: E402
from ftm.viz import map_figure, timeseries_figure  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")


def test_figures_build(workspace):
    with connect(workspace.db, read_only=True) as con:
        tel = read_table(con, "telemetry", "flight_id = ?", ["FLT-0001"])
        ev = read_table(con, "events", "flight_id = ?", ["FLT-0001"])
    fig = timeseries_figure(tel, ev, now_s=100.0, x_max=float(tel["t_s"].max()))
    assert len(fig.data) >= 6
    m = map_figure(tel[tel["t_s"] < 100], ev, full_track=tel)
    assert len(m.data) >= 2


def test_dashboard_renders_and_replays(workspace, monkeypatch):
    monkeypatch.setenv("FTM_DB", str(workspace.db))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Altitude" in labels and "Events so far" in labels
    at.sidebar.slider[0].set_value(120.0).run()
    assert not at.exception
    at.sidebar.selectbox[0].select("FLT-0002").run()
    assert not at.exception
