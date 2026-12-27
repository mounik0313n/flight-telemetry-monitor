import asyncio
import json

import pytest

from ftm import mcp_tools, pipeline
from ftm.cli import main


def test_cli_all_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("FTM_HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = main(["all", "--flights", "6", "--seed", "42", "--no-llm"])
    assert code == 0
    assert (tmp_path / "data" / "ftm.duckdb").exists()
    assert (tmp_path / "reports" / "fleet_summary.md").exists()
    assert len(list((tmp_path / "reports").glob("FLT-*.md"))) == 6


def test_cli_threshold_failure_returns_1(tmp_path, monkeypatch):
    monkeypatch.setenv("FTM_HOME", str(tmp_path))
    main(["all", "--flights", "4", "--seed", "42", "--no-llm"])
    assert main(["evaluate", "--min-f1", "1.01"]) == 1


def test_sweep_stage(tmp_path):
    from ftm.config import Paths

    per_seed = pipeline.stage_sweep(Paths(tmp_path), seeds=[1, 2], n_flights=3)
    assert set(per_seed["seed"]) == {1, 2}
    assert (tmp_path / "reports" / "sweep.md").read_text().startswith("# Seed sweep")


def test_report_stage(workspace):
    out = pipeline.stage_report(workspace, ["FLT-0001", "FLT-0002"], use_llm=False)
    assert [p.name for p in out] == ["fleet_summary.md", "FLT-0001.md", "FLT-0002.md"]
    text = out[1].read_text()
    assert text.startswith("# Flight FLT-0001")
    summaries = json.loads((workspace.reports / "summaries.json").read_text())
    assert {s["source"] for s in summaries} == {"template"}


# ---- MCP tools ------------------------------------------------------------------------


def test_list_flights(workspace):
    flights = mcp_tools.list_flights(db=workspace.db)
    assert len(flights) == 12
    f = flights[0]
    assert {"flight_id", "duration_s", "status", "critical", "warning", "info", "dq_status"} <= f.keys()
    json.dumps(flights)


def test_get_flight_summary(workspace):
    fid = mcp_tools.query_anomalies(db=workspace.db)[0]["flight_id"]
    s = mcp_tools.get_flight_summary(fid, db=workspace.db)
    assert s["health"]["flight_id"] == fid
    ids = {e["event_id"] for e in s["events"]}
    cited = {i for line in s["summary"]["findings"] for i in line["event_ids"]}
    assert cited == ids
    json.dumps(s, default=str)
    with pytest.raises(ValueError):
        mcp_tools.get_flight_summary("FLT-9999", db=workspace.db)


def test_query_anomalies_filters(workspace):
    allev = mcp_tools.query_anomalies(db=workspace.db)
    crit = mcp_tools.query_anomalies(severity="critical", db=workspace.db)
    warn_up = mcp_tools.query_anomalies(severity="warning", db=workspace.db)
    assert {e["severity"] for e in crit} <= {"critical"}
    assert len(crit) <= len(warn_up) <= len(allev)
    one = mcp_tools.query_anomalies(flight_id=allev[0]["flight_id"], db=workspace.db)
    assert {e["flight_id"] for e in one} == {allev[0]["flight_id"]}
    assert len(mcp_tools.query_anomalies(limit=1, db=workspace.db)) == 1
    with pytest.raises(ValueError):
        mcp_tools.query_anomalies(severity="bogus", db=workspace.db)
    with pytest.raises(ValueError):
        mcp_tools.query_anomalies(fault_type="engine_fire", db=workspace.db)


def test_explain_event(workspace):
    ev = mcp_tools.query_anomalies(db=workspace.db)[0]
    out = mcp_tools.explain_event(ev["event_id"], padding_s=5, db=workspace.db)
    assert out["event"]["event_id"] == ev["event_id"]
    rows = out["window"]["rows"]
    assert rows and rows[0]["t_s"] >= ev["start_s"] - 5 - 1e-9 and rows[-1]["t_s"] <= ev["end_s"] + 5 + 1e-9
    assert out["why"]["feature"] == ev["peak_feature"]
    json.dumps(out)
    with pytest.raises(ValueError):
        mcp_tools.explain_event("FLT-0001-E99", db=workspace.db)


def test_mcp_server_registers_and_calls_tools(workspace, monkeypatch):
    from ftm.mcp_server import build_server

    monkeypatch.setenv("FTM_DB", str(workspace.db))
    server = build_server()
    tools = asyncio.run(server.list_tools())
    assert {t.name for t in tools} == {
        "list_flights",
        "get_flight_summary",
        "query_anomalies",
        "explain_event",
    }
    result = asyncio.run(server.call_tool("list_flights", {}))
    assert "FLT-0001" in str(result)
