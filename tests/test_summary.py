import json
from types import SimpleNamespace

import pandas as pd
import pytest

from ftm.summary import (
    CitedLine,
    LLMSummary,
    build_prompt,
    summarize,
    template_summary,
    validate_llm_summary,
)

HEALTH = {
    "flight_id": "FLT-0007",
    "status": "CRITICAL",
    "duration_s": 600.0,
    "events_by_severity": {"critical": 1, "warning": 1, "info": 0},
    "events_by_type": {"battery_sag": 1, "gps_dropout": 1},
}


def _events():
    return pd.DataFrame(
        [
            {
                "event_id": "FLT-0007-E01",
                "fault_type": "battery_sag",
                "severity": "critical",
                "start_s": 120.0,
                "end_s": 170.0,
                "duration_s": 50.0,
                "detectors": "rule,zscore",
                "peak_feature": "v_resid",
                "peak_value": -1.9,
                "description": "Battery voltage 1.90 V below the load-compensated expectation",
            },
            {
                "event_id": "FLT-0007-E02",
                "fault_type": "gps_dropout",
                "severity": "warning",
                "start_s": 300.0,
                "end_s": 315.0,
                "duration_s": 15.0,
                "detectors": "rule",
                "peak_feature": "gps_hdop",
                "peak_value": 4.0,
                "description": "GPS degraded (HDOP up to 4.0, fix lost or few satellites)",
            },
        ]
    )


class FakeClient:
    """Stands in for anthropic.Anthropic(); records the request and returns canned output."""

    def __init__(self, payload: dict | str, stop_reason: str = "end_turn"):
        text = payload if isinstance(payload, str) else json.dumps(payload)
        self.calls = []
        self.response = SimpleNamespace(
            stop_reason=stop_reason,
            model="claude-test-model",
            content=[SimpleNamespace(type="text", text=text)],
        )
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_template_cites_every_event():
    s = template_summary(HEALTH, _events())
    cited = {i for line in s.findings for i in line.event_ids}
    assert cited == {"FLT-0007-E01", "FLT-0007-E02"}
    assert s.source == "template"
    md = s.to_markdown()
    assert "FLT-0007-E01" in md and "CRITICAL" in md


def test_template_for_clean_flight():
    s = template_summary({**HEALTH, "status": "OK"}, _events().iloc[0:0])
    assert "no anomalies" in s.headline.lower()
    assert s.findings == [] and s.actions == []


def test_validator_rejects_invented_event():
    raw = LLMSummary(
        headline="x", findings=[CitedLine(text="Motor 3 failed", event_ids=["FLT-0007-E09"])], actions=[]
    )
    with pytest.raises(ValueError, match="unknown event"):
        validate_llm_summary(raw, HEALTH, _events())


def test_validator_rejects_uncited_finding():
    raw = LLMSummary(headline="x", findings=[CitedLine(text="Something", event_ids=[])], actions=[])
    with pytest.raises(ValueError, match="without citing"):
        validate_llm_summary(raw, HEALTH, _events())


def test_validator_appends_missed_critical_event():
    raw = LLMSummary(
        headline="GPS issue",
        findings=[CitedLine(text="GPS degraded", event_ids=["FLT-0007-E02"])],
        actions=[],
    )
    s = validate_llm_summary(raw, HEALTH, _events())
    assert any("FLT-0007-E01" in line.event_ids and "validator" in line.text for line in s.findings)


def test_llm_path_with_fake_client(monkeypatch):
    monkeypatch.setenv("FTM_MODEL", "claude-opus-5-6")
    payload = {
        "headline": "Battery sag and a short GPS dropout.",
        "findings": [
            {"text": "Pack sagged 1.9 V under load.", "event_ids": ["FLT-0007-E01"]},
            {"text": "GPS degraded for 15 s.", "event_ids": ["FLT-0007-E02"]},
        ],
        "actions": [{"text": "Capacity-test the pack.", "event_ids": ["FLT-0007-E01"]}],
    }
    client = FakeClient(payload)
    s = summarize(HEALTH, _events(), use_llm=True, client=client)
    assert s.source == "claude-test-model"
    assert [f.event_ids for f in s.findings] == [["FLT-0007-E01"], ["FLT-0007-E02"]]
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-6"
    assert call["output_config"]["format"]["type"] == "json_schema"
    # only detected events are sent to the model
    assert "FLT-0007-E01" in call["messages"][0]["content"]


def test_hallucinated_id_falls_back_to_template():
    payload = {"headline": "h", "findings": [{"text": "t", "event_ids": ["FLT-0099-E01"]}], "actions": []}
    s = summarize(HEALTH, _events(), use_llm=True, client=FakeClient(payload))
    assert s.source == "template"
    assert "unknown event IDs" in s.notes[0]


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_unusable_stop_reason_falls_back(stop):
    s = summarize(HEALTH, _events(), use_llm=True, client=FakeClient({}, stop_reason=stop))
    assert s.source == "template" and stop in s.notes[0]


def test_malformed_json_falls_back():
    s = summarize(HEALTH, _events(), use_llm=True, client=FakeClient("not json"))
    assert s.source == "template" and s.notes


def test_no_key_means_template(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("FTM_USE_LLM", raising=False)
    s = summarize(HEALTH, _events())
    assert s.source == "template" and not s.notes


def test_prompt_contains_only_given_events():
    p = build_prompt(HEALTH, _events())
    assert "FLT-0007-E01" in p and "FLT-0007-E02" in p and "E03" not in p
