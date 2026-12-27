"""Post-flight maintenance summary: Claude when configured, deterministic template otherwise.

Grounding rules (enforced in code, not just asked for in the prompt):

* The model only receives the flight's health facts and the *detected* events.
* Its output is constrained to a JSON schema where every finding and action carries
  ``event_ids``.
* Every cited ID must be one of the detected event IDs, and every finding must cite at
  least one. If not, the LLM output is rejected and the template summary is used.
* Critical events the model did not mention are appended by the validator, so a
  summary can never silently drop one.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from ftm.config import llm_effort, llm_model

ACTIONS = {
    "battery_sag": "Capacity-test the pack and check per-cell IR; retire it if one cell is weak.",
    "motor_imbalance": "Inspect props and motor bearings on the over-working motor; check balance.",
    "gps_dropout": "Check GNSS antenna mounting and cabling; review the area for interference.",
    "vibration_spike": "Inspect prop tips, motor mounts and the flight-controller damping.",
    "altitude_oscillation": "Review altitude-controller gains and the barometer/rangefinder inputs.",
}

SYSTEM_PROMPT = """You write short post-flight maintenance summaries for a UAV operations team.

Rules:
- Use ONLY the flight facts and detected events in the user message. Do not invent events, \
sensor readings, causes or numbers that are not given.
- Every finding and every recommended action must cite the event_ids it is based on. \
Use the exact IDs as given (e.g. "FLT-0003-E02").
- If there are no events, say the flight looks nominal.
- Prioritise critical events, then warnings. Merge related events into one finding.
- Plain, specific language a technician can act on. At most 5 findings and 4 actions.
- The data is from a simulator; do not claim it is a real aircraft."""


class CitedLine(BaseModel):
    text: str = Field(description="One sentence.")
    event_ids: list[str] = Field(description="IDs of the detected events this is based on.")


class LLMSummary(BaseModel):
    headline: str = Field(description="One-line overall assessment of the flight.")
    findings: list[CitedLine]
    actions: list[CitedLine]


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "event_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "event_ids"],
                "additionalProperties": False,
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "event_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "event_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["headline", "findings", "actions"],
    "additionalProperties": False,
}


@dataclass
class FlightSummary:
    flight_id: str
    source: str  # "template" or the model id
    headline: str
    findings: list[CitedLine]
    actions: list[CitedLine]
    notes: list[str] = field(default_factory=list)

    def to_markdown(self, heading: str = "###") -> str:
        title = f"{heading} {self.flight_id} - {self.headline}" if heading else f"**{self.headline}**"
        lines = [title, "", f"_Source: {self.source}_", ""]
        if self.findings:
            lines.append("**Findings**")
            lines += [f"- {f.text} [{', '.join(f.event_ids)}]" for f in self.findings]
            lines.append("")
        if self.actions:
            lines.append("**Recommended actions**")
            lines += [f"- {a.text} [{', '.join(a.event_ids)}]" for a in self.actions]
            lines.append("")
        lines += [f"> {n}" for n in self.notes]
        return "\n".join(lines).rstrip() + "\n"

    def to_dict(self) -> dict:
        return {
            "flight_id": self.flight_id,
            "source": self.source,
            "headline": self.headline,
            "findings": [f.model_dump() for f in self.findings],
            "actions": [a.model_dump() for a in self.actions],
            "notes": self.notes,
        }


def _event_records(events: pd.DataFrame) -> list[dict]:
    cols = [
        "event_id",
        "fault_type",
        "severity",
        "start_s",
        "end_s",
        "duration_s",
        "detectors",
        "peak_feature",
        "peak_value",
        "description",
    ]
    return events[cols].to_dict(orient="records") if len(events) else []


def template_summary(health: dict, events: pd.DataFrame) -> FlightSummary:
    fid = health["flight_id"]
    if not len(events):
        return FlightSummary(fid, "template", "Nominal flight - no anomalies detected.", [], [])
    order = {"critical": 0, "warning": 1, "info": 2}
    ev = events.assign(_o=events["severity"].map(order)).sort_values(["_o", "start_s"])
    findings, actions = [], []
    for ftype, g in ev.groupby("fault_type", sort=False):
        ids = g["event_id"].tolist()
        worst = g["severity"].iloc[0]
        span = f"{g['start_s'].min():.0f}-{g['end_s'].max():.0f} s"
        n = f"{len(g)} events" if len(g) > 1 else "1 event"
        findings.append(
            CitedLine(text=f"{worst.upper()}: {g['description'].iloc[0]} ({n}, {span}).", event_ids=ids)
        )
        if worst in ("critical", "warning"):
            actions.append(CitedLine(text=ACTIONS[ftype], event_ids=ids))
    c = health["events_by_severity"]
    headline = (
        f"{health['status']}: {c['critical']} critical, {c['warning']} warning, "
        f"{c['info']} info event(s) in {health['duration_s']:.0f} s of flight."
    )
    return FlightSummary(fid, "template", headline, findings, actions)


def validate_llm_summary(raw: LLMSummary, health: dict, events: pd.DataFrame) -> FlightSummary:
    """Raise ValueError if the output cites unknown events or makes uncited claims."""
    known = set(events["event_id"]) if len(events) else set()
    lines = [*raw.findings, *raw.actions]
    unknown = sorted({i for line in lines for i in line.event_ids if i not in known})
    if unknown:
        raise ValueError(f"LLM cited unknown event IDs: {unknown}")
    if known and any(not line.event_ids for line in raw.findings):
        raise ValueError("LLM produced a finding without citing an event")
    if not known and lines:
        raise ValueError("LLM produced findings for a flight with no detected events")
    summary = FlightSummary(health["flight_id"], "", raw.headline, raw.findings, raw.actions)
    cited = {i for line in lines for i in line.event_ids}
    if len(events):
        missed = events[(events["severity"] == "critical") & ~events["event_id"].isin(cited)]
        for r in missed.itertuples():
            summary.findings.append(
                CitedLine(text=f"CRITICAL: {r.description} (added by validator).", event_ids=[r.event_id])
            )
    return summary


def build_prompt(health: dict, events: pd.DataFrame) -> str:
    facts = {k: v for k, v in health.items() if k != "events_by_type"}
    return (
        "Flight facts:\n"
        + json.dumps(facts, indent=2, default=str)
        + "\n\nDetected events (the only events that exist):\n"
        + json.dumps(_event_records(events), indent=2, default=str)
        + "\n\nWrite the post-flight maintenance summary."
    )


def llm_available() -> bool:
    """True when ANTHROPIC_API_KEY is set, or FTM_USE_LLM=1 (e.g. after `ant auth login`)."""
    return bool(os.environ.get("ANTHROPIC_API_KEY")) or os.environ.get("FTM_USE_LLM") == "1"


def llm_summary(health: dict, events: pd.DataFrame, client=None) -> FlightSummary:
    """Call Claude. Raises on any API, refusal, schema or grounding failure."""
    import anthropic

    client = client or anthropic.Anthropic()
    model = llm_model()
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": build_prompt(health, events)}],
        output_config={
            "effort": llm_effort(),
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
        # Server-side fallback on a policy decline; "default" is a no-op on models
        # that do not support it.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"no usable LLM output (stop_reason={response.stop_reason})")
    text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
    try:
        raw = LLMSummary.model_validate_json(text)
    except ValidationError as exc:
        raise ValueError(f"LLM output did not match the schema: {exc}") from exc
    summary = validate_llm_summary(raw, health, events)
    summary.source = response.model or model
    return summary


def summarize(health: dict, events: pd.DataFrame, use_llm: bool | None = None, client=None) -> FlightSummary:
    """LLM summary when enabled and it passes validation, else the template."""
    use_llm = llm_available() if use_llm is None else use_llm
    if not use_llm or not len(events):
        return template_summary(health, events)
    try:
        return llm_summary(health, events, client=client)
    except Exception as exc:  # any failure degrades to the deterministic summary
        s = template_summary(health, events)
        s.notes.append(f"LLM summary unavailable, template used instead: {type(exc).__name__}: {exc}")
        return s
