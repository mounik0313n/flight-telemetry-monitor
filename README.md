# flight-telemetry-monitor

[![CI](https://github.com/mounik0313n/flight-telemetry-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/mounik0313n/flight-telemetry-monitor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An end-to-end pipeline for UAV flight telemetry: simulate flights with labelled faults,
ingest them into DuckDB with schema validation and data-quality checks, detect anomalies
with rules plus statistical/ML detectors, score the detectors against ground truth, and
monitor flights in a Streamlit dashboard with a replay slider and a post-flight
maintenance summary (written by Claude when an API key is set, by a template otherwise).
An MCP server exposes the same data to Claude Desktop / Claude Code.

> **About the data.** During an R&D internship I built telemetry dashboards for VTOL
> drones. That work is confidential. This repository is an independent, open re-creation
> of the general idea and uses **only simulated flights** from the seeded simulator in
> this repo. It contains no real flight logs, no real aircraft specifications and nothing
> from that system.

![Dashboard replaying a flight at t = 380 s, with detected events shaded and the injected fault windows outlined](docs/img/dashboard-replay.png)

## What it does

```mermaid
flowchart LR
    SIM["Simulator<br/>seeded, 5 fault types,<br/>nuisance events, DQ issues"] -->|raw Parquet| ING
    ING["Ingest<br/>dedupe · pandera schema ·<br/>quarantine · DQ report"] -->|staging Parquet| DB[(DuckDB)]
    DB --> FEAT["Features<br/>load-compensated voltage,<br/>RPM asymmetry, high-pass vz"]
    FEAT --> R[Rules] & Z[Rolling robust z-score] & IF[IsolationForest]
    R & Z & IF --> MERGE["Merge into events<br/>persistence filter · severity"]
    MERGE --> DB
    DB --> EVAL["Evaluate<br/>P / R / F1 per fault type<br/>vs injected labels"]
    DB --> DASH["Streamlit dashboard<br/>replay · map · events"]
    DB --> REP["Reports<br/>Claude or template summary,<br/>every line cites event IDs"]
    DB --> MCP["MCP server<br/>4 read-only tools"]
```

| Stage | What happens | Code |
|---|---|---|
| `simulate` | Kinematic multirotor/VTOL flight model at 2 Hz: altitude, airspeed, vertical speed, battery V/A/temperature, 4 motor RPMs, GPS lat/lon/fix/sats/HDOP, roll/pitch/yaw, vibration. Injects labelled faults (battery sag, motor imbalance, GPS dropout, vibration spike, altitude-hold oscillation), unlabelled nuisances that look similar (turbulence, aggressive manoeuvres, GPS multipath, thermals, payload current spikes) and data-quality problems (packet loss, link-loss gaps, duplicate packets, corrupt values). | [`simulator.py`](src/ftm/simulator.py) |
| `ingest` | Raw Parquet, then dedupe on (flight, time), pandera validation (types and physical ranges), bad rows quarantined with a reason, staging Parquet, DuckDB tables, per-flight DQ report (completeness, gaps, max gap, quarantined rows, GPS no-fix %). | [`ingest.py`](src/ftm/ingest.py), [`schema.py`](src/ftm/schema.py), [`quality.py`](src/ftm/quality.py) |
| `detect` | Features, then three detectors, then events with start/end, agreeing detectors, peak value and severity. The ground-truth label column is dropped before features are computed. | [`features.py`](src/ftm/features.py), [`detect.py`](src/ftm/detect.py) |
| `evaluate` | Event-level precision/recall/F1 and detection latency per fault type, for each detector alone and merged. `--min-f1` turns it into a gate. | [`evaluate.py`](src/ftm/evaluate.py) |
| `report` | Per-flight Markdown report and fleet summary. | [`summary.py`](src/ftm/summary.py), [`pipeline.py`](src/ftm/pipeline.py) |
| dashboard | Flight picker, live readouts, 6 linked time-series panels with event bands, map track, events table, replay slider with Play, flight health, fleet table, detector evaluation tab. | [`app/dashboard.py`](app/dashboard.py), [`viz.py`](src/ftm/viz.py) |
| MCP | `list_flights`, `get_flight_summary`, `query_anomalies`, `explain_event`. | [`mcp_server.py`](src/ftm/mcp_server.py), [`mcp_tools.py`](src/ftm/mcp_tools.py) |

## Quickstart

Needs Python 3.11 or newer. Nothing below needs network access after install, and nothing needs an API key.

**Windows (PowerShell or cmd)**

```powershell
git clone https://github.com/mounik0313n/flight-telemetry-monitor
cd flight-telemetry-monitor
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dashboard,dev]"
.venv\Scripts\python -m ftm all
.venv\Scripts\python -m streamlit run app\dashboard.py
```

**macOS / Linux**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dashboard,dev]"
python -m ftm all
streamlit run app/dashboard.py
```

`ftm all` runs every stage with the defaults (40 flights, seed 42) in about 10 seconds
and writes `data/` (Parquet + `ftm.duckdb`) and `reports/`. The stages can also be run
one at a time:

```powershell
.venv\Scripts\python -m ftm simulate --flights 40 --seed 42
.venv\Scripts\python -m ftm ingest
.venv\Scripts\python -m ftm detect
.venv\Scripts\python -m ftm evaluate --min-f1 0.7
.venv\Scripts\python -m ftm report              # add --no-llm to force the template
.venv\Scripts\python -m ftm sweep               # 10 more seeds, in memory
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
```

Dashboard deep links: `http://localhost:8501/?flight=FLT-0005&t=380&truth=1` opens a
flight at a replay time with the ground-truth overlay on.

### Optional: Claude-written summaries

```powershell
copy .env.example .env      # then set ANTHROPIC_API_KEY in .env
.venv\Scripts\python -m ftm report
```

`ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`.
If you sign in with `ant` instead of using a key, also set `FTM_USE_LLM=1`.
The model is `FTM_MODEL` (default `claude-opus-5-6`, which requires 30-day data
retention on the account; under zero data retention use `claude-opus-5-5`) and the
effort level is `FTM_EFFORT` (default `low`; this is a short summarisation task).

## Results (measured, synthetic data)

These are the numbers the code produces today. They describe how well the detectors find
faults **that this simulator injects**. They say nothing about real aircraft (see
[Limitations](#limitations)).

**How the thresholds were set:** thresholds and persistence windows were tuned by
looking at flights from seed 7 only. The tables below use seed 42 (the default run) and
seeds 100-109, none of which were used for tuning.

Event-level matching: a detected event counts as a true positive when it has the same
flight and fault type as an injected fault and their windows overlap (2 s tolerance).
Latency is the median of (event start - fault start); negative values come from centred
rolling windows that react slightly before the labelled start.

### Default run: `python -m ftm all` (40 flights, seed 42, 50 injected faults)

Merged detector (what the dashboard shows):

| fault type | injected | detected events | precision | recall | F1 | median latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| battery_sag | 8 | 8 | 1.000 | 1.000 | 1.000 | 1.2 |
| motor_imbalance | 13 | 12 | 1.000 | 0.923 | 0.960 | 1.6 |
| gps_dropout | 11 | 12 | 1.000 | 0.818 | 0.900 | 3.0 |
| vibration_spike | 10 | 8 | 0.875 | 0.700 | 0.778 | 0.9 |
| altitude_oscillation | 8 | 10 | 0.800 | 1.000 | 0.889 | -2.0 |
| **all types (micro)** | 50 | 50 | 0.940 | 0.880 | 0.909 | 1.3 |

Each detector on its own (micro over all fault types, same run):

| detector | precision | recall | F1 |
|---|---:|---:|---:|
| rules | 0.940 | 0.880 | 0.909 |
| rolling robust z-score | 0.975 | 0.780 | 0.867 |
| IsolationForest | 1.000 | 0.380 | 0.551 |
| merged | 0.940 | 0.880 | 0.909 |

### Robustness: `python -m ftm sweep` (seeds 100-109, 40 flights each, 607 injected faults)

| fault type | injected | detected events | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|
| battery_sag | 119 | 123 | 1.000 | 0.983 | 0.992 |
| motor_imbalance | 119 | 114 | 1.000 | 0.908 | 0.952 |
| gps_dropout | 118 | 87 | 0.966 | 0.703 | 0.814 |
| vibration_spike | 131 | 141 | 0.865 | 0.924 | 0.894 |
| altitude_oscillation | 120 | 146 | 0.842 | 0.967 | 0.900 |
| **all types (micro)** | 607 | 611 | 0.926 | 0.898 | 0.912 |

Per-seed micro F1 ranged from 0.862 to 0.959 (mean 0.911).

**What the numbers say.**

- On this data **the engineered features plus rules do almost all the work.** Merged
  equals rules on the default run. The z-score and IsolationForest detectors still add
  value in the event record: when they agree with a rule, the event's severity rises and
  the `detectors` field tells an operator which methods saw it. But they did not add
  recall here.
- **GPS dropout recall is the weakest (0.70 over the sweep).** Shallow dropouts (a few
  satellites lost, HDOP around 1.5) look the same as the multipath nuisance events, so
  the rule threshold has to sit above both. The misses are deliberate: lowering the
  threshold to catch them makes precision fall.
- **Vibration and altitude-oscillation precision (about 0.85)** suffer from turbulence
  and thermals, which are short but can be strong. Persistence filters (an event must
  last 2 s / 10 s) remove most of them.
- The simulator generated the data that the detectors were designed for, so these
  scores are an upper bound. Treat them as a regression baseline, not a claim about
  field performance.

CI runs the default pipeline and fails if any fault type's merged F1 drops below 0.70.

## AI summary: grounded by construction

`python -m ftm report` writes `reports/FLT-xxxx.md`, `reports/fleet_summary.md` and
`reports/summaries.json`.

- The model sees only the flight's health facts and the **detected** events, as JSON.
- Output is constrained with a JSON schema (`output_config.format`): `headline`,
  `findings[]` and `actions[]`, where each line has `event_ids`.
- [`validate_llm_summary`](src/ftm/summary.py) rejects any output that cites an event ID
  that was not detected, or a finding with no citation, and then falls back to the
  template. Critical events the model left out are appended by the validator.
- Any API error, refusal, `max_tokens` stop, schema failure or validation failure falls
  back to the deterministic template, and a note in the report says so.
  `fallbacks="default"` (server-side refusal fallback) is enabled on the request.
- Tests cover all of these paths with a fake client, so the suite runs offline.

## MCP server

Read-only tools over the DuckDB file, for any MCP client:

| tool | returns |
|---|---|
| `list_flights()` | every flight with duration, DQ status, health status, event counts by severity |
| `get_flight_summary(flight_id)` | health facts, the template summary (lines cite event IDs), the events |
| `query_anomalies(flight_id?, severity?, fault_type?, limit?)` | events; `severity` is a minimum |
| `explain_event(event_id, padding_s?)` | the feature that fired, its rule/critical thresholds and flight baseline, the agreeing detectors, and the downsampled telemetry window around the event |

Run `python -m ftm all` first, then:

```powershell
.venv\Scripts\python -m ftm.mcp_server        # stdio; reads FTM_DB or .\data\ftm.duckdb
```

**Claude Code**

```powershell
claude mcp add --transport stdio --env FTM_DB=C:\path\to\flight-telemetry-monitor\data\ftm.duckdb flight-telemetry -- C:\path\to\flight-telemetry-monitor\.venv\Scripts\python.exe -m ftm.mcp_server
```

**Claude Desktop** (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "flight-telemetry": {
      "command": "C:\\path\\to\\flight-telemetry-monitor\\.venv\\Scripts\\python.exe",
      "args": ["-m", "ftm.mcp_server"],
      "env": { "FTM_DB": "C:\\path\\to\\flight-telemetry-monitor\\data\\ftm.duckdb" }
    }
  }
}
```

On macOS/Linux use `.venv/bin/python` and POSIX paths. Then try: "Which flights had
critical events, and what does the data around the worst one look like?"

The server uses the official `mcp` Python SDK (`MCPServer` in mcp 2.x, falling back to
`FastMCP` on 1.x). The tests call the tool functions directly and also list and call
tools on the server object. A real stdio session (spawn the server, initialise, list and
call tools with the SDK's client) was also checked by hand; that check is not in the suite.

## Decisions & trade-offs

- **Features before models.** Each fault type has a feature built to separate it from
  normal flight. Battery voltage is compared with a per-flight fit of
  V ≈ f(charge used, current), so normal load sag is explained and only *extra* sag
  stands out. Motor RPM asymmetry measures max minus median deviation from the mean, so
  the symmetric pairs that roll/pitch/yaw commands produce cancel out and one
  over-working motor does not. Vertical speed is high-pass filtered so climbs and
  descents vanish but a hunting altitude controller does not. This is why simple
  thresholds work, and why the result is explainable.
- **Three detectors, one event stream.** Rules are the primary signal. The z-score
  compares each sample with the flight's own trailing 2-minute median/MAD (with a scale
  floor so quiet channels do not explode). The IsolationForest looks at the joint
  feature vector across the fleet and attributes the fault type to the most-deviated
  feature. Severity depends on which detectors agree and how far past the critical
  threshold the peak went, so a disagreement is visible instead of hidden.
- **Persistence filters over lower thresholds.** Real faults are sustained, nuisances
  are short. Requiring 2-10 s of persistence (depending on type) improved precision more
  than any threshold change. The cost is time-to-alarm: in a live system an alarm can
  only be raised once the persistence window has passed.
- **Event-level evaluation.** Operators act on events, not samples, so matching is per
  event with overlap. A detected event with the wrong type is a false positive for the
  type it claims and earns no recall for the real one.
- **Quarantine, not reject.** Rows with out-of-range values (a 655.35 V reading, a
  -9999 m altitude) go to a `quarantine` table with a reason. The rest of the flight is
  kept. Schema-wide problems (missing column) still fail the run.
- **DuckDB + Parquet.** One file, no server, fast analytical SQL, and the same file
  serves the CLI, dashboard and MCP server (read-only connections for the readers).
- **The LLM explains, it does not detect.** All detection is deterministic and tested.
  The model only turns detected events into prose, and code checks every citation.
- **Deliberately left out.** No deep-learning detector (an autoencoder or LSTM would
  need more varied data than this simulator produces to be worth it). No Kafka (the
  replay slider shows the streaming UX without the infrastructure). No per-type
  threshold auto-tuning (it would overfit the simulator).

## Limitations

- **All data is synthetic.** The flight model is kinematic, not a physics or
  flight-controller simulation. Faults are idealised versions of real failure modes,
  injected one at a time and never overlapping. Real logs have sensor drift, firmware
  quirks, different sampling rates per sensor, and faults that cause other faults.
- The detectors were designed with knowledge of how the simulator injects faults. Real
  data would need re-tuning and labelled incidents to evaluate against.
- The z-score detector uses a trailing window, so on long faults it mostly catches the
  onset. That is fine for alerting but understates how long the fault lasted.
- The IsolationForest is fit on all airborne samples, faults included (unsupervised).
- The dashboard map uses OpenStreetMap tiles, which need internet. Everything else runs
  offline.
- The Claude summary path is covered by tests with a fake client. It has not been run
  against the live API in this repository's test suite (CI has no API key).

## Next steps

- Ingest real autopilot logs: PX4 ULog (via `pyulog`) and ArduPilot / MAVLink telemetry
  (via `pymavlink`), mapping their topics (`battery_status`, `vehicle_gps_position`,
  `sensor_combined`, `actuator_outputs`, `VIBE`) onto the same schema.
- Streaming: publish telemetry to Kafka (or Redpanda) and run the detectors over sliding
  windows, so events are raised while the aircraft is flying.
- Alerting: route critical events to Slack, PagerDuty or email, with de-duplication and
  acknowledgement.
- Labelled real incidents to measure field precision/recall, and per-airframe baselines.

## Project layout

```
src/ftm/        simulator, schema, quality, ingest, features, detect, evaluate,
                health, summary, pipeline, cli, viz, mcp_tools, mcp_server
app/            Streamlit dashboard
tests/          pytest suite (offline, no API key)
docs/img/       screenshots of the dashboard running locally
.github/        CI: ruff, pytest, pipeline + F1 gate
```

![Detector evaluation tab](docs/img/dashboard-evaluation.png)

## How this was built

This project was developed with substantial help from AI coding tools (Claude Code).
Every number in this README was produced by running the code in this repository.

## License

MIT © Mounik Prasad Javvaji
