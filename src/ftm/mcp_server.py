"""MCP server (stdio) exposing the telemetry database to an MCP client such as Claude.

Run:  python -m ftm.mcp_server        (reads FTM_DB, else ./data/ftm.duckdb under FTM_HOME)

Works with the official ``mcp`` Python SDK: v2 (``MCPServer``) or v1 (``FastMCP``).
All tools are read-only.
"""

from __future__ import annotations

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from ftm import mcp_tools

INSTRUCTIONS = (
    "Read-only access to SYNTHETIC UAV flight telemetry and the anomaly events detected in "
    "it. Start with list_flights, drill in with get_flight_summary or query_anomalies, and "
    "use explain_event to see the data behind one event. Always cite event IDs."
)


def build_server():
    server = _Server(name="flight-telemetry-monitor", instructions=INSTRUCTIONS)

    @server.tool()
    def list_flights() -> list[dict]:
        """List all flights with duration, data-quality status, health status and event
        counts by severity (critical / warning / info)."""
        return mcp_tools.list_flights()

    @server.tool()
    def get_flight_summary(flight_id: str) -> dict:
        """Health facts (battery, vibration, GPS, distance), a summary whose every line
        cites event IDs, and the detected events for one flight, e.g. "FLT-0003"."""
        return mcp_tools.get_flight_summary(flight_id)

    @server.tool()
    def query_anomalies(
        flight_id: str | None = None,
        severity: str | None = None,
        fault_type: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        """Detected anomaly events. Filters: flight_id; severity is a minimum
        ("info", "warning", "critical"); fault_type is one of battery_sag,
        motor_imbalance, gps_dropout, vibration_spike, altitude_oscillation."""
        return mcp_tools.query_anomalies(flight_id, severity, fault_type, limit)

    @server.tool()
    def explain_event(event_id: str, padding_s: float = 10.0) -> dict:
        """Explain one event (e.g. "FLT-0003-E01"): the feature that fired, its threshold
        and flight baseline, the detectors that agreed, and the telemetry window around
        the event (padding_s seconds either side, downsampled)."""
        return mcp_tools.explain_event(event_id, padding_s)

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
