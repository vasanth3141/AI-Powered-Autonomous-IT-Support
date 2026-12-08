"""Tests for Streamlit UI components, Plotly charts, and AppTest entrypoint rendering."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from frontend.components import charts


def test_plotly_workflow_and_distribution_figures() -> None:
    trace = [
        {"node": "validate_input", "status": "done", "uses_llm": False, "duration_ms": 1.2, "summary": "ok"},
        {"node": "verify", "status": "flagged", "uses_llm": True, "duration_ms": 12.0, "summary": "flagged"},
    ]
    fig = charts.build_workflow_graph_figure(trace)
    assert len(fig.data) == 3

    bar = charts.build_distribution_bar_figure({"critical": 2, "high": 5}, title="By Severity")
    assert len(bar.data) == 1

    wf_opt = charts.build_workflow_echarts_option(trace)
    assert wf_opt["series"][0]["type"] == "graph"
    assert len(wf_opt["series"][0]["data"]) == 9

    donut_opt = charts.build_severity_donut_option({"critical": 2, "high": 5})
    assert donut_opt["series"][0]["type"] == "pie"

    cat_opt = charts.build_category_bar_echarts_option({"http_5xx": 3, "database_connection": 2})
    assert cat_opt["series"][0]["type"] == "bar"

    gauge_opt = charts.build_confidence_gauge_option(0.84, 0.91)
    assert len(gauge_opt["series"]) == 2


def test_streamlit_entrypoint_renders_unauthenticated_gate(monkeypatch) -> None:
    frontend_dir = str(Path(__file__).resolve().parents[2] / "frontend")
    monkeypatch.syspath_prepend(frontend_dir)
    monkeypatch.setattr("frontend.components.api_client.fetch_health", lambda: {
        "status": "ok",
        "environment": "test",
        "llm_provider": "mock",
        "database": "ok",
    })
    if "components.api_client" in sys.modules:
        monkeypatch.setattr("components.api_client.fetch_health", lambda: {
            "status": "ok",
            "environment": "test",
            "llm_provider": "mock",
            "database": "ok",
        })

    app_path = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.info) >= 1
