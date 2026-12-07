"""Plotly dark-theme charts and interactive 9-node LangGraph workflow graph."""

from typing import Any

import plotly.graph_objects as go

_WORKFLOW_NODES: list[tuple[str, str, float, float]] = [
    ("validate_input", "1. Validate", 0.0, 1.0),
    ("parse_and_redact", "2. Parse & Redact", 1.2, 1.0),
    ("classify_error", "3. Classify", 2.4, 1.0),
    ("root_cause_analysis", "4. RCA (LLM)", 3.6, 1.0),
    ("retrieve_knowledge", "5. RAG Lookup", 4.8, 1.0),
    ("recommend_solutions", "6. Recommend (LLM)", 6.0, 1.0),
    ("verify", "7. Verify (LLM)", 7.2, 1.0),
    ("human_approval_gate", "8. Approval Gate", 8.4, 1.0),
    ("persist_and_report", "9. Persist", 9.6, 1.0),
]

_STATUS_COLORS = {
    "done": "#10B981",
    "running": "#3B82F6",
    "waiting_approval": "#F59E0B",
    "retried": "#8B5CF6",
    "flagged": "#F97316",
    "failed": "#EF4444",
    "pending": "#4B5563",
}


def build_workflow_graph_figure(trace: list[dict[str, Any]] | None = None) -> go.Figure:
    """Build an interactive Plotly node-link graph for the 9 LangGraph workflow nodes."""
    by_node: dict[str, dict[str, Any]] = {}
    for step in trace or []:
        by_node[str(step.get("node", ""))] = step

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for idx in range(len(_WORKFLOW_NODES) - 1):
        _, _, x0, y0 = _WORKFLOW_NODES[idx]
        _, _, x1, y1 = _WORKFLOW_NODES[idx + 1]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    # Verification retry arc (node 7 -> node 6)
    retry_x = [7.2, 6.6, 6.0]
    retry_y = [1.0, 1.45, 1.0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 2, "color": "#374151"},
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=retry_x,
            y=retry_y,
            mode="lines",
            line={"width": 1.5, "color": "#8B5CF6", "dash": "dot"},
            hoverinfo="text",
            text=["Verify retry loop (max 1)"] * 3,
            showlegend=False,
        )
    )

    node_x = []
    node_y = []
    node_colors = []
    node_labels = []
    hover_texts = []

    for node_id, label, x, y in _WORKFLOW_NODES:
        step = by_node.get(node_id)
        status = str(step.get("status", "pending")) if step else "pending"
        duration = step.get("duration_ms", 0.0) if step else 0.0
        summary = step.get("summary", "Not executed yet") if step else "Awaiting execution"
        llm_tag = "LLM" if (step and step.get("uses_llm")) else "Deterministic"

        node_x.append(x)
        node_y.append(y)
        node_colors.append(_STATUS_COLORS.get(status, "#4B5563"))
        node_labels.append(label)
        hover_texts.append(
            f"<b>{label}</b><br>Status: {status}<br>Mode: {llm_tag}<br>"
            f"Duration: {duration} ms<br>{summary}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_labels,
            textposition="bottom center",
            textfont={"size": 10, "color": "#E5E7EB"},
            hoverinfo="text",
            hovertext=hover_texts,
            marker={
                "size": 24,
                "color": node_colors,
                "line": {"width": 2, "color": "#0B0F17"},
            },
            showlegend=False,
        )
    )

    fig.update_layout(
        height=230,
        margin={"l": 20, "r": 20, "t": 15, "b": 45},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False, "range": [-0.7, 10.3]},
        yaxis={"visible": False, "range": [0.45, 1.6]},
    )
    return fig


def build_distribution_bar_figure(
    counts: dict[str, int],
    *,
    title: str,
    color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Build a compact horizontal bar chart for severity or category counts."""
    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items] or ["none"]
    values = [v for _, v in items] or [0]
    colors = (
        [color_map.get(lbl, "#3B82F6") for lbl in labels]
        if color_map
        else "#3B82F6"
    )

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=values,
            textposition="auto",
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": "#E5E7EB"}},
        height=250,
        margin={"l": 10, "r": 15, "t": 38, "b": 15},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": "#1F2937", "color": "#9CA3AF"},
        yaxis={"autorange": "reversed", "color": "#E5E7EB"},
    )
    return fig
