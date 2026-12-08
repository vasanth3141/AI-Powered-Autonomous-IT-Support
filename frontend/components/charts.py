"""Interactive Apache ECharts & Plotly graphics for the AI IT Support Command Center."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd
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
    "pending": "#64748B",
}

_SEVERITY_COLORS = {
    "critical": "#EF4444",
    "high": "#F97316",
    "medium": "#F59E0B",
    "low": "#38BDF8",
    "info": "#64748B",
}


def build_workflow_graph_figure(trace: list[dict[str, Any]] | None = None) -> go.Figure:
    """Build an interactive Plotly node-link graph for the 9 LangGraph workflow nodes."""
    import plotly.graph_objects as go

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
        node_colors.append(_STATUS_COLORS.get(status, "#64748B"))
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
    import plotly.graph_objects as go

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


def build_workflow_echarts_option(
    trace: list[dict[str, Any]] | None = None,
    *,
    preview_mode: bool = False,
) -> dict[str, Any]:
    """Build an animated Apache ECharts node-link diagram for the 9 LangGraph stages."""
    by_node = {str(step.get("node", "")): step for step in (trace or [])}

    nodes: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []

    for idx, (node_id, label, _, _) in enumerate(_WORKFLOW_NODES):
        step = by_node.get(node_id)
        if preview_mode and step is None:
            status = "done" if idx < 7 else ("waiting_approval" if idx == 7 else "done")
            duration = 12.0 if "LLM" not in label else 140.0
            summary = "Sample pipeline execution stage"
            uses_llm = "LLM" in label
        else:
            status = str(step.get("status", "pending")) if step else "pending"
            duration = float(step.get("duration_ms", 0.0)) if step else 0.0
            summary = str(step.get("summary", "Awaiting execution")) if step else "Awaiting execution"
            uses_llm = bool(step.get("uses_llm")) if step else ("LLM" in label)

        col_idx = idx % 5
        row_idx = idx // 5
        x_pos = col_idx * 220 + (110 if row_idx == 1 else 0)
        y_pos = row_idx * 140
        color = _STATUS_COLORS.get(status, "#64748B")

        nodes.append(
            {
                "name": label,
                "x": x_pos,
                "y": y_pos,
                "symbolSize": 36 if uses_llm else 30,
                "value": f"{status} ({duration:.0f} ms) - {summary}",
                "itemStyle": {
                    "color": color,
                    "borderColor": "#E2E8F0",
                    "borderWidth": 2,
                    "shadowBlur": 14,
                    "shadowColor": color,
                },
                "label": {"show": True, "position": "bottom", "fontSize": 11},
            }
        )
        if idx < len(_WORKFLOW_NODES) - 1:
            links.append(
                {
                    "source": label,
                    "target": _WORKFLOW_NODES[idx + 1][1],
                    "lineStyle": {"width": 2.2, "curveness": 0.08},
                }
            )

    links.append(
        {
            "source": "7. Verify (LLM)",
            "target": "6. Recommend (LLM)",
            "lineStyle": {
                "width": 2,
                "type": "dashed",
                "color": "#A78BFA",
                "curveness": 0.35,
            },
        }
    )

    return {
        "tooltip": {"trigger": "item", "formatter": "<b>{b}</b><br/>{c}"},
        "series": [
            {
                "type": "graph",
                "layout": "none",
                "roam": False,
                "edgeSymbol": ["circle", "arrow"],
                "edgeSymbolSize": [4, 9],
                "data": nodes,
                "links": links,
                "emphasis": {"focus": "adjacency"},
            }
        ],
    }


def build_severity_donut_option(severity_counts: dict[str, int]) -> dict[str, Any]:
    """Build an interactive ECharts donut chart for incident severity distribution."""
    total = sum(severity_counts.values())
    items = [
        {
            "name": sev.upper(),
            "value": count,
            "itemStyle": {"color": _SEVERITY_COLORS.get(sev.lower(), "#6366F1")},
        }
        for sev, count in severity_counts.items()
        if count > 0
    ]
    if not items:
        items = [{"name": "No Incidents", "value": 0, "itemStyle": {"color": "#475569"}}]

    return {
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
        "legend": {"bottom": 0, "type": "scroll"},
        "series": [
            {
                "name": "Severity",
                "type": "pie",
                "radius": ["46%", "74%"],
                "center": ["50%", "44%"],
                "avoidLabelOverlap": True,
                "itemStyle": {"borderRadius": 6},
                "label": {
                    "show": True,
                    "position": "center",
                    "formatter": f"{total}\nTotal",
                    "fontSize": 16,
                    "fontWeight": "bold",
                },
                "data": items,
            }
        ],
    }


def build_category_bar_echarts_option(category_counts: dict[str, int]) -> dict[str, Any]:
    """Build an ECharts horizontal bar chart backed by a dataframe dataset source."""
    import pandas as pd

    sorted_items = sorted(category_counts.items(), key=lambda kv: kv[1])
    df = pd.DataFrame(sorted_items or [("none", 0)], columns=["Category", "Count"])
    return {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": "3%", "right": "8%", "top": 18, "bottom": 18, "containLabel": True},
        "dataset": {"source": df},
        "xAxis": {"type": "value", "minInterval": 1},
        "yAxis": {"type": "category"},
        "series": [
            {
                "type": "bar",
                "name": "Incidents",
                "encode": {"x": "Count", "y": "Category"},
                "label": {"show": True, "position": "right"},
            }
        ],
    }


def build_confidence_gauge_option(avg_confidence: float, verified_rate: float) -> dict[str, Any]:
    """Build a side-by-side ECharts radial gauge for RCA confidence & verification rate."""
    conf_pct = round(max(0.0, min(1.0, avg_confidence)) * 100, 1)
    ver_pct = round(max(0.0, min(1.0, verified_rate)) * 100, 1)
    return {
        "tooltip": {"formatter": "{a}: {c}%"},
        "series": [
            {
                "name": "Avg Confidence",
                "type": "gauge",
                "center": ["28%", "56%"],
                "radius": "78%",
                "startAngle": 210,
                "endAngle": -30,
                "progress": {"show": True, "width": 11},
                "axisLine": {"lineStyle": {"width": 11}},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
                "pointer": {"show": False},
                "title": {"offsetCenter": [0, "58%"], "fontSize": 12},
                "detail": {"valueAnimation": True, "offsetCenter": [0, "6%"], "fontSize": 18, "formatter": "{value}%"},
                "data": [{"value": conf_pct, "name": "Avg Confidence"}],
            },
            {
                "name": "Verified Rate",
                "type": "gauge",
                "center": ["72%", "56%"],
                "radius": "78%",
                "startAngle": 210,
                "endAngle": -30,
                "progress": {"show": True, "width": 11},
                "axisLine": {"lineStyle": {"width": 11}},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
                "pointer": {"show": False},
                "title": {"offsetCenter": [0, "58%"], "fontSize": 12},
                "detail": {"valueAnimation": True, "offsetCenter": [0, "6%"], "fontSize": 18, "formatter": "{value}%"},
                "data": [{"value": ver_pct, "name": "Verified Rate"}],
            },
        ],
    }


def build_eval_radar_option(cls_metrics: dict[str, Any], rag_metrics: dict[str, Any]) -> dict[str, Any]:
    """Build an ECharts radar chart summarizing classification and RAG benchmark scores."""
    scores = [
        round(float(cls_metrics.get("accuracy", 0.0)) * 100, 1),
        round(float(cls_metrics.get("macro_f1", 0.0)) * 100, 1),
        round(float(rag_metrics.get("recall_at_k", 0.0)) * 100, 1),
        round(float(rag_metrics.get("mrr", 0.0)) * 100, 1),
        round(float(rag_metrics.get("abstention_accuracy", 0.0)) * 100, 1),
    ]
    return {
        "tooltip": {},
        "radar": {
            "indicator": [
                {"name": "Cls Accuracy", "max": 100},
                {"name": "Macro F1", "max": 100},
                {"name": "RAG Recall@k", "max": 100},
                {"name": "RAG MRR (%)", "max": 100},
                {"name": "Abstention", "max": 100},
            ]
        },
        "series": [
            {
                "name": "Benchmark Score (%)",
                "type": "radar",
                "areaStyle": {"opacity": 0.25},
                "data": [{"value": scores, "name": "Evaluation Suite"}],
            }
        ],
    }


def build_eval_per_class_echarts_option(per_class_df: pd.DataFrame) -> dict[str, Any]:
    """Build an ECharts grouped bar chart comparing Precision, Recall, and F1 per category."""
    return {
        "legend": {},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": "3%", "right": "4%", "bottom": 36, "containLabel": True},
        "dataset": {"source": per_class_df[["Category", "precision", "recall", "f1"]]},
        "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
        "yAxis": {"type": "value", "max": 1.0},
        "series": [
            {"type": "bar", "name": "Precision"},
            {"type": "bar", "name": "Recall"},
            {"type": "bar", "name": "F1"},
        ],
    }
