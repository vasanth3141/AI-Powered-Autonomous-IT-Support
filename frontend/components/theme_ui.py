"""Visual theme presets, ambient backdrop styling, and branding helpers for the Streamlit UI."""

from pathlib import Path
from typing import Any

import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"

THEME_PRESETS: dict[str, dict[str, Any]] = {
    "Midnight Indigo": {
        "description": "Deep indigo and cyan SOC telemetry glow.",
        "accent": "#6366F1",
        "secondary": "#06B6D4",
        "dark_bg": (
            "radial-gradient(950px circle at 12% -5%, rgba(99, 102, 241, 0.22), transparent 55%), "
            "radial-gradient(850px circle at 92% 10%, rgba(6, 182, 212, 0.16), transparent 52%), "
            "radial-gradient(700px circle at 50% 100%, rgba(79, 70, 229, 0.10), transparent 60%)"
        ),
        "light_bg": (
            "radial-gradient(900px circle at 12% 0%, rgba(99, 102, 241, 0.11), transparent 55%), "
            "radial-gradient(800px circle at 90% 12%, rgba(6, 182, 212, 0.09), transparent 50%)"
        ),
    },
    "Cyber Emerald": {
        "description": "High-contrast matrix emerald and teal operational backdrop.",
        "accent": "#10B981",
        "secondary": "#0EA5E9",
        "dark_bg": (
            "radial-gradient(920px circle at 14% 0%, rgba(16, 185, 129, 0.20), transparent 55%), "
            "radial-gradient(820px circle at 88% 12%, rgba(14, 165, 233, 0.16), transparent 52%)"
        ),
        "light_bg": (
            "radial-gradient(900px circle at 14% 0%, rgba(16, 185, 129, 0.10), transparent 55%), "
            "radial-gradient(800px circle at 88% 12%, rgba(14, 165, 233, 0.08), transparent 50%)"
        ),
    },
    "Solar Amber": {
        "description": "Incident alert amber and crimson command glow.",
        "accent": "#F59E0B",
        "secondary": "#EF4444",
        "dark_bg": (
            "radial-gradient(920px circle at 10% 0%, rgba(245, 158, 11, 0.18), transparent 55%), "
            "radial-gradient(820px circle at 92% 15%, rgba(239, 68, 68, 0.15), transparent 52%)"
        ),
        "light_bg": (
            "radial-gradient(900px circle at 10% 0%, rgba(245, 158, 11, 0.10), transparent 55%), "
            "radial-gradient(800px circle at 92% 15%, rgba(239, 68, 68, 0.08), transparent 50%)"
        ),
    },
    "Clean Solid": {
        "description": "Minimal solid surface using base config colors only.",
        "accent": "#4F46E5",
        "secondary": "#64748B",
        "dark_bg": "none",
        "light_bg": "none",
    },
}


def apply_active_theme() -> str:
    """Render adaptive brand logo and apply the selected ambient theme backdrop."""
    if "ui_theme_preset" not in st.session_state:
        st.session_state.ui_theme_preset = "Midnight Indigo"

    is_light = st.context.theme.type == "light"
    logo_file = ASSETS_DIR / ("logo_light.svg" if is_light else "logo_dark.svg")
    if logo_file.is_file():
        st.logo(str(logo_file), size="large")

    preset_name = str(st.session_state.ui_theme_preset)
    preset = THEME_PRESETS.get(preset_name, THEME_PRESETS["Midnight Indigo"])
    gradient = preset["light_bg"] if is_light else preset["dark_bg"]
    grid_color = "rgba(15, 23, 42, 0.035)" if is_light else "rgba(148, 163, 184, 0.045)"

    if gradient != "none":
        st.html(
            f"""
            <style>
            .stApp {{
                background-image:
                    {gradient},
                    linear-gradient(to right, {grid_color} 1px, transparent 1px),
                    linear-gradient(to bottom, {grid_color} 1px, transparent 1px);
                background-size: 100% 100%, 44px 44px, 44px 44px;
                background-attachment: fixed;
            }}
            </style>
            """
        )
    return preset_name


def render_theme_controls(*, key_prefix: str = "sidebar", compact: bool = True) -> str:
    """Render interactive visual theme selector in sidebar or Settings page."""
    options = list(THEME_PRESETS.keys())
    current = st.session_state.get("ui_theme_preset", "Midnight Indigo")
    if current not in options:
        current = "Midnight Indigo"

    chosen = st.selectbox(
        "Visual theme backdrop",
        options=options,
        index=options.index(current),
        key=f"{key_prefix}_theme_select",
        help="Switch the ambient backdrop style. Use top-right ⋮ -> Settings to toggle Dark / Light mode.",
    )
    if chosen != st.session_state.get("ui_theme_preset"):
        st.session_state.ui_theme_preset = chosen
        st.rerun()

    if not compact:
        info = THEME_PRESETS[chosen]
        mode_label = str(st.context.theme.type or "dark").upper()
        st.caption(
            f"{info['description']} Active base mode: `{mode_label}` "
            "(toggle Light / Dark anytime in top-right **⋮ -> Settings**)."
        )
    return chosen
