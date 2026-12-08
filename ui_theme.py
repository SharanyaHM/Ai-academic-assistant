"""Shared presentation colors for StudyGenie and its question editor."""

from html import escape

import streamlit as st


PALETTES = {
    "Light": {
        "page": "#F8FAFC", "surface": "#FFFFFF", "input": "#F1F5F9",
        "text": "#0F172A", "muted": "#475569", "border": "#CBD5E1", "control": "#64748B",
        "primary": "#1D4ED8", "hover": "#1E40AF", "link": "#1D4ED8", "focus": "#1D4ED8",
        "selected": "#DBEAFE", "accent": "#4338CA", "accent-fill": "#EEF2FF", "accent-hover": "#E0E7FF",
        "success": "#166534", "success-fill": "#DCFCE7", "warning": "#92400E", "warning-fill": "#FEF3C7",
        "danger": "#991B1B", "danger-fill": "#FEE2E2",
        "disabled": "#E2E8F0", "disabled-text": "#475569",
    },
    "Dark": {
        "page": "#0F172A", "surface": "#1E293B", "input": "#243249",
        "text": "#F1F5F9", "muted": "#CBD5E1", "border": "#475569", "control": "#94A3B8",
        "primary": "#2563EB", "hover": "#1D4ED8", "link": "#93C5FD", "focus": "#93C5FD",
        "selected": "#1E3A5F", "accent": "#C7D2FE", "accent-fill": "#30335E", "accent-hover": "#3B4074",
        "success": "#BBF7D0", "success-fill": "#14532D", "warning": "#FDE68A", "warning-fill": "#5E3810",
        "danger": "#FECACA", "danger-fill": "#641D27",
        "disabled": "#334155", "disabled-text": "#CBD5E1",
    },
}


def theme_name() -> str:
    name = st.query_params.get("theme", "").capitalize()
    return name if name in PALETTES else "Light"


def save_theme_choice() -> None:
    st.query_params["theme"] = st.session_state.studygenie_appearance.lower()


def palette_css(name: str) -> str:
    declarations = "; ".join(f"--sg-{token}: {value}" for token, value in PALETTES[name].items())
    return f":root {{ color-scheme: {name.lower()}; {declarations}; }}"


def status_chip(label: str, tone: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="sg-status-line"><span class="sg-chip sg-chip-{tone}">{escape(label)}</span>'
        f'<span>{escape(detail)}</span></div>',
        unsafe_allow_html=True,
    )
