"""Shared UI helpers: palette, chart styling, cached data loaders, places."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weatherplanner import data, stats  # noqa: E402
from weatherplanner.locations import PRESETS, Place  # noqa: E402

# Categorical slots (fixed order, validated for CVD separation on adjacent pairs).
# A series keeps its slot for its whole life; never re-assign by rank.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = [
    [0.0, "#cce3fd"], [0.2, "#9dc8f7"], [0.4, "#6aabf1"],
    [0.6, "#338ced"], [0.8, "#2370cd"], [1.0, "#0e3d7e"],
]
# Ordinal blue steps (lightest still clears 2:1 on white) for ordered bands.
ORDINAL_BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
NEUTRAL = "rgba(128,128,128,0.55)"
MAX_COMPARE = len(SERIES)
MONTH_TICKS = dict(tickformat="%b", dtick="M1", ticklabelmode="period")


# ---------------------------------------------------------------------------
# Data access (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=24)
def load_hourly(lat: float, lon: float, y0: int, y1: int) -> pd.DataFrame:
    return data.load_hourly(lat, lon, y0, y1)


@st.cache_data(show_spinner=False, max_entries=48)
def _window_flags(lat, lon, y0, y1, start_h, end_h, crit_tuple):
    w = stats.window_summary(load_hourly(lat, lon, y0, y1), start_h, end_h)
    return w, stats.event_flags(w, stats.EventCriteria(*crit_tuple))


def crit_key(crit: stats.EventCriteria) -> tuple:
    return (crit.max_rain_mm, crit.max_gust_kmh, crit.min_temp_c, crit.max_temp_c)


def event_window_flags(place: Place, y0, y1, start_h, end_h, crit: stats.EventCriteria):
    """Window summary + pass/fail flags for a venue (cached per settings)."""
    with st.spinner(f"Loading ERA5 history for {place.name}…"):
        try:
            return _window_flags(place.lat, place.lon, y0, y1, start_h, end_h, crit_key(crit))
        except Exception:  # pragma: no cover - surfaced in UI
            st.error(f"Could not download data for {place.name}. Try again in a minute.")
            st.stop()


@st.cache_data(show_spinner=False, max_entries=64)
def hourly_profile(lat, lon, y0, y1, doy, half_window, gust_limit) -> pd.DataFrame:
    return stats.hourly_profile(load_hourly(lat, lon, y0, y1),
                                stats.around(doy, half_window), gust_limit)


def load_with_progress(place: Place, y0: int, y1: int) -> pd.DataFrame:
    try:
        return load_hourly(place.lat, place.lon, y0, y1)
    except Exception:  # pragma: no cover - surfaced in UI
        st.error(f"Could not download data for {place.name}. Try again in a minute.")
        st.stop()


@st.cache_data(show_spinner=False)
def geocode(q: str) -> list[dict]:
    return data.geocode(q)


def all_places() -> list[Place]:
    return PRESETS + st.session_state.get("custom_places", [])


def place_by_label(label: str) -> Place:
    return next(p for p in all_places() if p.label == label)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def pct(x: float) -> str:
    return "–" if x is None or np.isnan(x) else f"{100 * x:.0f}%"


def style_fig(fig: go.Figure, height: int = 380, yaxis_pct: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    if yaxis_pct:
        fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    return fig
