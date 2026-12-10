"""'Compare your shortlist': weigh several candidate dates (and venues) for an event."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import (
    MAX_COMPARE, NEUTRAL, ORDINAL_BLUES, SERIES, event_window_flags, hourly_profile,
    pct, place_by_label, style_fig,
)
from weatherplanner import stats
from weatherplanner.locations import Place


@dataclass
class Option:
    date: pd.Timestamp
    place: Place
    color: str
    doy: int
    p_all: float
    lo: float
    hi: float
    p_dry: float
    p_calm: float
    p_comf: float
    bands: dict
    t10: float
    t50: float
    t90: float
    record: pd.Series          # exact date: dry (True/False) per year
    rates: pd.Series           # per-year share of days meeting all three
    label: str = ""
    rank: int = 0
    vs_best: dict | None = field(default=None)


def _venue_short(p: Place) -> str:
    return p.name.split(",")[0]


def _stable_colors(keys: list[tuple]) -> dict:
    """Each (date, venue) keeps its colour while it stays on the shortlist."""
    slots: dict = st.session_state.setdefault("shortlist_colors", {})
    for k in list(slots):
        if k not in keys:
            del slots[k]
    for k in keys:
        if k not in slots:
            used = set(slots.values())
            slots[k] = next((i for i in range(len(SERIES)) if i not in used), 0)
    return {k: SERIES[slots[k]] for k in keys}


def _build(cands: pd.DataFrame, y0, y1, start_h, end_h, crit, half_window) -> list[Option]:
    keys = [(pd.Timestamp(r.Date).date().isoformat(), r.Venue) for r in cands.itertuples()]
    colors = _stable_colors(keys)
    opts = []
    for key, r in zip(keys, cands.itertuples()):
        d = pd.Timestamp(r.Date)
        p = place_by_label(r.Venue)
        w, f = event_window_flags(p, y0, y1, start_h, end_h, crit)
        doy = stats.date_to_doy(d.month, d.day)
        near = stats.around(doy, half_window)
        fn, wn = stats.select_days(f, near), stats.select_days(w, near)
        rates = stats.yearly_rates(f["all"], doy, half_window)
        lo, hi = stats.bootstrap_interval(rates)
        ex = w[(w.index.month == d.month) & (w.index.day == d.day)]
        opts.append(Option(
            date=d, place=p, color=colors[key], doy=doy,
            p_all=float(fn["all"].mean()), lo=lo, hi=hi,
            p_dry=float(fn["dry"].mean()), p_calm=float(fn["calm"].mean()),
            p_comf=float(fn["comfortable"].mean()),
            bands=stats.rain_bands(w, near, crit.max_rain_mm),
            t10=float(wn["tmax"].quantile(0.1)), t50=float(wn["tmax"].median()),
            t90=float(wn["tmax"].quantile(0.9)),
            record=(ex["rain"] <= crit.max_rain_mm + 1e-6).groupby(ex.index.year).first(),
            rates=rates,
        ))

    multi_venue = len({o.place for o in opts}) > 1
    multi_year = len({o.date.year for o in opts}) > 1
    for o in opts:
        o.label = f"{o.date:%a} {o.date.day} {o.date:%b}"
        if multi_year:
            o.label += f" {o.date.year}"
        if multi_venue:
            o.label += f" · {_venue_short(o.place)}"

    ranked = sorted(opts, key=lambda o: -o.p_all)
    for i, o in enumerate(ranked, 1):
        o.rank = i
        if i > 1:
            o.vs_best = stats.paired_difference(ranked[0].rates, o.rates)
    return ranked


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _verdict(ranked: list[Option]) -> None:
    best, others = ranked[0], ranked[1:]
    tied = [o for o in others if o.vs_best["tied"]]
    clear = [o for o in others if not o.vs_best["tied"]]
    if not tied:
        gap = 100 * min(o.vs_best["diff"] for o in others)
        st.success(f"**{best.label} is the best bet.** It beats every other date by at least "
                   f"**{gap:.0f} points**, a gap bigger than normal year-to-year luck.")
    elif not clear:
        lo, hi = min(o.p_all for o in ranked), max(o.p_all for o in ranked)
        st.info(f"**Too close to call.** All {len(ranked)} options sit between {pct(lo)} and "
                f"{pct(hi)}, within normal year-to-year variation. Weather-wise they're a tie: "
                f"choose on venue, price or guests.")
    else:
        verb = "is" if len(clear) == 1 else "are"
        st.info(f"**{_join([best.label] + [o.label for o in tied])}** are statistically tied at the "
                f"top. {_join([o.label for o in clear])} {verb} clearly behind.")


def _card(o: Option) -> None:
    if o.rank == 1:
        badge = ":green-badge[🏆 Best bet]"
    elif o.vs_best["tied"]:
        badge = ":blue-badge[≈ Tied with best]"
    else:
        badge = f":gray-badge[{100 * o.vs_best['diff']:.0f} pts behind]"
    with st.container(border=True):
        st.markdown(
            f"<div style='height:4px;border-radius:2px;background:{o.color};margin-bottom:6px'></div>"
            f"<div style='font-weight:600'>{o.label}</div>"
            f"<div style='font-size:.8rem;opacity:.65'>{_venue_short(o.place)}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(badge)
        st.markdown(
            f"<div style='font-size:2.1rem;font-weight:700;line-height:1.05'>{pct(o.p_all)}</div>"
            f"<div style='font-size:.78rem;opacity:.65'>dry, calm &amp; comfortable"
            f"<br>likely range {pct(o.lo)}–{pct(o.hi)}</div>",
            unsafe_allow_html=True,
        )
        stat = ("<div style='flex:1;text-align:center'><div style='font-size:.72rem;opacity:.6'>{}"
                "</div><div style='font-weight:600'>{}</div></div>")
        st.markdown(
            "<div style='display:flex;gap:4px;margin:6px 0 2px;padding:6px 0;"
            "border-top:1px solid rgba(128,128,128,.2);border-bottom:1px solid rgba(128,128,128,.2)'>"
            + stat.format("Dry", pct(o.p_dry)) + stat.format("Calm", pct(o.p_calm))
            + stat.format("Temp OK", pct(o.p_comf)) + "</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Dry on this exact date in **{int(o.record.sum())} of {len(o.record)}** years")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _chart_odds(ranked: list[Option]) -> None:
    cats = ["All three ✔", "Dry", "Calm", "Comfortable"]
    fig = go.Figure()
    for o in ranked:
        fig.add_trace(go.Bar(
            x=cats, y=[o.p_all, o.p_dry, o.p_calm, o.p_comf], name=o.label,
            marker=dict(color=o.color, cornerradius=4),
            hovertemplate="%{y:.0%}",
        ))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    st.plotly_chart(style_fig(fig, height=360), width="stretch")
    st.caption("Each group is one condition. *All three* is the one that matters most. Look for "
               "which condition drags a date down.")


def _chart_rain(ranked: list[Option]) -> None:
    labels = [o.label for o in ranked]
    fig = go.Figure()
    colors = ["rgba(128,128,128,0.28)"] + ORDINAL_BLUES[1:]
    for band, color in zip(stats.RAIN_BANDS, colors):
        vals = [o.bands[band] for o in ranked]
        fig.add_trace(go.Bar(
            y=labels, x=vals, name=band, orientation="h",
            marker=dict(color=color, line=dict(color="rgba(255,255,255,0.9)", width=1)),
            text=[pct(v) if v >= 0.06 else "" for v in vals], textposition="inside",
            insidetextanchor="middle", hovertemplate=f"{band}: %{{x:.0%}}<extra>%{{y}}</extra>",
        ))
    fig.update_layout(barmode="stack", bargap=0.35, hovermode="closest")
    style_fig(fig, height=90 + 46 * len(ranked), yaxis_pct=False)
    fig.update_layout(legend_traceorder="normal")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(tickformat=".0%", range=[0, 1.02], dtick=0.2)
    st.plotly_chart(fig, width="stretch")
    st.caption("If it does rain during your hours, how much? A few spots can be managed, "
               "while a washout (5 mm+) means moving everything inside.")


def _chart_day(ranked: list[Option], y0, y1, half_window, start_h, end_h, gust_limit) -> None:
    metric = st.radio("Show", ["Chance of rain", "Temperature", f"Gusts over {gust_limit:.0f} km/h"],
                      horizontal=True, label_visibility="collapsed", key="sl_day_metric")
    col = {"Chance of rain": "p_rain", "Temperature": "temp"}.get(metric, "p_gust")
    hours = list(range(6, 24))
    fig = go.Figure()
    for o in ranked:
        prof = hourly_profile(o.place.lat, o.place.lon, y0, y1, o.doy, half_window, gust_limit)
        prof = prof.reindex(hours)
        fig.add_trace(go.Scatter(
            x=hours, y=prof[col], name=o.label, mode="lines",
            line=dict(color=o.color, width=2, shape="spline", smoothing=0.6),
            hovertemplate="%{y:.0%}" if col != "temp" else "%{y:.1f}°C",
        ))
    fig.add_vrect(x0=start_h - 0.5, x1=end_h - 0.5, fillcolor="gray", opacity=0.1, line_width=0,
                  annotation_text="your hours", annotation_position="top left")
    fig.update_xaxes(tickvals=hours[::2], ticktext=[f"{h:02d}:00" for h in hours[::2]],
                     hoverformat="d")
    if col == "temp":
        style_fig(fig, height=360, yaxis_pct=False)
        fig.update_yaxes(ticksuffix="°C")
    else:
        style_fig(fig, height=360, yaxis_pct=False)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    st.plotly_chart(fig, width="stretch")
    st.caption("Hour-by-hour odds around each date. Use it to time the ceremony or the outdoor "
               "photos: in UK summers, showers often peak mid-afternoon.")


def _chart_temp(ranked: list[Option], crit) -> None:
    fig = go.Figure()
    lo = min(min(o.t10 for o in ranked), crit.min_temp_c) - 2
    hi = max(max(o.t90 for o in ranked), crit.max_temp_c) + 2
    for edge, side in [(crit.min_temp_c, "min"), (crit.max_temp_c, "max")]:
        fig.add_vline(x=edge, line=dict(color=NEUTRAL, width=1, dash="dash"),
                      annotation_text=f"your {side} {edge:.0f}°C", annotation_position="top",
                      annotation_font=dict(size=11, color="gray"))
    fig.add_vrect(x0=crit.min_temp_c, x1=crit.max_temp_c, fillcolor="gray", opacity=0.07,
                  line_width=0, layer="below")
    for o in ranked:
        fig.add_trace(go.Scatter(
            x=[o.t10, o.t90], y=[o.label, o.label], mode="lines", showlegend=False,
            line=dict(color=o.color, width=8), hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[o.t50], y=[o.label], mode="markers", name=o.label, showlegend=False,
            marker=dict(color=o.color, size=14, line=dict(color="white", width=2)),
            customdata=[[o.t10, o.t90]],
            hovertemplate="Typical %{x:.0f}°C (most years %{customdata[0]:.0f}–%{customdata[1]:.0f}°C)"
                          "<extra>%{y}</extra>",
        ))
    style_fig(fig, height=110 + 50 * len(ranked), yaxis_pct=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(ticksuffix="°C", range=[lo, hi], showgrid=True,
                     gridcolor="rgba(128,128,128,0.12)")
    fig.update_layout(hovermode="closest", margin=dict(t=40))
    st.plotly_chart(fig, width="stretch")
    st.caption("Warmest temperature during your hours. The dot is the typical value; the bar "
               "covers 8 in 10 years.")


def _chart_season(ranked: list[Option], y0, y1, start_h, end_h, crit, half_window) -> None:
    fig = go.Figure()
    venues = list(dict.fromkeys(o.place for o in ranked))
    dashes = ["solid", "dash", "dot", "dashdot"]
    x_all = stats.doy_to_ref_date(np.arange(stats.N_DAYS))
    for i, p in enumerate(venues):
        _, f = event_window_flags(p, y0, y1, start_h, end_h, crit)
        clim = stats.climatology(f["all"], half_window)
        fig.add_trace(go.Scatter(
            x=x_all, y=clim.prob, name=_venue_short(p) if len(venues) > 1 else "All three ✔",
            line=dict(color=NEUTRAL, width=2, dash=dashes[i % len(dashes)]),
            hovertemplate="%{y:.0%}",
        ))
    for o in ranked:
        fig.add_trace(go.Scatter(
            x=stats.doy_to_ref_date(o.doy), y=[o.p_all], name=o.label, mode="markers",
            marker=dict(color=o.color, size=13, line=dict(color="white", width=2)),
            hovertemplate="%{y:.0%}",
        ))
    days = [o.doy for o in ranked]
    if max(days) - min(days) < 200:  # zoom unless the shortlist spans the year end
        lo, hi = stats.doy_to_ref_date([max(min(days) - 35, 0), min(max(days) + 35, 364)])
        fig.update_xaxes(range=[lo, hi])
    fig.update_xaxes(tickformat="%d %b", hoverformat="%d %b")
    st.plotly_chart(style_fig(fig, height=360), width="stretch")
    st.caption("Where each date sits on the seasonal curve. A date just before a dip or rise "
               "in the curve is worth nudging a week either way.")


def _chart_years(ranked: list[Option]) -> None:
    hist = pd.DataFrame({o.label: o.record for o in ranked}).T
    z = hist.astype(float).to_numpy()
    text = np.where(np.isnan(z), "", np.where(z == 1, "dry", "wet"))
    fig = go.Figure(go.Heatmap(
        z=z, x=hist.columns, y=hist.index, zmin=0, zmax=1, xgap=2, ygap=2,
        colorscale=[[0, "rgba(128,128,128,0.25)"], [1, SERIES[0]]], showscale=False,
        text=text, hovertemplate="%{y}, %{x}: %{text}<extra></extra>",
    ))
    style_fig(fig, height=80 + 40 * len(hist), yaxis_pct=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    all_wet = int((hist.fillna(True) == False).all().sum())  # noqa: E712
    all_dry = int(hist.fillna(False).all().sum())
    yrs = lambda n: f"**{n}** year" + ("" if n == 1 else "s")  # noqa: E731
    st.caption(f"Blue = dry during your hours, grey = wet. In {yrs(all_dry)} every option was "
               f"dry; in {yrs(all_wet)} none were, and no choice of date would have helped.")


def _table(ranked: list[Option]) -> None:
    df = pd.DataFrame([{
        "Rank": o.rank, "Option": o.label, "Venue": _venue_short(o.place),
        "All three ✔": o.p_all, "Likely range": f"{pct(o.lo)}–{pct(o.hi)}",
        "Dry": o.p_dry, "Calm": o.p_calm, "Comfortable": o.p_comf,
        "Washout (5 mm+)": o.bands["Washout (5 mm+)"], "Typical high °C": o.t50,
        "Dry on exact date": f"{int(o.record.sum())} of {len(o.record)} yrs",
    } for o in ranked])
    st.dataframe(df, hide_index=True, width="stretch", column_config={
        **{c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
           for c in ["All three ✔", "Dry", "Calm", "Comfortable"]},
        "Washout (5 mm+)": st.column_config.NumberColumn(format="percent"),
        "Typical high °C": st.column_config.NumberColumn(format="%.0f"),
    })


# ---------------------------------------------------------------------------
# Section
# ---------------------------------------------------------------------------

def render(ev_place: Place, ev_date: date, labels: list[str], crit, y0: int, y1: int,
           start_h: int, end_h: int, half_window: int) -> None:
    st.divider()
    st.markdown("### ⚖️ Compare your shortlist")

    if "shortlist" not in st.session_state:
        st.session_state.shortlist = pd.DataFrame({
            "Date": [ev_date + timedelta(days=7 * i) for i in range(3)],
            "Venue": [ev_place.label] * 3,
        })

    left, right = st.columns([1, 2.6], gap="large")
    with left:
        st.caption("Your dates. Add a row with **＋**, change a venue to compare places, "
                   f"or delete a row. Up to {MAX_COMPARE}.")
        edited = st.data_editor(
            st.session_state.shortlist, num_rows="dynamic", hide_index=True,
            key="shortlist_editor", width="stretch",
            column_config={
                "Date": st.column_config.DateColumn("Date", format="ddd D MMM YY", required=True),
                "Venue": st.column_config.SelectboxColumn("Venue", options=labels, required=True,
                                                          default=ev_place.label),
            },
        )
        st.caption(f"Using {start_h}:00–{end_h}:00 and your thresholds above.")
    cands = edited.dropna().drop_duplicates().head(MAX_COMPARE)

    with right:
        if len(cands) < 2:
            st.info("Add at least two dates to compare.")
            return
        ranked = _build(cands, y0, y1, start_h, end_h, crit, half_window)
        _verdict(ranked)
        per_row = len(ranked) if len(ranked) <= 4 else (3 if len(ranked) in (5, 6) else 4)
        for i in range(0, len(ranked), per_row):
            cols = st.columns(per_row)
            for col, o in zip(cols, ranked[i:i + per_row]):
                with col:
                    _card(o)

    tabs = st.tabs(["📊 Odds", "🌧️ How wet?", "🕐 Through the day", "🌡️ Temperature",
                    "📅 In the season", "🗓️ Year by year", "🔢 Table"])
    with tabs[0]:
        _chart_odds(ranked)
    with tabs[1]:
        _chart_rain(ranked)
    with tabs[2]:
        _chart_day(ranked, y0, y1, half_window, start_h, end_h, crit.max_gust_kmh)
    with tabs[3]:
        _chart_temp(ranked, crit)
    with tabs[4]:
        _chart_season(ranked, y0, y1, start_h, end_h, crit, half_window)
    with tabs[5]:
        _chart_years(ranked)
    with tabs[6]:
        _table(ranked)
