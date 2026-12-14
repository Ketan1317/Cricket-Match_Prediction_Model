"""Shared chart styling and layout primitives for the dashboard."""
from html import escape

import plotly.graph_objects as go
import streamlit as st

INK = "#FAFAFA"
SECONDARY = "#A1A1AA"
GRID = "#27272A"
CARD = "#141416"
CHASE_COLOR = "#F0F0F2"
DEFEND_COLOR = "#8E9FBE"
POSITIVE = "#22C55E"
NEGATIVE = "#EF4444"

AXIS_STYLE = dict(gridcolor=GRID, zeroline=False, automargin=True,
                  tickfont=dict(color=SECONDARY, size=11), title=dict(font=dict(color=SECONDARY, size=12)))
CHART_THEME = go.layout.Template(layout=go.Layout(
    font=dict(family="Geist, system-ui, sans-serif", color=INK, size=12),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=AXIS_STYLE, yaxis=AXIS_STYLE, colorway=[CHASE_COLOR, DEFEND_COLOR],
    hoverlabel=dict(bgcolor=CARD, bordercolor=GRID, font=dict(color=INK, size=12)),
    legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=SECONDARY, size=11)),
    margin=dict(l=12, r=12, t=32, b=16),
))


def chart(figure, key, height=278, **layout):
    figure.update_layout(template=CHART_THEME, height=height, **layout)
    st.plotly_chart(figure, key=key, theme=None, width="stretch",
                    config={"displaylogo": False, "displayModeBar": False, "responsive": True})


def empty(title, detail):
    st.html(f'<div class="cl-empty"><strong>{escape(title)}</strong>'
            f'<span class="cl-meta">{escape(detail)}</span></div>')


def page_heading(title, description):
    with st.container(gap=None):
        st.title(title, anchor=False)
        st.caption(description)


def brand():
    st.html('<header class="cl-brand"><span class="cl-brand-mark" aria-hidden="true">CL</span>'
            '<span class="cl-brand-name">ChaseLine</span>'
            '<span class="cl-brand-context">T20 Cricket Intelligence</span></header>')

