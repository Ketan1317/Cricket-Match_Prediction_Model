"""Reusable Streamlit scores, probability graphics and model evidence."""
from datetime import datetime
from html import escape
from pathlib import Path
import base64
import json
import re
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .domain import notation

ROOT = Path(__file__).resolve().parents[1]
GREEN = "#44dbab"
BLUE = "#789cf6"
LOCAL_TIME = ZoneInfo("Asia/Kolkata")


def start_time(raw):
    if raw:
        try:
            date = datetime.fromisoformat(raw)
            if date.tzinfo:
                return date.astimezone(LOCAL_TIME).strftime("%d %b, %H:%M IST")
        except ValueError:
            pass
    return ""


@st.cache_data
def notebook_evaluation():
    notebook = json.loads((ROOT / "T20_Chase_Win_Prediction_Evaluation2.ipynb").read_text(encoding="utf-8"))
    ordered = notebook["cells"]

    def emitted(index):
        outputs = ordered[index]["outputs"]
        streams = ["".join(output["text"]) for output in outputs if "text" in output]
        if streams:
            return "".join(streams)
        return "".join(next(output["data"]["text/plain"] for output in outputs
                            if "text/plain" in output.get("data", {})))

    names = ("Logistic Regression", "Decision Tree", "Random Forest", "KNN", "Hybrid (LR + RF + KNN)", "Hybrid (all 4)")
    comparison = {}
    cv = {}
    for name in names:
        pattern = rf"^{re.escape(name)}\s+"
        line = re.search(pattern + r"([.\d]+\s+[.\d]+\s+[.\d]+\s+[.\d]+\s+[.\d]+)", emitted(118), re.M)
        comparison[name] = [float(value) for value in line[1].split()]
        fold = re.search(pattern + r"mean = ([.\d]+)\s+std = ([.\d]+)", emitted(114), re.M)
        cv[name] = [float(fold[1]), float(fold[2])]
    matrix = list(map(int, re.findall(r"=\s*(\d+)", emitted(125).splitlines()[0])))
    figures = {}
    for index in (128, 131, 140):
        data = next(output["data"]["image/png"] for output in ordered[index]["outputs"]
                    if "image/png" in output.get("data", {}))
        figures[index] = base64.b64decode("".join(data))
    return comparison, cv, matrix, emitted(92), figures


def card(match, demo, key, forecast=None):
    state = {"live": "Demo in play" if demo else "Live", "upcoming": "Upcoming",
             "completed": "Final", "paused": "Paused"}[match.state]
    with st.container(border=True, key=f"score-card-{key.replace(':', '-')}"):
        st.caption(f"{state.upper()}  ·  {match.format}  ·  {match.series}")
        st.subheader(" vs ".join(match.teams), anchor=False)
        for innings in match.innings:
            st.write(f"**{innings.team}**  {innings.runs}/{innings.wickets}  ({notation(innings.balls)} ov)")
        display_start = start_time(match.start)
        st.caption(f"{match.status}  ·  {match.venue}" + (f"  ·  {display_start}" if display_start else ""))
        if forecast:
            probability(forecast, f"forecast-{key}", compact=True)
        return st.button("Match analytics", key=key, width="stretch")


def scoreboard(match, show_logos):
    cols = st.columns(2)
    for col, team, url in zip(cols, match.teams, match.logos):
        with col:
            with st.container(border=True):
                if url and show_logos:
                    st.image(url, width=40)
                st.markdown(f"**{escape(team)}**")
                scores = [i for i in match.innings if i.team == team]
                if scores:
                    for innings in scores:
                        st.markdown(f"### {innings.runs}/{innings.wickets}")
                        st.caption(f"{notation(innings.balls)} overs")
                else:
                    st.caption("Score pending")
    st.write(match.status)
    if match.revised_target:
        st.caption(f"Official revised target · {match.revised_target}")
    if match.scheduled_balls and match.scheduled_balls != 120:
        st.caption(f"Official revised allocation · {notation(match.scheduled_balls)} overs")


def situation(chase):
    metrics = st.columns(3)
    for col, name, value in zip(metrics, ("Target", "Current rate", "Required rate"),
                                (chase.target, f"{chase.current_rate:.2f}", f"{chase.required_rate:.2f}")):
        col.metric(name, value, border=True)
    st.write(f"**{chase.batting}** needs **{chase.needed} runs from {chase.left} balls** "
             f"with **{10 - chase.wickets} wickets** remaining.")


def probability(result, key, compact=False):
    chart = go.Figure()
    for name, value, color in ((result.chase.batting, result.chase_win, GREEN),
                               (result.chase.bowling, result.bowl_win, BLUE)):
        chart.add_bar(x=[value], y=["Win probability"], name=name, orientation="h",
                      marker_color=color, customdata=[name], hovertemplate="%{customdata} %{x:.1%}<extra></extra>")
    chart.update_layout(barmode="stack", height=38 if compact else 68,
                        margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                        yaxis=dict(visible=False, fixedrange=True), xaxis=dict(range=[0, 1], visible=False, fixedrange=True))
    st.plotly_chart(chart, key=key, config={"displayModeBar": False})
    left, right = st.columns(2)
    if compact:
        left.write(f"**{result.chase.batting}**  {result.chase_win:.1%}")
        right.write(f"**{result.chase.bowling}**  {result.bowl_win:.1%}")
    else:
        left.metric(result.chase.batting, f"{result.chase_win:.1%}")
        right.metric(result.chase.bowling, f"{result.bowl_win:.1%}")
    st.caption(f"Predicted winner · {result.winner}")


def strength(result):
    st.subheader("Team strength")
    rows = []
    for team, stats in [(result.chase.batting, result.batting_history), (result.chase.bowling, result.bowling_history)]:
        rows.append({"Team": team, "Elo": round(stats.elo), "Smoothed form": f"{stats.form:.0%}",
                     "Recent results, oldest first": " ".join("W" if win else "L" for win in stats.recent) or "Unavailable"})
    st.dataframe(rows, hide_index=True, width="stretch")
    if not result.batting_history.available or not result.bowling_history.available:
        st.info("Some team history is unavailable. The notebook defaults to 1500 Elo and 50% form for unseen teams.")
    count = len(result.head_to_head)
    if count:
        st.write(f"**Head-to-head**  ·  {result.chase.batting} won {sum(result.head_to_head)} of the "
                 f"last {count} recorded meetings. Smoothed win rate {result.head_to_head_rate:.0%}.")
    else:
        st.caption("Head-to-head history unavailable. The model uses a neutral 50% input.")


def timeline(rows, demo, key, reconstructed=False):
    st.subheader("Reconstructed chase" if reconstructed else "Win probability timeline")
    if reconstructed:
        st.caption("Reconstructed from provider deliveries using pre-match team history and the saved model.")
    else:
        st.caption("Observed demo snapshots" if demo else "Recorded feed snapshots · Markers highlight moves of at least 8 percentage points.")
    if not rows:
        st.info("A timeline appears after the first eligible score is recorded.")
        return
    chart = go.Figure()
    for field, color, invert in (("batting", GREEN, False), ("bowling", BLUE, True)):
        values = [1 - r["probability"] if invert else r["probability"] for r in rows]
        sizes = [7] + [12 if abs(b - a) >= .08 else 5 for a, b in zip(values, values[1:])]
        chart.add_scatter(x=[r["balls"] / 6 for r in rows], y=values, mode="lines+markers",
                          name=rows[-1][field], line=dict(color=color, width=2, dash="dash" if reconstructed else "solid"),
                          marker=dict(size=sizes),
                          customdata=[[notation(r["balls"]), f"{r['runs']}/{r['wickets']}"] for r in rows],
                          hovertemplate="%{customdata[0]} ov · %{customdata[1]} · %{y:.1%}")
    chart.add_hline(y=.5, line_color="#64748b", line_dash="dot")
    chart.update_layout(height=340, margin=dict(t=12, r=16, b=50, l=45),
                        xaxis_title="Overs", yaxis_title="Win probability",
                        yaxis=dict(range=[0, 1], tickformat=".0%"), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(chart, key=key)


def model_page(predictor):
    comparison, cv, matrix, split, figures = notebook_evaluation()
    st.title("Model Performance")
    st.caption("Original notebook evaluation · chronological holdout from 1 January 2025")
    names = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC")
    values = comparison["Logistic Regression"]
    for col, name, value in zip(st.columns(5), names, values):
        col.metric(name, f"{value:.2%}", border=True)
    st.write("Logistic Regression had the highest test accuracy in the notebook comparison. The selection "
             "rule uses lower log loss to break ties. Accuracy measures held-out score snapshots across matches.")
    comparison_tab, diagnostics_tab, training_tab = st.tabs(["Model comparison", "Diagnostics", "Training data"])
    with comparison_tab:
        table = pd.DataFrame.from_dict(comparison, orient="index", columns=names)
        chart = go.Figure(go.Bar(x=table["Accuracy"], y=table.index, orientation="h", marker_color=GREEN,
                                 hovertemplate="%{x:.2%}<extra></extra>"))
        chart.update_layout(xaxis=dict(range=[0, 1], tickformat=".0%"), yaxis=dict(autorange="reversed"),
                            margin=dict(t=8, b=40), height=335)
        st.plotly_chart(chart)
        st.dataframe(table.style.format("{:.2%}"), width="stretch")
    with diagnostics_tab:
        st.subheader("Confusion matrix")
        axis = ["Bowling win", "Chasing win"]
        heatmap = go.Figure(go.Heatmap(z=[matrix[:2], matrix[2:]], x=axis, y=axis, texttemplate="%{z}",
                                       colorscale="Teal", showscale=False))
        heatmap.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=315)
        heatmap.update_yaxes(autorange="reversed")
        st.plotly_chart(heatmap)
        col_a, col_b = st.columns(2)
        col_a.image(figures[128], caption="ROC curves · original notebook output")
        col_b.image(figures[131], caption="Calibration · original notebook output")
        st.image(figures[140], caption="Standardized coefficients and tree feature importance · original notebook output")
    with training_tab:
        st.text(split.strip())
        st.subheader("Grouped five-fold cross-validation")
        st.dataframe(pd.DataFrame.from_dict(cv, orient="index", columns=["Mean accuracy", "Std. dev."])
                     .style.format("{:.2%}"), width="stretch")
        st.caption("Groups are match IDs. The notebook scaled all training rows before cross-validation.")
        st.write("Training sampled completed chase overs. Mid-over scores use the same formulas, "
                 "including 19.1–19.5, and have limited representation in the evaluation.")
        provenance = predictor.bundle.get("provenance") if predictor else None
        if provenance:
            st.caption(f"Serving model rebuilt on a separate archive snapshot through {provenance['last_match']}. "
                       "The performance figures above describe the original notebook run.")

