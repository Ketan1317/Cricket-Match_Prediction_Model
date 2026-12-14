"""Reusable scorecards, chase charts and model diagnostics."""
from datetime import datetime
from html import escape
from pathlib import Path
import hashlib
import json
import re
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .design import CHASE_COLOR, DEFEND_COLOR, GRID, NEGATIVE, POSITIVE, SECONDARY, chart, empty, page_heading
from .domain import notation
from .prediction import ARTIFACT

ROOT = Path(__file__).resolve().parents[1]
LOCAL_TIME = ZoneInfo("Asia/Kolkata")
METRICS = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC")


def start_time(raw):
    try:
        date = datetime.fromisoformat(raw)
        if date.tzinfo:
            return date.astimezone(LOCAL_TIME).strftime("%d %b, %H:%M IST")
    except (ValueError, TypeError):
        pass
    return ""


@st.cache_data
def notebook_evaluation():
    notebook = json.loads((ROOT / "T20_Chase_Win_Prediction_Evaluation2.ipynb").read_text(encoding="utf-8"))
    cells = notebook["cells"]

    def emitted(index):
        outputs = cells[index]["outputs"]
        streams = ["".join(output["text"]) for output in outputs if "text" in output]
        if streams:
            return "".join(streams)
        return "".join(next(output["data"]["text/plain"] for output in outputs
                            if "text/plain" in output.get("data", {})))

    names = ("Logistic Regression", "Decision Tree", "Random Forest", "KNN", "Hybrid (LR + RF + KNN)", "Hybrid (all 4)")
    comparison, cv = {}, {}
    for name in names:
        pattern = rf"^{re.escape(name)}\s+"
        line = re.search(pattern + r"([.\d]+\s+[.\d]+\s+[.\d]+\s+[.\d]+\s+[.\d]+)", emitted(118), re.M)
        comparison[name] = [float(value) for value in line[1].split()]
        fold = re.search(pattern + r"mean = ([.\d]+)\s+std = ([.\d]+)", emitted(114), re.M)
        cv[name] = [float(fold[1]), float(fold[2])]
    matrix = list(map(int, re.findall(r"=\s*(\d+)", emitted(125).splitlines()[0])))
    return comparison, cv, matrix, emitted(92)


@st.cache_data
def read_diagnostics(file_version, model_version):
    path = ROOT / "assets/model_diagnostics.json"
    try:
        with ARTIFACT.open("rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if digest == data["artifact_sha256"] else None
    except (OSError, ValueError, KeyError):
        return None


def diagnostics_data():
    try:
        return read_diagnostics((ROOT / "assets/model_diagnostics.json").stat().st_mtime_ns,
                                ARTIFACT.stat().st_mtime_ns)
    except FileNotFoundError:
        return None


def abbreviation(name):
    words = re.findall(r"[^\W\d_]+", name, flags=re.UNICODE)
    return ("".join(word[0] for word in words) if len(words) > 1 else name[:3]).upper()[:4]


def team_row(name, url, innings):
    code = escape(abbreviation(name))
    mark = f'<img src="{escape(url, quote=True)}" alt="">' if url else code
    if innings:
        values = "".join(f'<div class="cl-team-score">{score.runs}/{score.wickets}</div>'
                         f'<div class="cl-meta">{notation(score.balls)} ov</div>' for score in innings)
    else:
        values = '<span class="cl-meta">—</span>'
    return (f'<div class="cl-team"><span class="cl-team-mark" aria-hidden="true">{mark}</span>'
            f'<div><div class="cl-team-name">{escape(name)}</div><div class="cl-meta">{code}</div></div>'
            f'<div class="cl-team-values">{values}</div></div>')


def scorecard_content(match, demo, show_logos, full=False):
    state = {"live": "Demo in play" if demo else "Live", "upcoming": "Upcoming",
             "completed": "Final", "paused": "Paused"}[match.state]
    badge_class = "cl-badge cl-badge-live" if match.state == "live" and not demo else "cl-badge"
    start = start_time(match.start)
    detail = " · ".join(filter(None, (match.venue, start)))
    gender = (match.gender.title() if match.gender else "Gender unconfirmed") if full else ""
    series = escape(" · ".join(filter(None, (match.format, match.series, gender))))
    st.html(
        f'<div class="{"cl-match-board" if full else "cl-match-card"}">'
        f'<div class="cl-card-head"><span class="{badge_class}">{state}</span>'
        f'<span class="cl-meta">{series}</span></div>'
        + "".join(team_row(team, url if show_logos else "", [score for score in match.innings if score.team == team])
                  for team, url in zip(match.teams, match.logos))
        + f'<div class="cl-card-note"><strong>{escape(match.status)}</strong>'
          f'<div class="cl-meta">{escape(detail)}</div></div></div>'
    )


def card(match, demo, key, forecast=None, show_logos=False):
    with st.container(border=True, key=f"score-card-{key.replace(':', '-')}"):
        scorecard_content(match, demo, show_logos)
        if forecast:
            probability(forecast, f"forecast-{key}", compact=True)
        return st.button("Match analytics", key=key, icon=":material/arrow_outward:", width="stretch")


def scoreboard(match, show_logos, demo):
    with st.container(border=True, key="scoreboard-panel"):
        scorecard_content(match, demo, show_logos, full=True)
        if match.revised_target:
            st.caption(f"Official revised target · {match.revised_target}")
        if match.scheduled_balls and match.scheduled_balls != 120:
            st.caption(f"Official revised allocation · {notation(match.scheduled_balls)} overs")


def stats(items):
    st.html('<div class="cl-snapshot">' + "".join(
        f'<div><span class="cl-label">{escape(label)}</span><strong>{escape(str(value))}</strong></div>'
        for label, value in items) + '</div>')


def situation(chase):
    stats((("Target", chase.target), ("Runs needed", chase.needed), ("Balls left", chase.left),
           ("Wickets left", 10 - chase.wickets), ("Current RPO", f"{chase.current_rate:.2f}"),
           ("Required RPO", f"{chase.required_rate:.2f}")))


def rate_comparison(chase, key):
    figure = go.Figure(go.Bar(x=[chase.current_rate, chase.required_rate], y=["Current", "Required"],
                              orientation="h", marker_color=[DEFEND_COLOR, CHASE_COLOR],
                              texttemplate="%{x:.2f}", textposition="auto",
                              hovertemplate="%{y}: %{x:.2f} runs/over<extra></extra>"))
    figure.update_xaxes(title="Runs per over", rangemode="tozero")
    figure.update_yaxes(autorange="reversed", showgrid=False)
    chart(figure, key, height=169, margin=dict(t=8, b=12, l=12, r=12))


def probability(result, key, compact=False):
    sides = ((result.chase.batting, result.chase_win, CHASE_COLOR),
             (result.chase.bowling, result.bowl_win, DEFEND_COLOR))
    figure = go.Figure()
    if compact:
        st.html('<div class="cl-probabilities cl-probabilities-compact">' + "".join(
            f'<div><span class="cl-label"><span class="cl-swatch" style="background:{color}"></span>'
            f'{escape(name)}</span><strong>{value:.1%}</strong></div>' for name, value, color in sides) + '</div>')
    else:
        for col, (name, value, color) in zip(st.columns(2), sides):
            with col:
                st.html(f'<div class="cl-label"><span class="cl-swatch" style="background:{color}"></span>'
                        f'{escape(name)}</div>')
                st.metric(name, f"{value:.1%}", label_visibility="collapsed")
    for name, value, color in sides:
        figure.add_bar(x=[value], y=["Win probability"], name=name, orientation="h", width=.56,
                       marker_color=color, customdata=[name], hovertemplate="%{customdata} %{x:.1%}<extra></extra>")
    figure.update_xaxes(range=[0, 1], visible=False, fixedrange=True)
    figure.update_yaxes(visible=False, fixedrange=True)
    chart(figure, key, height=27, barmode="stack", showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
    st.caption(f"Predicted winner · {result.winner}")


def strength(result):
    st.subheader("Team strength", anchor=False)
    sides = [(result.chase.batting, result.batting_history), (result.chase.bowling, result.bowling_history)]
    elo, form, h2h = st.tabs(["Elo ratings", "Recent form", "Head-to-head"])
    with elo:
        figure = go.Figure(go.Bar(
            x=[item.elo for _, item in sides], y=[name for name, _ in sides], orientation="h",
            marker_color=[CHASE_COLOR, DEFEND_COLOR], texttemplate="%{x:.0f}", textposition="outside",
            customdata=["Historical rating" if item.available else "Default rating" for _, item in sides],
            hovertemplate="%{y} · %{x:.0f}<br>%{customdata}<extra></extra>"))
        figure.update_yaxes(autorange="reversed", showgrid=False)
        figure.update_xaxes(range=[0, max(1800, *(item.elo + 220 for _, item in sides))])
        chart(figure, "elo-compare", height=185)
        if not all(item.available for _, item in sides):
            st.caption("Teams with no recorded history use the default 1500 Elo.")
    with form:
        if any(item.recent for _, item in sides):
            figure = go.Figure()
            for name, item in sides:
                if item.recent:
                    figure.add_scatter(x=list(range(1, len(item.recent) + 1)), y=[name] * len(item.recent),
                                       mode="markers", name=name, text=["Won" if win else "Lost" for win in item.recent],
                                       marker=dict(size=12, color=[POSITIVE if win else NEGATIVE for win in item.recent],
                                                   symbol=["circle" if win else "x" for win in item.recent]),
                                       hovertemplate="%{y} · Match %{x}: %{text}<extra></extra>")
            figure.update_xaxes(dtick=1, title="Recorded matches, oldest first")
            figure.update_yaxes(showgrid=False)
            chart(figure, "form-compare", height=180, showlegend=False)
        for name, item in sides:
            st.caption(f"{name} · {item.form:.0%} smoothed win rate · {len(item.recent)} recorded results")
    with h2h:
        total = len(result.head_to_head)
        if total:
            wins = sum(result.head_to_head)
            figure = go.Figure()
            for (name, _), count, color in zip(sides, (wins, total - wins), (CHASE_COLOR, DEFEND_COLOR)):
                figure.add_bar(x=[count], y=["Wins"], orientation="h", name=name, marker_color=color,
                               hovertemplate="%{fullData.name} · %{x} wins<extra></extra>")
            figure.update_xaxes(dtick=1, range=[0, total], title=f"Last {total} recorded meetings")
            figure.update_yaxes(visible=False)
            chart(figure, "h2h-compare", height=135, barmode="stack")
        else:
            empty("No recorded meetings", "The model uses a neutral head-to-head input.")


def timeline(rows, demo, key, reconstructed=False):
    st.subheader("Reconstructed chase" if reconstructed else "Win probability timeline", anchor=False)
    if reconstructed:
        st.caption("Ball-by-ball scorecard replay with pre-match team history.")
    else:
        st.caption("Observed demo snapshots" if demo else "Recorded feed snapshots · Larger markers indicate moves of at least 8 percentage points.")
    if not rows:
        empty("Waiting for a recorded forecast", "The timeline starts with the first eligible chase snapshot.")
        return
    figure = go.Figure()
    for field, color, invert in (("batting", CHASE_COLOR, False), ("bowling", DEFEND_COLOR, True)):
        values = [1 - row["probability"] if invert else row["probability"] for row in rows]
        sizes = [6] + [10 if abs(b - a) >= .08 else 4 for a, b in zip(values, values[1:])]
        figure.add_scatter(x=[row["balls"] / 6 for row in rows], y=values, mode="lines+markers",
                           name=rows[-1][field], line=dict(color=color, width=1.7, dash="dash" if reconstructed else "solid"),
                           marker=dict(size=sizes),
                           customdata=[[notation(row["balls"]), f"{row['runs']}/{row['wickets']}"] for row in rows],
                           hovertemplate="%{customdata[0]} ov · %{customdata[1]} · %{y:.1%}")
    figure.add_hline(y=.5, line_color=GRID, line_dash="dot")
    figure.update_xaxes(title="Overs")
    figure.update_yaxes(title="Win probability", range=[0, 1], tickformat=".0%", dtick=.25)
    chart(figure, key, height=290)


def probability_curve(diagnostics, kind):
    figure = go.Figure()
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Reference",
                       line=dict(color=SECONDARY, width=1, dash="dot"), hoverinfo="skip")
    if kind == "roc":
        for (name, series), color in zip(diagnostics["roc"].items(), (CHASE_COLOR, DEFEND_COLOR)):
            figure.add_scatter(x=series["fpr"], y=series["tpr"], name=f"{name} · {series['auc']:.3f}",
                               mode="lines", line=dict(color=color, width=1.65),
                               hovertemplate="False positive %{x:.1%}<br>True positive %{y:.1%}")
        axis_titles = ("False positive rate", "True positive rate")
    else:
        series = diagnostics["calibration"]
        figure.add_scatter(x=series["predicted"], y=series["observed"], name="Chase win", mode="lines+markers",
                           line=dict(color=CHASE_COLOR, width=1.65), marker=dict(size=5),
                           hovertemplate="Predicted %{x:.1%}<br>Observed %{y:.1%}<extra></extra>")
        axis_titles = ("Predicted probability", "Observed win rate")
    figure.update_xaxes(title=axis_titles[0], range=[0, 1], tickformat=".0%", dtick=.25)
    figure.update_yaxes(title=axis_titles[1], range=[0, 1], tickformat=".0%", dtick=.25)
    chart(figure, f"performance-{kind}", height=282)


def model_page(predictor):
    comparison, cv, matrix, split = notebook_evaluation()
    page_heading("Model Performance", "T20 chase classification on the chronological holdout.")
    stats(zip(METRICS, (f"{value:.2%}" for value in comparison["Logistic Regression"])))
    st.caption("Original notebook holdout · Logistic Regression")
    comparison_tab, diagnostics_tab, training_tab = st.tabs(["Model comparison", "Diagnostics", "Training data"])
    with comparison_tab:
        table = pd.DataFrame.from_dict(comparison, orient="index", columns=METRICS)
        figure = go.Figure(go.Bar(x=table["Accuracy"], y=table.index, orientation="h",
                                  marker_color=[CHASE_COLOR] + [DEFEND_COLOR] * (len(table) - 1),
                                  hovertemplate="%{y} · %{x:.2%}<extra></extra>"))
        figure.update_xaxes(range=[0, 1], tickformat=".0%", title="Holdout accuracy")
        figure.update_yaxes(autorange="reversed", showgrid=False)
        chart(figure, "performance-accuracy", height=290)
        st.dataframe(table.style.format("{:.2%}"), width="stretch")
        st.caption("The notebook selected Logistic Regression by holdout accuracy, with log loss as the tiebreaker.")
    with diagnostics_tab:
        st.subheader("Confusion matrix", anchor=False)
        st.caption("Original notebook holdout · counts at a 50% threshold")
        labels = ["Bowling win", "Chasing win"]
        figure = go.Figure(go.Heatmap(z=[matrix[:2], matrix[2:]], x=labels, y=labels,
                                     texttemplate="%{z:,}", textfont=dict(color="#FAFAFA"),
                                     colorscale=[[0, "#18181b"], [1, "#515e74"]], showscale=False,
                                     hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z:,} snapshots<extra></extra>"))
        figure.update_xaxes(title="Predicted", showgrid=False)
        figure.update_yaxes(title="Actual", autorange="reversed", showgrid=False)
        chart(figure, "performance-confusion", height=240)
        data = diagnostics_data()
        if data:
            st.caption(f"Saved model diagnostics · {data['rows']:,} archive holdout snapshots · {data['start']} to {data['end']}")
            left, right = st.columns(2)
            with left:
                st.subheader("ROC curves", anchor=False)
                probability_curve(data, "roc")
            with right:
                st.subheader("Probability calibration", anchor=False)
                probability_curve(data, "calibration")
        else:
            empty("Interactive holdout curves unavailable", "Build diagnostics for the installed model and its recorded archive.")
        if predictor and hasattr(predictor.model, "coef_"):
            st.subheader("Feature importance", anchor=False)
            st.caption("Saved model · signed coefficients on standardized features")
            items = sorted(zip(predictor.features, predictor.model.coef_[0]), key=lambda item: abs(item[1]))
            figure = go.Figure(go.Bar(x=[value for _, value in items], y=[name.replace("_", " ").capitalize() for name, _ in items],
                                      orientation="h", marker_color=[CHASE_COLOR if value >= 0 else DEFEND_COLOR for _, value in items],
                                      hovertemplate="%{y} · %{x:+.3f}<extra></extra>"))
            figure.add_vline(x=0, line_color=SECONDARY, line_width=1)
            figure.update_yaxes(showgrid=False)
            figure.update_xaxes(title="Standardized coefficient")
            chart(figure, "performance-features", height=419)
    with training_tab:
        st.text(split.strip())
        st.subheader("Grouped five-fold cross-validation", anchor=False)
        st.dataframe(pd.DataFrame.from_dict(cv, orient="index", columns=["Mean accuracy", "Std. dev."])
                     .style.format("{:.2%}"), width="stretch")
        st.caption("Groups are match IDs. The notebook scaled all training rows before cross-validation.")
        st.write("Training sampled completed chase overs. Mid-over scores use the same formulas and have limited representation in the evaluation.")
        provenance = predictor.bundle.get("provenance") if predictor else None
        if provenance:
            st.caption(f"Saved model archive through {provenance['last_match']}. Notebook comparison metrics describe the original run.")

