"""ChaseLine's Streamlit entry point."""
from dataclasses import replace
import logging
import os
from pathlib import Path
import sqlite3

from dotenv import load_dotenv
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from cricket_app.design import brand, empty, page_heading
from cricket_app.domain import Chase, live_chase, overs_to_balls
from cricket_app.feed import Demo, Feed, ProviderError, Sportmonks, replay_chase
from cricket_app.history import History
from cricket_app.prediction import ARTIFACT, Predictor
from cricket_app.replay_history import replay_predictor
from cricket_app.presentation import (
    LOCAL_TIME, card, model_page, notebook_evaluation, probability,
    rate_comparison, scoreboard, situation, stats, strength, timeline,
)

ROOT = Path(__file__).resolve().parent
PAGES = ("Overview", "Live Matches", "Match Analytics", "Manual Predictor", "Model Performance", "About")

st.set_page_config(page_title="ChaseLine · T20 Cricket Intelligence", layout="wide", initial_sidebar_state="collapsed")
load_dotenv(ROOT / ".env", encoding="utf-8-sig")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
st.html(ROOT / "assets" / "styles.css")


def setting(key, default):
    if key in os.environ:
        return os.environ[key]
    try:
        return st.secrets.get(key, default)
    except StreamlitSecretNotFoundError:
        return default


@st.cache_resource(show_spinner=False)
def get_feed(demo, token):
    return Feed(Demo() if demo else Sportmonks(token))


@st.cache_resource(show_spinner=False)
def get_predictor(version):
    return Predictor.load()


@st.cache_resource(show_spinner=False)
def get_history(path):
    return History(path)


def version():
    try:
        return ARTIFACT.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def open_match(match):
    st.session_state["pending_match"] = match.id
    st.session_state["pending_page"] = "Match Analytics"
    st.rerun()


def predict(predictor, chase):
    try:
        return predictor.predict(chase), ""
    except ValueError as error:
        return None, str(error)


def match_forecast(match, predictor):
    try:
        chase = live_chase(match)
        chase.validate()
    except ValueError as error:
        return None, str(error)
    if not predictor:
        return None, "The model artifact is unavailable. See About for recovery instructions."
    return predict(predictor, chase)


def cards(matches, demo, prefix, logos, forecasts=None):
    for index in range(0, len(matches), 2):
        for col, match in zip(st.columns(2), matches[index:index + 2]):
            with col:
                forecast = forecasts.get(match.id, (None, ""))[0] if forecasts else None
                if card(match, demo, f"{prefix}-{match.id}", forecast, show_logos=logos):
                    open_match(match)


def overview(matches, results, demo, logos):
    page_heading("Follow the chase", "T20 scoreboards, fixtures and live win probabilities.")
    active = [match for match in matches if match.state == "live"]
    recent = [match for match in matches if match.state == "completed" and match.innings]
    featured = next((match for match in active if match.id in results and results[match.id][0]), None)
    featured = featured or next((match for match in active if match.format in {"T20", "IT20"}), None)
    featured = featured or next(reversed(recent), None)
    main, side = st.columns([2, 1], gap="medium")
    with main:
        st.subheader("Latest result" if featured and featured.state == "completed" else "Featured match", anchor=False)
        if featured:
            result, reason = results.get(featured.id, (None, "Live forecast paused until the feed recovers."))
            if card(featured, demo, "featured", result, show_logos=logos):
                open_match(featured)
            if not result and featured.state == "live":
                st.caption(reason)
        else:
            empty("No featured scorecard", "Scheduled matches and recent results appear below.")
    with side:
        st.subheader("Model at a glance", anchor=False)
        with st.container(border=True, key="model-brief"):
            st.markdown("**Logistic Regression**")
            metrics = notebook_evaluation()[0]["Logistic Regression"]
            stats((("Holdout accuracy", f"{metrics[0]:.2%}"), ("ROC-AUC", f"{metrics[4]:.4f}")))
            st.caption("Original notebook holdout · T20 chases")
    upcoming = [match for match in matches if match.state == "upcoming"]
    completed = [match for match in matches if match.state == "completed"]
    st.subheader("Fixtures", anchor=False)
    upcoming_tab, recent_tab, active_tab = st.tabs(
        [f"Upcoming · {len(upcoming)}", f"Recent results · {len(completed)}", f"In play · {len(active)}"]
    )
    for tab, group, prefix in ((upcoming_tab, upcoming[:6], "upcoming"),
                               (recent_tab, completed[-6:][::-1], "completed"), (active_tab, active, "live")):
        with tab:
            if group:
                cards(group, demo, prefix, logos, results)
            else:
                empty("No scorecards in this view", "The list updates as the provider publishes fixtures.")


def match_page(matches, results, demo, history, logos, feed, predictor, stale):
    page_heading("Match Analytics", "Scorecard, chase pressure and recorded win probabilities.")
    if not matches:
        empty("No scorecards available", "Return when the provider has published fixtures.")
        return
    by_id = {match.id: match for match in matches}
    if st.session_state.get("pending_match") in by_id:
        st.session_state["match_selector"] = st.session_state.pop("pending_match")
    match_id = st.selectbox("Scorecard", list(by_id), format_func=lambda key: " vs ".join(by_id[key].teams)
                            + f" · {by_id[key].series} · {by_id[key].status}", key="match_selector")
    match = by_id[match_id]
    st.subheader(" vs ".join(match.teams), anchor=False)
    result, reason = results.get(match_id, (None, "Live forecast paused until the feed recovers."))
    if result:
        scores, forecast = st.columns([1, 1], gap="medium")
        with scores:
            scoreboard(match, logos, demo)
        with forecast:
            with st.container(border=True, key="forecast-panel"):
                st.subheader("Win probability", anchor=False)
                probability(result, "analytics_probability")
        situation(result.chase)
        with st.expander("Current vs required run rate"):
            rate_comparison(result.chase, "match-rates")
    else:
        scoreboard(match, logos, demo)
    if not result and match.state == "live":
        try:
            chase = live_chase(match)
            if 0 < chase.balls < 120 and chase.needed > 0 and chase.wickets < 10:
                situation(chase)
        except ValueError:
            pass
        st.info(reason)
    elif match.state == "paused":
        st.info("Play is interrupted or the provider has not confirmed the match state.")
    if history:
        try:
            rows = history.timeline(match_id)
        except sqlite3.Error:
            st.warning("Probability history is temporarily unavailable.")
        else:
            if rows or match.state == "live":
                timeline(rows, demo, "analytics_timeline")
    if result:
        strength(result)
    eligible_replay = False
    if predictor and not demo and not stale:
        try:
            eligible_replay = replay_chase(match).balls > 60
        except ValueError:
            pass
    if eligible_replay:
        replay_key = (match.id, match.state, match.innings)
        with st.expander("Replay earlier deliveries"):
            if st.button("Load ball-by-ball replay", key=f"replay-{match.id}"):
                try:
                    historical_model = replay_predictor(predictor, match.start)
                    st.session_state["replay"] = (replay_key, [
                        dict(batting=point.batting, bowling=point.bowling, balls=point.balls,
                             runs=point.runs, wickets=point.wickets,
                             probability=historical_model.predict(point).chase_win)
                        for point in feed.replay(match)
                    ])
                except (ProviderError, ValueError) as error:
                    st.info(str(error))
            saved_key, replay = st.session_state.get("replay", (None, []))
            if saved_key == replay_key:
                timeline(replay, demo, "replay_timeline", reconstructed=True)


def manual(predictor):
    page_heading("Manual Predictor", "Evaluate a full-length T20 chase between 10.0 and 19.5 overs.")
    with st.form("manual", border=True):
        col_a, col_b = st.columns(2)
        format_name = col_a.selectbox("Match type", ["T20", "IT20", "ODI", "Test"])
        gender = col_b.selectbox("Gender", ["male", "female"], format_func=str.title)
        batting = col_a.text_input("Chasing team", "Australia", max_chars=80)
        bowling = col_b.text_input("Bowling team", "India", max_chars=80)
        first = col_a.number_input("First innings runs", min_value=0, max_value=600, value=185, step=1)
        overs = col_b.text_input("Chase overs", "15.0", max_chars=8)
        runs = col_a.number_input("Chase runs", min_value=0, max_value=600, value=140, step=1)
        wickets = col_b.number_input("Wickets lost", min_value=0, max_value=10, value=3, step=1)
        submitted = st.form_submit_button("Calculate win probability", type="primary")
    if submitted:
        st.session_state.pop("manual_chase", None)
        try:
            chase = Chase(format_name, gender, batting, bowling, first, runs, wickets, overs_to_balls(overs))
            chase.validate()
            st.session_state["manual_chase"] = chase
        except ValueError as error:
            st.warning(str(error))
    if not predictor:
        st.info("The model artifact is unavailable. See About for recovery instructions.")
        return
    chase = st.session_state.get("manual_chase")
    if not chase:
        return
    result, reason = predict(predictor, chase)
    if not result:
        st.warning(reason)
        return
    with st.container(border=True, key="forecast-panel"):
        st.subheader("Predicted win probability", anchor=False)
        probability(result, "manual_probability")
        situation(result.chase)
    with st.expander("Current vs required run rate"):
        rate_comparison(result.chase, "manual-rates")
    strength(result)
    with st.expander("What-if analysis"):
        a, b, c = st.columns(3)
        extra_runs = a.slider("Change in runs", -30, 30, 0)
        extra_wickets = b.slider("Change in wickets", -4, 4, 0)
        extra_balls = c.slider("Change in legal balls", -12, 12, 0)
        alternative, reason = predict(predictor, replace(chase, runs=chase.runs + extra_runs,
                                                        wickets=chase.wickets + extra_wickets,
                                                        balls=chase.balls + extra_balls))
        if alternative:
            st.metric(f"{result.chase.batting} win probability", f"{alternative.chase_win:.1%}",
                      f"{(alternative.chase_win - result.chase_win) * 100:+.1f} pp")
        else:
            st.info(reason)


def about(predictor):
    page_heading("About ChaseLine", "Live scorecards and T20 chase forecasts.")
    st.write("ChaseLine connects live cricket scorecards to the original T20 Chase Win Prediction notebook. "
             "Each forecast uses the scoreboard, gender, match type and precomputed team history.")
    st.subheader("Source and forecast window")
    st.write("Sportmonks Cricket v2 provides live scores, fixtures and official results. "
             "The model covers standard T20 and T20I chases from 10.0 to 19.5 overs. "
             "Interruptions, revised targets, shortened matches and super overs are excluded.")
    st.subheader("Model artifact")
    if predictor:
        source = predictor.bundle.get("provenance")
        st.write(f"Loaded {predictor.bundle['model_name']} with the notebook's feature ordering.")
        if source:
            st.caption(f"Notebook pipeline rebuild · archive through {source['last_match']} · "
                       f"{source['training_rows']:,} training snapshots")
    else:
        st.write("Place the original trusted artifact at models/chase_win_model.joblib, "
                 "or run the recovery command with the Cricsheet archive.")
        st.code("python scripts/rebuild_model.py data/all_json.zip", language="bash")
    st.write("The timeline begins with the first eligible score observed while a live dashboard is open. "
             "Polling can skip intermediate scores. Provider coverage and credential setup are documented in README.md.")


def match_workspace(page, predictor):
    token = str(setting("SPORTMONKS_TOKEN", "")).strip()
    mode = str(setting("CRICKET_MODE", "live" if token else "demo")).lower()
    demo = mode == "demo"
    if mode not in {"demo", "live"} or (mode == "live" and not token):
        st.error("Set CRICKET_MODE=demo, or set CRICKET_MODE=live and supply SPORTMONKS_TOKEN.")
        st.stop()
    try:
        default_interval = min(300, max(15, int(setting("REFRESH_SECONDS", 30))))
    except (TypeError, ValueError):
        default_interval = 30
    logos = str(setting("SPORTMONKS_SHOW_LOGOS", "false")).lower() == "true"
    auto = st.session_state.get("feed_auto", not demo)
    interval = st.session_state.get("feed_interval", default_interval)
    feed = get_feed(demo, token if not demo else "")
    try:
        history = get_history(str(ROOT / str(setting("HISTORY_DB", "data/predictions.sqlite3"))))
    except (sqlite3.Error, OSError):
        history = None

    @st.fragment(run_every=interval if auto else None)
    def match_feed():
        sync_label, actions = st.columns([3, 2], vertical_alignment="center")
        with actions:
            with st.container(horizontal=True, horizontal_alignment="right"):
                refresh = st.button("Refresh scorecards", icon=":material/refresh:", key="refresh_scores")
                with st.popover("Feed settings", icon=":material/tune:"):
                    new_auto = st.toggle("Auto refresh", value=auto, key="_feed_auto")
                    new_interval = st.slider("Refresh interval in seconds", 15, 300, interval, key="_feed_interval")
        if (new_auto, new_interval) != (auto, interval):
            st.session_state["feed_auto"] = new_auto
            st.session_state["feed_interval"] = new_interval
            st.rerun()
        if feed.snapshot.synced or feed.snapshot.error:
            snapshot = feed.read(interval, force=refresh)
        else:
            with st.spinner("Loading scorecards"):
                snapshot = feed.read(interval, force=refresh)
        if snapshot.synced:
            local_sync = snapshot.synced.astimezone(LOCAL_TIME)
            source = "Demo fixtures" if demo else "Sportmonks Cricket"
            sync_label.caption(f"{source} · Last successful sync · {local_sync:%d %b %Y, %H:%M:%S} IST")
        else:
            sync_label.caption("Waiting for the first successful feed sync.")
        if demo:
            st.warning("Demo mode · All scorecards and results shown here are sample fixtures.")
        if snapshot.error:
            st.warning(f"{'Stale scorecards · ' if snapshot.synced else ''}{snapshot.error}")
        matches = snapshot.matches
        results = {}
        if not snapshot.error:
            save_history = history
            for match in matches:
                if match.state != "live":
                    continue
                result, reason = match_forecast(match, predictor)
                results[match.id] = result, reason
                if result and save_history:
                    try:
                        save_history.record(match.id, result)
                    except sqlite3.Error:
                        st.warning("Probability history could not be saved.")
                        save_history = None
        if page == "Overview":
            overview(matches, results, demo, logos)
        elif page == "Live Matches":
            page_heading("Live Matches", "Scoreboards and win probabilities for matches in progress.")
            active = [match for match in matches if match.state in {"live", "paused"}]
            if active:
                cards(active, demo, "live", logos, results)
            else:
                empty("No matches in play", "Scheduled fixtures and recent results are available in Overview.")
        else:
            match_page(matches, results, demo, history, logos, feed, predictor, bool(snapshot.error))

    match_feed()


with st.container(width=1220, key="workspace", gap="small"):
    if "pending_page" in st.session_state:
        st.session_state["page"] = st.session_state.pop("pending_page")
    brand()
    with st.container(key="navigation"):
        page = st.radio("Navigation", PAGES, horizontal=True, key="page", label_visibility="collapsed")
    predictor = get_predictor(version())
    if page == "Manual Predictor":
        manual(predictor)
    elif page == "Model Performance":
        model_page(predictor)
    elif page == "About":
        about(predictor)
    else:
        match_workspace(page, predictor)

