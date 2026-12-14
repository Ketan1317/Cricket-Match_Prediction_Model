"""ChaseLine's Streamlit entry point."""
from dataclasses import replace
import logging
import os
from pathlib import Path
import sqlite3

from dotenv import load_dotenv
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from cricket_app.domain import Chase, live_chase, overs_to_balls
from cricket_app.feed import Demo, Feed, ProviderError, Sportmonks, replay_chase
from cricket_app.history import History
from cricket_app.prediction import ARTIFACT, Predictor
from cricket_app.replay_history import replay_predictor
from cricket_app.presentation import LOCAL_TIME, card, model_page, notebook_evaluation, probability, scoreboard, situation, strength, timeline

ROOT = Path(__file__).resolve().parent
PAGES = ("Overview", "Live Matches", "Match Analytics", "Manual Predictor", "Model Performance", "About")

st.set_page_config(page_title="ChaseLine · T20 Cricket Analytics", page_icon=":material/sports_cricket:", layout="wide")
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


def cards(matches, demo, prefix):
    for index in range(0, len(matches), 2):
        for col, match in zip(st.columns(2), matches[index:index + 2]):
            with col:
                if card(match, demo, f"{prefix}-{match.id}"):
                    open_match(match)


def overview(matches, results, demo):
    st.title("Follow the chase")
    st.caption("T20 scoreboards, match context and win probabilities from the first ball of the eleventh over.")
    active = [match for match in matches if match.state == "live"]
    featured = next((match for match in active if match.id in results and results[match.id][0]), None)
    featured = featured or next((match for match in active if match.format in {"T20", "IT20"}), None)
    main, side = st.columns([2, 1], gap="medium")
    with main:
        st.subheader("Featured match")
        if featured:
            result, reason = results.get(featured.id, (None, "Live forecast paused until the feed recovers."))
            if card(featured, demo, "featured", result):
                open_match(featured)
            if not result:
                st.caption(reason)
        else:
            st.info("There is no T20 match in play in the current feed.")
    with side:
        with st.container(border=True):
            st.subheader("Model at a glance")
            metrics = notebook_evaluation()[0]["Logistic Regression"]
            st.metric("Holdout accuracy", f"{metrics[0]:.2%}")
            st.metric("ROC-AUC", f"{metrics[4]:.4f}")
            st.caption("Original notebook · Logistic Regression")
    for state, title in (("live", "In play"), ("upcoming", "Coming up"), ("completed", "Recent results")):
        st.subheader(title)
        group = [match for match in matches if match.state == state and match != featured]
        if group:
            cards(group[-4:][::-1] if state == "completed" else group[:4], demo, state)
        else:
            st.caption("No additional matches in this section." if state == "live" and featured else "No matches in this section.")


def match_page(matches, results, demo, history, logos, feed, predictor, stale):
    st.title("Match Analytics")
    if not matches:
        st.info("No scorecards are available for selection.")
        return
    by_id = {match.id: match for match in matches}
    if st.session_state.get("pending_match") in by_id:
        st.session_state["match_selector"] = st.session_state.pop("pending_match")
    match_id = st.selectbox("Scorecard", list(by_id), format_func=lambda key: " vs ".join(by_id[key].teams)
                            + f" · {by_id[key].series} · {by_id[key].status}", key="match_selector")
    match = by_id[match_id]
    st.subheader(" vs ".join(match.teams))
    st.caption(f"{match.series}  ·  {match.venue}  ·  {match.format}  ·  "
               f"{match.gender.title() if match.gender else 'Gender unconfirmed'}")
    scoreboard(match, logos)
    result, reason = results.get(match_id, (None, "Live forecast paused until the feed recovers."))
    if result:
        situation(result.chase)
        probability(result, "analytics_probability")
    elif match.state == "live":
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
    st.title("Manual Predictor")
    st.caption("Enter the score for a full-length T20 chase between 10.0 and 19.5 overs.")
    with st.form("manual"):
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
    situation(result.chase)
    probability(result, "manual_probability")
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
    st.title("About ChaseLine")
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


if "pending_page" in st.session_state:
    st.session_state["page"] = st.session_state.pop("pending_page")
st.markdown('<div class="brand"><span>●</span> CHASELINE <small>T20 CRICKET ANALYTICS</small></div>', unsafe_allow_html=True)
page = st.radio("Navigation", PAGES, horizontal=True, key="page", label_visibility="collapsed")
predictor = get_predictor(version())

if page == "Manual Predictor":
    manual(predictor)
elif page == "Model Performance":
    model_page(predictor)
elif page == "About":
    about(predictor)
else:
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
    preferences = st.sidebar
    preferences.header("Match feed")
    auto = preferences.toggle("Auto refresh", value=not demo)
    interval = preferences.slider("Refresh interval in seconds", 15, 300, default_interval)
    preferences.caption("Sportmonks Cricket v2" if not demo else "Fixed demo scorecards")
    logos = str(setting("SPORTMONKS_SHOW_LOGOS", "false")).lower() == "true"
    feed = get_feed(demo, token if not demo else "")
    try:
        history = get_history(str(ROOT / str(setting("HISTORY_DB", "data/predictions.sqlite3"))))
    except (sqlite3.Error, OSError):
        history = None

    @st.fragment(run_every=interval if auto else None)
    def match_feed():
        refresh_control, sync_label = st.columns([1, 3], vertical_alignment="center")
        refresh = refresh_control.button("Refresh scorecards", icon=":material/refresh:", key="refresh_scores")
        snapshot = feed.read(interval, force=refresh)
        if snapshot.synced:
            local_sync = snapshot.synced.astimezone(LOCAL_TIME)
            sync_label.caption(f"Last successful sync · {local_sync:%d %b %Y, %H:%M:%S} IST")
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
            overview(matches, results, demo)
        elif page == "Live Matches":
            st.title("Live Matches")
            active = [match for match in matches if match.state in {"live", "paused"}]
            if active:
                cards(active, demo, "live")
            else:
                st.info("No matches are currently in play in this feed.")
        else:
            match_page(matches, results, demo, history, logos, feed, predictor, bool(snapshot.error))

    match_feed()

