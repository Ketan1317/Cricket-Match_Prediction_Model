import json
from pathlib import Path
import re

import pytest
import requests
from streamlit.testing.v1 import AppTest

from cricket_app.domain import Chase, live_chase, overs_to_balls
from cricket_app.feed import Demo, Feed, Sportmonks, normalize, replay_states, rate_limit_delay
from cricket_app.history import History
from cricket_app.prediction import ARTIFACT, FEATURES, Predictor, normalize_team, smooth_rate
from cricket_app.replay_history import INDEX, history_before, replay_cutoff, replay_predictor


def raw():
    return {
        "id": 5, "localteam_id": 2, "visitorteam_id": 3, "status": "2nd Innings", "type": "T20I",
        "localteam": {"name": "Australia", "code": "AUS"}, "visitorteam": {"name": "India", "code": "IND"},
        "league": {"name": "International Series"}, "venue": {"name": "Ground"},
        "runs": [
            {"team_id": 2, "inning": 2, "score": 133, "wickets": 4, "overs": 15.4},
            {"team_id": 3, "inning": 1, "score": 185, "wickets": 8, "overs": 20},
        ],
    }


@pytest.mark.parametrize(("value", "balls"), [(15.4, 94), (10, 60), ("19.5", 119), ("15.40", 94)])
def test_notation(value, balls):
    assert overs_to_balls(value) == balls


@pytest.mark.parametrize("value", ["15.6", "15.42", "-1", "", "NaN", None])
def test_invalid_notation(value):
    with pytest.raises(ValueError):
        overs_to_balls(value)


def test_normalization_and_features():
    match = normalize(raw())
    chase = live_chase(match)
    assert (chase.batting, chase.bowling, chase.target, chase.left) == ("Australia", "India", 186, 26)
    assert chase.current_rate == pytest.approx(133 * 6 / 94)
    assert chase.required_rate == pytest.approx(53 * 6 / 26)
    assert normalize_team(" Delhi Daredevils ", {"Delhi Daredevils": "Delhi Capitals"}) == "Delhi Capitals"
    assert smooth_rate([]) == .5
    assert smooth_rate([0] + [1] * 10) == pytest.approx(12 / 14)


def test_gender_evidence_and_revised_target_are_preserved():
    womens_fixture = raw() | {"league": {"name": "Women's T20 Series"}, "rpc_target": 152, "rpc_overs": 17}
    normalized = normalize(womens_fixture)
    assert normalized.gender == "female"
    assert (normalized.revised_target, normalized.scheduled_balls) == (152, 102)
    unknown_gender = normalize(raw() | {"type": "T20"})
    assert unknown_gender.gender is None
    with pytest.raises(ValueError, match="gender"):
        live_chase(unknown_gender).validate()


@pytest.mark.parametrize("patch", [
    {"rpc_overs": 14}, {"rpc_target": 152}, {"super_over": True}, {"note": "Rain stopped play"},
    {"status": "Finished"}, {"status": "Int."}, {"status": "1st Innings"}, {"status": "Aban."},
    {"type": "ODI"}, {"runs": []},
])
def test_unsupported_matches(patch):
    with pytest.raises(ValueError):
        live_chase(normalize(raw() | patch))


@pytest.mark.parametrize(("runs", "wickets", "balls"), [(186, 2, 90), (110, 10, 90), (-1, 2, 90),
                                                        (100, 0, 59), (100, 2, 120)])
def test_invalid_chases(runs, wickets, balls):
    with pytest.raises(ValueError):
        Chase("T20", "male", "Australia", "India", 185, runs, wickets, balls).validate()


class Response:
    def __init__(self, code, data=None, headers=None):
        self.status_code = code
        self.data = data
        self.headers = headers or {}

    def json(self):
        return self.data


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def get(self, *_args, **_kwargs):
        self.calls += 1
        item = next(self.responses)
        if isinstance(item, Exception):
            raise item
        return item


def test_failure_retries(monkeypatch):
    delays = []
    monkeypatch.setattr("cricket_app.feed.sleep", delays.append)
    session = Session([requests.Timeout(), Response(503), Response(200, {"data": []})])
    assert Sportmonks("key", session).collection("livescores") == ()
    assert session.calls == 3
    assert delays == [.4, .8]


def test_rate_limit_preserves_snapshot_and_enforces_cooldown(monkeypatch):
    seconds = 1000
    monkeypatch.setattr("cricket_app.feed.monotonic", lambda: seconds)
    response = Response(200, {"data": [raw()]})
    session = Session([response, response, Response(429, headers={"Retry-After": "90"}), response])
    feed = Feed(Sportmonks("key", session))
    first = feed.read(30)
    stale = feed.read(30, force=True)
    assert stale.matches == first.matches and stale.synced == first.synced
    assert "rate limited" in stale.error
    assert feed.read(30, force=True) == stale
    assert session.calls == 3
    seconds += 90
    assert not feed.read(30).error
    assert session.calls == 4


def test_replay_reconciles_with_scorecard():
    fixture = raw()
    fixture["runs"][0].update(score=62, wickets=0, overs=10.2)
    fixture["balls"] = [
        {"scoreboard": "S2", "id": n, "ball": f"{n // 6}.{n % 6}",
         "score": {"runs": 1, "ball": True, "is_wicket": False}}
        for n in range(1, 63)
    ]
    points = replay_states(fixture, normalize(fixture))
    assert [(point.balls, point.runs) for point in points] == [(60, 60), (61, 61)]
    fixture["balls"].pop(0)
    with pytest.raises(ValueError, match="gap"):
        replay_states(fixture, normalize(fixture))


def test_completed_replay_handles_wide_and_excludes_terminal_score():
    fixture = raw() | {"status": "Finished"}
    fixture["runs"][0].update(score=63, wickets=0, overs=10.2)
    fixture["balls"] = [
        {"scoreboard": "S2", "id": n, "ball": f"{(n - 1) // 6}.{(n - 1) % 6 + 1}",
         "score": {"runs": 1, "ball": True, "is_wicket": False}}
        for n in range(1, 63)
    ]
    fixture["balls"].insert(61, {"scoreboard": "S2", "id": 100, "ball": "10.2",
                                "score": {"runs": 1, "ball": False, "is_wicket": False}})
    fixture["balls"][61]["id"] = 0
    fixture["balls"].append(fixture["balls"].pop(40))
    match = normalize(fixture)
    with pytest.raises(ValueError, match="active"):
        live_chase(match)
    assert [(point.balls, point.runs) for point in replay_states(fixture, match)] == [
        (60, 60), (61, 61), (61, 62)
    ]


def test_replay_history_ignores_same_day_future_and_unfinished_matches():
    prior = ["2025-01-02", "2025-01-02", "India", "Australia", "male", "Australia", "international"]
    unfinished = ["2025-01-02", "2025-01-04", "Australia", "India", "male", "India", "international"]
    future = ["2025-01-03", "2025-01-03", "Australia", "New Zealand", "male", "New Zealand", "international"]
    history = history_before([prior, unfinished, future], "2025-01-03")
    assert history == history_before([prior], "2025-01-03")
    assert history["elo"][("Australia", "male")] == 1512
    assert history["past_h2h"][("Australia", "India", "male")] == [1]
    assert history["international_teams"] == {"Australia", "India"}
    assert replay_cutoff("2025-01-04T00:00:00Z") == "2025-01-03"
    with pytest.raises(ValueError, match="training period"):
        replay_cutoff("2024-12-31T18:00:00Z")


def test_feed_cache_refreshes_after_ttl(monkeypatch):
    seconds = 1000
    monkeypatch.setattr("cricket_app.feed.monotonic", lambda: seconds)
    response = Response(200, {"data": [raw()]})
    session = Session([response, response, response])
    feed = Feed(Sportmonks("key", session))
    original = feed.read(30)
    seconds += 29
    assert feed.read(30) is original and session.calls == 2
    seconds += 1
    assert feed.read(30) is not original and session.calls == 3


def test_rate_limit_delay_accepts_delta_and_http_date():
    assert rate_limit_delay("90") == 90
    assert rate_limit_delay("Wed, 21 Oct 2015 07:28:00 GMT") == 30
    assert rate_limit_delay("invalid") == 60


@pytest.fixture(scope="module")
def predictor():
    if not ARTIFACT.exists():
        pytest.skip("Run scripts/rebuild_model.py or supply the original notebook model first.")
    model = Predictor.load()
    assert model is not None
    return model


def test_replay_rejects_index_from_different_archive(tmp_path, predictor):
    index = tmp_path / "replay.json"
    index.write_text(json.dumps({"archive_sha256": "incorrect", "matches": []}))
    with pytest.raises(ValueError, match="match the model"):
        replay_predictor(predictor, "2026-12-12T09:50:00Z", index)


def test_complete_replay_index_reproduces_saved_team_history(predictor):
    if not INDEX.is_file():
        pytest.skip("Build the replay result index to audit its archive provenance.")
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    assert index["archive_sha256"] == predictor.bundle["provenance"]["archive_sha256"]
    rebuilt = history_before(index["matches"], "9999-12-31")
    for key, values in rebuilt.items():
        assert values == predictor.bundle[key]


def test_notebook_parity(predictor):
    path = next(Path.cwd().glob("*.ipynb"))
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    import pandas as pd
    namespace = dict(predictor.bundle, pd=pd, best_model=predictor.model, ELO_START=1500,
                     smooth_rate=smooth_rate, FEATURES=list(FEATURES))
    for index in (148, 149, 150):
        code = "".join(cells[index]["source"])
        if index == 148:
            code = code[code.index("def overs_to_balls"):]
        if index == 150:
            code = code[:code.index("for example in examples")]
        exec(code, namespace)
    for example in namespace["examples"][:-1]:
        fmt, batting, bowling, gender, first, overs, runs, wickets = example
        result = predictor.predict(Chase(fmt, gender, batting, bowling, first, runs, wickets, overs_to_balls(overs)))
        expected = namespace["predict_chase"](*example)
        assert f"{result.chase.batting} {result.chase_win:.1%}" in expected
        assert re.search(rf"{re.escape(result.chase.bowling)} {result.bowl_win:.1%}", expected)
        assert result.chase_win + result.bowl_win == pytest.approx(1)
    row, _, history, _, _, h2h = predictor.feature_row(Chase("T20", "male", "Unseen A", "Unseen B", 180, 119, 2, 90))
    assert list(row.columns) == list(FEATURES)
    assert row.at[0, "chase_elo"] == 1500 and h2h == .5 and not history.available


def test_history(tmp_path, predictor):
    path = tmp_path / "history.db"
    prediction = predictor.predict(live_chase(Demo().fetch()[0]))
    history = History(path)
    history.record("demo:a", prediction)
    history.record("demo:a", prediction)
    history.record("demo:b", prediction)
    assert len(History(path).timeline("demo:a")) == 1
    assert len(history.timeline("demo:b")) == 1
    assert history.timeline("demo:c") == []


def test_streamlit_pages(monkeypatch, tmp_path):
    monkeypatch.setenv("CRICKET_MODE", "demo")
    monkeypatch.setenv("HISTORY_DB", str(tmp_path / "app.db"))
    app = AppTest.from_file(Path.cwd() / "app.py", default_timeout=45).run()
    assert not app.exception
    assert app.title[0].value == "Follow the chase"
    assert "Demo mode" in app.warning[0].value
    next(button for button in app.button if button.label == "Match analytics").click().run()
    assert not app.exception
    assert app.title[0].value == "Match Analytics"
    for page in ("Live Matches", "Manual Predictor", "Model Performance", "About"):
        app.radio[0].set_value(page).run()
        assert not app.exception
        assert app.title[0].value == ("About ChaseLine" if page == "About" else page)
    app.radio[0].set_value("Manual Predictor").run()
    app.button[0].click().run()
    assert not app.exception
    if ARTIFACT.exists():
        assert any(metric.label == "Australia" for metric in app.metric)


def test_mocked_live_forecast_and_isolated_history(monkeypatch, tmp_path, predictor):
    path = tmp_path / "live-history.db"
    monkeypatch.setenv("CRICKET_MODE", "live")
    monkeypatch.setenv("SPORTMONKS_TOKEN", "test-placeholder")
    monkeypatch.setenv("HISTORY_DB", str(path))
    first = normalize(raw())
    other = normalize(raw() | {"id": 6})
    ineligible = normalize(raw() | {"id": 7, "rpc_target": 152})
    monkeypatch.setattr(Sportmonks, "fetch", lambda self: (first, other, ineligible))
    app = AppTest.from_file(Path.cwd() / "app.py", default_timeout=45).run()
    assert not app.exception and not app.warning
    assert any("Predicted winner" in entry.value for entry in app.caption)
    next(button for button in app.button if button.label == "Refresh scorecards").click().run()
    assert not app.exception
    persisted = History(path)
    assert len(persisted.timeline(first.id)) == len(persisted.timeline(other.id)) == 1
    assert persisted.timeline(ineligible.id) == []


