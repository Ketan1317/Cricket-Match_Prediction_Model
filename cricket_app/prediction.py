"""Inference parity with the notebook's predict_chase cell."""
from dataclasses import dataclass, replace
import logging
from pathlib import Path

import joblib
import pandas as pd

from .domain import Chase

FEATURES = (
    "balls_bowled", "runs", "wickets", "run_rate", "target", "runs_needed",
    "required_run_rate", "rrr_minus_crr", "need_per_wicket", "gender_female",
    "is_international", "chase_elo", "bowl_elo", "chase_form", "bowl_form", "h2h",
)
ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "chase_win_model.joblib"


def normalize_team(name, aliases):
    name = name.strip()
    return aliases.get(name, name)


def smooth_rate(results):
    recent = results[-10:]
    return (sum(recent) + 2) / (len(recent) + 4)


@dataclass(frozen=True)
class TeamHistory:
    elo: float
    form: float
    recent: tuple[int, ...]
    available: bool


@dataclass(frozen=True)
class Prediction:
    chase: Chase
    chase_win: float
    batting_history: TeamHistory
    bowling_history: TeamHistory
    head_to_head: tuple[int, ...]
    head_to_head_rate: float

    @property
    def bowl_win(self) -> float:
        return 1 - self.chase_win

    @property
    def winner(self) -> str:
        return self.chase.batting if self.chase_win >= .5 else self.chase.bowling


class Predictor:
    def __init__(self, bundle):
        self.bundle = bundle
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.features = list(bundle["features"])
        if (tuple(self.features) != FEATURES
                or list(self.scaler.feature_names_in_) != self.features
                or list(self.model.classes_) != [0, 1]):
            raise ValueError("The model artifact does not match the notebook feature contract.")

    @classmethod
    def load(cls):
        try:
            return cls(joblib.load(ARTIFACT))
        except FileNotFoundError:
            return None
        except Exception as error:
            logging.getLogger(__name__).error("model_load_failed error=%s", type(error).__name__)
            return None

    def history(self, team, gender):
        key = (team, gender)
        elo = self.bundle["elo"]
        recent = tuple(self.bundle["past_results"].get(key, ())[-10:])
        return TeamHistory(elo.get(key, 1500), smooth_rate(recent), recent, key in elo)

    def feature_row(self, chase):
        chase.validate()
        aliases = self.bundle["rename_teams"]
        chase = replace(chase, batting=normalize_team(chase.batting, aliases),
                        bowling=normalize_team(chase.bowling, aliases))
        if chase.batting.casefold() == chase.bowling.casefold():
            raise ValueError("The chasing and bowling teams must be different.")
        batting = self.history(chase.batting, chase.gender)
        bowling = self.history(chase.bowling, chase.gender)
        meetings = tuple(self.bundle["past_h2h"].get((chase.batting, chase.bowling, chase.gender), ())[-10:])
        h2h = smooth_rate(meetings)
        values = dict(
            balls_bowled=chase.balls, runs=chase.runs, wickets=chase.wickets,
            run_rate=chase.current_rate, target=chase.target, runs_needed=chase.needed,
            required_run_rate=chase.required_rate, rrr_minus_crr=chase.required_rate - chase.current_rate,
            need_per_wicket=chase.needed / (10 - chase.wickets), gender_female=int(chase.gender == "female"),
            is_international=int(chase.format == "IT20" or chase.batting in self.bundle["international_teams"]),
            chase_elo=batting.elo, bowl_elo=bowling.elo, chase_form=batting.form, bowl_form=bowling.form, h2h=h2h,
        )
        return pd.DataFrame([values], columns=self.features), chase, batting, bowling, meetings, h2h

    def predict(self, chase):
        row, chase, batting, bowling, meetings, h2h = self.feature_row(chase)
        probability = float(self.model.predict_proba(self.scaler.transform(row))[0, 1])
        return Prediction(chase, probability, batting, bowling, meetings, h2h)

