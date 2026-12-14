"""Provider-independent match and chase state."""
from dataclasses import dataclass
import re


def overs_to_balls(value: str | float | int) -> int:
    match = re.fullmatch(r"(\d{1,3})(?:\.([0-5])0*)?", str(value).strip())
    if not match:
        raise ValueError("Use cricket over notation such as 15.4, with 0–5 balls after the dot.")
    return int(match[1]) * 6 + int(match[2] or 0)


def notation(balls: int) -> str:
    return f"{balls // 6}.{balls % 6}"


@dataclass(frozen=True)
class Innings:
    team: str
    runs: int
    wickets: int
    balls: int

    def __post_init__(self):
        if not self.team or min(self.runs, self.wickets, self.balls) < 0 or self.wickets > 10:
            raise ValueError("Invalid innings score.")


@dataclass(frozen=True)
class Match:
    id: str
    teams: tuple[str, str]
    series: str
    venue: str
    format: str
    gender: str | None
    state: str
    status: str
    start: str = ""
    innings: tuple[Innings, ...] = ()
    exception: str = ""
    chase_active: bool = False
    logos: tuple[str, str] = ("", "")
    revised_target: int | None = None
    scheduled_balls: int | None = None


@dataclass(frozen=True)
class Chase:
    format: str
    gender: str
    batting: str
    bowling: str
    first_runs: int
    runs: int
    wickets: int
    balls: int

    @property
    def target(self) -> int:
        return self.first_runs + 1

    @property
    def needed(self) -> int:
        return self.target - self.runs

    @property
    def left(self) -> int:
        return 120 - self.balls

    @property
    def current_rate(self) -> float:
        return self.runs * 6 / self.balls if self.balls else 0.0

    @property
    def required_rate(self) -> float:
        return self.needed * 6 / self.left

    def validate(self):
        if self.format not in {"T20", "IT20"}:
            raise ValueError("Predictions support standard T20 and T20 International matches.")
        if self.gender not in {"male", "female"}:
            raise ValueError("Match gender is unavailable or unsupported.")
        if not self.batting.strip() or not self.bowling.strip():
            raise ValueError("Enter both team names.")
        if any(type(value) is not int for value in (self.first_runs, self.runs, self.wickets, self.balls)):
            raise ValueError("Score and delivery counts must be whole numbers.")
        if min(self.first_runs, self.runs, self.wickets) < 0 or self.wickets > 10:
            raise ValueError("Enter nonnegative scores and between 0 and 10 wickets.")
        if self.needed <= 0 or self.wickets == 10 or self.balls == 120:
            raise ValueError("The chase has ended.")
        if not 60 <= self.balls <= 119:
            raise ValueError("Predictions are available between 10.0 and 19.5 overs.")


def live_chase(match: Match) -> Chase:
    if match.state != "live":
        raise ValueError("Predictions require an active match.")
    if not match.chase_active:
        raise ValueError("Waiting for an active second innings.")
    return standard_chase(match)


def standard_chase(match: Match) -> Chase:
    if match.exception:
        raise ValueError(match.exception)
    if match.format not in {"T20", "IT20"}:
        raise ValueError("This match is outside the T20 model's supported formats.")
    if len(match.innings) != 2:
        raise ValueError("Waiting for a complete two-innings scorecard.")
    first, second = match.innings
    if first.team == second.team or {first.team, second.team} != set(match.teams):
        raise ValueError("Unable to verify which teams batted in the two innings.")
    if first.balls > 120 or (first.balls < 120 and first.wickets < 10):
        raise ValueError("The first innings does not match a standard 20-over innings.")
    return Chase(match.format, match.gender or "", second.team, first.team,
                 first.runs, second.runs, second.wickets, second.balls)

