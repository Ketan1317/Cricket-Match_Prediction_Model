"""Sportmonks adapter and shared stale-aware match synchronization."""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import logging
import re
from threading import Lock
from time import monotonic, sleep
from typing import Protocol
from urllib.parse import urlsplit

import requests

from .domain import Innings, Match, live_chase, overs_to_balls, standard_chase

LOG = logging.getLogger(__name__)
INCLUDES = "runs,localteam,visitorteam,league,venue"
LIVE = {"1st innings", "2nd innings", "3rd innings", "4th innings", "innings break",
        "tea break", "lunch", "dinner", *(f"stump day {n}" for n in range(1, 6))}
DONE = {"finished", "aban.", "cancl.", "cancelled", "abandoned"}
EXCEPTION = re.compile(r"\b(?:dls|d/l|duckworth|vjd|rain|shortened|revised|reduced|super over|interrupted|suspended)\b", re.I)


def label(obj, key, default=""):
    value = obj.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else default


def relation(obj, key):
    value = obj.get(key)
    return value if isinstance(value, dict) else {}


def team_name(name):
    # The historical database keys men's and women's teams by gender.
    return re.sub(r"\s+(?:Women(?:'s)?|\(Women\))$", "", name, flags=re.I).strip()


def gender_for(raw, home, away, league):
    aliases = {"male": "male", "men": "male", "female": "female", "women": "female"}
    declared = {aliases[label(row, "gender").lower()] for row in (raw, home, away, league)
                if label(row, "gender").lower() in aliases}
    context = " ".join((label(raw, "round"), label(league, "name"), label(home, "name"), label(away, "name")))
    if re.search(r"\bwomen\b|\bWBBL\b|\bWPL\b|\bWCPL\b", context, re.I):
        declared.add("female")
    if re.search(r"\bmen\b", context, re.I):
        declared.add("male")
    # Documented team codes distinguish international women's and men's sides.
    codes = [label(team, "code").upper() for team in (home, away)]
    mens_codes = set("IND ENG AUS NZ NZL SA RSA PAK SL SRL WI BAN AFG IRE SCO NED ZIM USA CAN NAM NEP UAE OMA HK UGA ITA JPN PNG KEN".split())
    format_name = label(raw, "type").upper()
    men_club = re.search(r"\b(?:IPL|PSL|BBL|SA20|ILT20|Indian Premier League|Pakistan Super League|Big Bash League)\b",
                         context, re.I)
    if not declared and (men_club or (format_name == "T20I" and all(code in mens_codes for code in codes))):
        declared.add("male")
    return next(iter(declared)) if len(declared) == 1 else None


def logo(team):
    url = label(team, "image_path")
    parsed = urlsplit(url)
    return url if parsed.scheme == "https" and parsed.hostname == "cdn.sportmonks.com" else ""


def normalize(raw):
    if type(raw.get("id")) is not int or raw["id"] <= 0:
        raise ValueError("Invalid fixture ID.")
    home, away, league, venue = (relation(raw, key) for key in ("localteam", "visitorteam", "league", "venue"))
    team_ids = raw["localteam_id"], raw["visitorteam_id"]
    teams = tuple(team_name(label(team, "name")) for team in (home, away))
    if not all(teams) or len(set(teams)) != 2 or len(set(team_ids)) != 2:
        raise ValueError("Invalid fixture teams.")
    names = dict(zip(team_ids, teams))
    status = label(raw, "status", "Status unavailable")
    status_key = status.lower()
    state = ("completed" if status_key in DONE else "live" if status_key in LIVE else
             "upcoming" if status_key in {"ns", "delayed", "postp."} else "paused")
    note = label(raw, "note")
    result = label(raw, "draw_noresult")
    if not note and state == "completed":
        winner = names.get(raw.get("winner_team_id"))
        note = f"{winner} won" if winner else result
    exception = ""
    format_name = label(raw, "type", "Unknown").upper()
    if format_name == "T20I":
        format_name = "IT20"
    dl_data = (relation(raw, "localteam_dl_data"), relation(raw, "visitorteam_dl_data"))
    official_overs = raw.get("rpc_overs")
    try:
        allocated = overs_to_balls(official_overs) if official_overs is not None else None
    except ValueError:
        allocated = None
        exception = "The official chase allocation is invalid."
    target = raw.get("rpc_target")
    adjusted = (
        (allocated is not None and allocated != 120)
        or target is not None
        or any(any(value is not None for value in row.values()) for row in dl_data)
    )
    if raw.get("super_over"):
        exception = "Super overs are outside the model's scope."
    elif adjusted or EXCEPTION.search(note):
        exception = "Interrupted, shortened and revised-target matches are outside the model's scope."
    innings = {}
    try:
        for row in raw.get("runs") or ():
            number = int(row["inning"])
            if number in innings or not 1 <= number <= 4:
                raise ValueError("Ambiguous innings sequence.")
            if type(row["score"]) is not int or type(row["wickets"]) is not int:
                raise ValueError("Invalid scoreboard values.")
            innings[number] = Innings(names[row["team_id"]], row["score"], row["wickets"],
                                       overs_to_balls(row["overs"]))
        if sorted(innings) != list(range(1, len(innings) + 1)):
            raise ValueError("Missing innings.")
    except (KeyError, TypeError, ValueError):
        innings.clear()
        exception = exception or "The provider scorecard is incomplete or invalid."
    return Match(
        f"sportmonks:{raw['id']}", teams, label(league, "name", label(raw, "round", "Series unavailable")),
        label(venue, "name", "Venue unavailable"), format_name, gender_for(raw, home, away, league),
        state, " · ".join(filter(None, (status, note))), label(raw, "starting_at"),
        tuple(innings[n] for n in sorted(innings)), exception, status_key == "2nd innings",
        (logo(home), logo(away)), target if type(target) is int and target > 0 else None, allocated,
    )


class ProviderError(Exception):
    def __init__(self, message, cooldown=0):
        super().__init__(message)
        self.cooldown = cooldown


def rate_limit_delay(header):
    if header.isascii() and header.isdigit():
        return max(30, int(header))
    try:
        retry_at = parsedate_to_datetime(header)
        return max(30, (retry_at - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return 60


class Provider(Protocol):
    def fetch(self) -> tuple[Match, ...]: ...


@dataclass(frozen=True)
class Snapshot:
    matches: tuple[Match, ...] = ()
    synced: datetime | None = None
    error: str = ""


class Sportmonks:
    base_url = "https://cricket.sportmonks.com/api/v2.0"

    def __init__(self, token, session=None):
        self.token = token
        self.session = session or requests.Session()
        self.schedule_cache = ()
        self.schedule_expiry = 0
        self.previous_live = set()

    def request(self, path, **parameters):
        params = {"api_token": self.token, "include": INCLUDES, **parameters}
        for attempt in range(3):
            code = None
            try:
                response = self.session.get(f"{self.base_url}/{path}", params=params,
                                            timeout=(3, 5), allow_redirects=False)
                code = response.status_code
                if code == 429:
                    retry = response.headers.get("Retry-After", "")
                    raise ProviderError("The feed is rate limited. Automatic retry is scheduled.",
                                        rate_limit_delay(retry))
                if code == 200:
                    body = response.json()
                    if isinstance(body, dict) and isinstance(body.get("data"), (list, dict)):
                        return body
                    raise ProviderError("The feed returned an unexpected response.")
                if 400 <= code < 500:
                    raise ProviderError("Sportmonks rejected the request. Check your token and coverage.")
            except (requests.RequestException, ValueError):
                pass
            LOG.warning("cricket_fetch_retry endpoint=%s status=%s attempt=%d", path, code, attempt + 1)
            if attempt < 2:
                sleep(.4 * 2**attempt)
        raise ProviderError("The live feed is temporarily unavailable.")

    def collection(self, path, **params):
        rows = []
        for page in range(1, 11):
            body = self.request(path, **params, page=page)
            if not isinstance(body["data"], list):
                raise ProviderError("The provider did not return a fixture list.")
            rows.extend(body["data"])
            pagination = relation(relation(body, "meta"), "pagination")
            last_page = pagination.get("total_pages", page)
            more_pages = type(last_page) is int and page < last_page
            if not relation(pagination, "links").get("next") and not more_pages:
                break
        matches = []
        for row in rows:
            try:
                matches.append(normalize(row))
            except (ValueError, KeyError, TypeError, AttributeError):
                LOG.warning("cricket_fixture_invalid")
        if rows and not matches:
            raise ProviderError("The provider returned fixtures that could not be read.")
        return tuple(matches)

    def fetch(self):
        live = self.collection("livescores")
        active = {match.id for match in live if match.state in {"live", "paused"}}
        if monotonic() >= self.schedule_expiry or self.previous_live - active:
            day = datetime.now(timezone.utc).date()
            self.schedule_cache = self.collection(
                "fixtures", **{"filter[starts_between]": f"{day - timedelta(days=3)},{day + timedelta(days=7)}"}
            )
            self.schedule_expiry = monotonic() + 300
        self.previous_live = active
        matches = {match.id: match for match in self.schedule_cache if match.state not in {"live", "paused"}}
        matches.update((match.id, match) for match in live)
        return tuple(sorted(matches.values(), key=lambda match: (match.start, match.id)))

    def deliveries(self, match_id):
        prefix, _, fixture_id = match_id.partition(":")
        if prefix != "sportmonks" or not fixture_id.isdecimal():
            raise ProviderError("The scorecard does not identify a Sportmonks fixture.")
        data = self.request(f"fixtures/{fixture_id}", include=f"{INCLUDES},balls.score")["data"]
        if not isinstance(data, dict):
            raise ProviderError("Ball-by-ball data is unavailable for this match.")
        return data


def replay_chase(match):
    if match.state == "live":
        return live_chase(match)
    if match.state == "completed" and match.status.partition(" · ")[0].lower() == "finished":
        return standard_chase(match)
    raise ValueError("Replay requires an active or finished standard T20 chase.")


def delivery_slot(value):
    label_value = str(value)
    over, _, delivery = label_value.partition(".")
    return (int(over) + 1) * 6 if delivery == "6" else overs_to_balls(label_value)


def replay_states(raw, selected):
    """Only replay delivery feeds that reconcile with the provider innings total."""
    match = normalize(raw)
    current = replay_chase(match)
    if (match.id != selected.id or match.start != selected.start or match.state != selected.state
            or current != replay_chase(selected)):
        raise ValueError("The score moved during the request. Refresh the scorecard and try again.")
    points = []
    runs = wickets = legal = 0
    seen = set()
    deliveries = [row for row in raw.get("balls") or () if str(row.get("scoreboard")).upper() == "S2"]
    # Corrected deliveries can arrive at the end of the provider list.
    for row in sorted(deliveries, key=lambda row: (delivery_slot(row["ball"]), row["id"])):
        score = row["score"]
        ball_id = row["id"]
        if ball_id in seen or type(score["ball"]) is not bool or type(score["is_wicket"]) is not bool:
            raise ValueError("The delivery feed contains ambiguous records.")
        seen.add(ball_id)
        if re.search(r"penalty|retired", label(score, "name"), re.I):
            raise ValueError("The delivery feed contains an exceptional scoring event.")
        values = [score.get(key, 0) for key in ("runs", "bye", "leg_bye", "noball", "noball_runs")]
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("The delivery feed has invalid run counts.")
        runs += sum(values)
        wickets += int(score["is_wicket"])
        if score["ball"]:
            legal += 1
            provider_ball = delivery_slot(row["ball"])
            if provider_ball != legal:
                raise ValueError("The delivery feed contains a gap or unsupported over notation.")
        if (60 <= legal <= 119 and wickets < 10 and runs < current.target
                and (runs, wickets, legal) != (current.runs, current.wickets, current.balls)):
            points.append(replace(current, balls=legal, runs=runs, wickets=wickets))
    if (runs, wickets, legal) != (current.runs, current.wickets, current.balls):
        raise ValueError("The delivery feed does not reconcile with the innings total.")
    return tuple(dict.fromkeys(points))


class Feed:
    def __init__(self, provider: Provider):
        self.provider = provider
        self.snapshot = Snapshot()
        self.lock = Lock()
        self.next_fetch = 0
        self.cooldown = 0
        self.replays = {}

    def read(self, ttl, force=False):
        with self.lock:
            now = monotonic()
            if now < self.cooldown or (now < self.next_fetch and not force):
                return self.snapshot
            try:
                self.snapshot = Snapshot(self.provider.fetch(), datetime.now(timezone.utc))
            except ProviderError as error:
                self.snapshot = Snapshot(self.snapshot.matches, self.snapshot.synced, str(error))
                self.cooldown = monotonic() + max(error.cooldown, 10)
            self.next_fetch = now + ttl
            return self.snapshot

    def replay(self, match):
        with self.lock:
            if monotonic() < self.cooldown:
                raise ProviderError("The provider is in a retry cooldown.")
            if not isinstance(self.provider, Sportmonks):
                return ()
            score = replay_chase(match)
            cached = self.replays.get(match.id)
            if cached and cached[0] == match.state and cached[1] == score and monotonic() < cached[2]:
                return cached[3]
            try:
                points = replay_states(self.provider.deliveries(match.id), match)
            except ProviderError as error:
                self.cooldown = monotonic() + max(error.cooldown, 10)
                raise
            except (TypeError, KeyError, AttributeError) as error:
                raise ValueError("The provider returned incomplete ball-by-ball data.") from error
            if len(self.replays) >= 50:
                self.replays.pop(next(iter(self.replays)))
            self.replays[match.id] = match.state, score, monotonic() + 300, points
            return points


class Demo:
    def fetch(self):
        sides = ("India", "Australia")
        return (
            Match("demo:chase", sides, "Demo International Series", "Demo Ground", "IT20", "male",
                  "live", "Second innings", innings=(Innings("India", 185, 8, 120),
                                                       Innings("Australia", 140, 3, 90)), chase_active=True),
            Match("demo:first", ("England", "Pakistan"), "Demo International Series", "Demo Ground",
                  "IT20", "male", "live", "First innings", innings=(Innings("England", 57, 2, 48),)),
            Match("demo:next", ("Sydney Sixers", "Perth Scorchers"), "Demo Club Series", "Demo Oval",
                  "T20", "female", "upcoming", "Scheduled"),
            Match("demo:result", ("Mumbai Indians", "Chennai Super Kings"), "Demo Club Series",
                  "Demo Oval", "T20", "male", "completed", "Mumbai Indians won by 11 runs",
                  innings=(Innings("Mumbai Indians", 190, 6, 120),
                           Innings("Chennai Super Kings", 179, 8, 120))),
        )


