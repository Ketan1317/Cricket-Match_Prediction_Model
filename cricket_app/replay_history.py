"""Rebuild the notebook's team features using only completed pre-match results."""
from datetime import datetime, timedelta, timezone
import json

from .prediction import ARTIFACT, Predictor


INDEX = ARTIFACT.with_name("replay_results.json")
TRAINING_END = "2025-01-01"  # First date excluded by the notebook's training split.


def replay_cutoff(start):
    try:
        instant = datetime.fromisoformat(start)
        if instant.utcoffset() is None:
            raise ValueError
    except (ValueError, TypeError) as error:
        raise ValueError("A timezone-aware fixture start is required for replay.") from error
    # Cricsheet dates are calendar dates. UTC−12 gives the earliest possible match date.
    cutoff = (instant.astimezone(timezone.utc) - timedelta(hours=12)).date().isoformat()
    if cutoff < TRAINING_END:
        raise ValueError("Historical replay is available after the model's training period.")
    return cutoff


def history_before(matches, cutoff):
    elo, results, head_to_head = {}, {}, {}
    international = set()
    for start, end, first, chasing, gender, winner, team_type in matches:
        if start >= cutoff or end >= cutoff:
            continue
        first_key, chase_key = (first, gender), (chasing, gender)
        first_elo, chase_elo = elo.get(first_key, 1500), elo.get(chase_key, 1500)
        first_won = int(winner == first)
        expected = 1 / (1 + 10 ** ((chase_elo - first_elo) / 400))
        change = 24 * (first_won - expected)
        elo[first_key], elo[chase_key] = first_elo + change, chase_elo - change
        results.setdefault(first_key, []).append(first_won)
        results.setdefault(chase_key, []).append(1 - first_won)
        head_to_head.setdefault((first, chasing, gender), []).append(first_won)
        head_to_head.setdefault((chasing, first, gender), []).append(1 - first_won)
        if team_type == "international":
            international.update((first, chasing))
    return {"elo": elo, "past_results": results, "past_h2h": head_to_head,
            "international_teams": international}


def replay_predictor(predictor, start, path=INDEX):
    cutoff = replay_cutoff(start)
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
        digest = predictor.bundle["provenance"]["archive_sha256"]
        if index["archive_sha256"] != digest:
            raise ValueError("The replay result index must match the model's Cricsheet archive.")
        history = history_before(index["matches"], cutoff)
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("A dated result index tied to the model archive is required for replay.") from error
    return Predictor(predictor.bundle | history)
