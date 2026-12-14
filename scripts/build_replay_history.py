"""Build the replay result index using the notebook's match cleaning cells, without fitting a model."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "T20_Chase_Win_Prediction_Evaluation2.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "models/replay_results.json")
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    env = {"pd": pd, "os": __import__("os"), "JSON_DIR": "",
           "json": SimpleNamespace(load=lambda value: value), "print": lambda *args: None}
    for number in (11, 12):
        exec("".join(cells[number]["source"]), env)
    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        for name in sorted(archive.namelist(), key=lambda path: Path(path).name):
            if not name.endswith(".json"):
                continue
            document = json.loads(archive.read(name))
            if document["info"]["match_type"] not in {"T20", "IT20"}:
                continue
            env["open"] = lambda path: nullcontext(document)
            match, deliveries = env["read_match"](Path(name).name)
            match["end_date"] = max(document["info"]["dates"])
            totals = [[0, 0, 0], [0, 0, 0]]
            for _, inning, _, runs, wickets, legal in deliveries:
                score = totals[inning - 1] if inning <= 2 else None
                if score is not None:
                    score[0] += runs
                    score[1] += wickets
                    score[2] += legal
            for inning, (runs, wickets, balls) in enumerate(totals, 1):
                match.update({f"inn{inning}_runs": runs, f"inn{inning}_wickets": wickets,
                              f"inn{inning}_balls": balls})
            rows.append(match)
    env["matches"] = pd.DataFrame(rows)
    for number in (28, 30, 32, 34, 36):
        exec("".join(cells[number]["source"]), env)
    matches = env["matches"].sort_values(["date", "match_id"])
    columns = ["date", "end_date", "batting_first", "chasing_team", "gender", "winner", "team_type"]
    result = {"archive_sha256": digest, "matches": matches[columns].to_numpy().tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    pending.replace(args.output)
    print(f"Indexed {len(matches):,} completed matches for replay.")


if __name__ == "__main__":
    main()
