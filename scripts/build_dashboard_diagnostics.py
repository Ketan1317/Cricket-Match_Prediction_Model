"""Export interactive chart data from the existing model and archive, without fitting."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "T20_Chase_Win_Prediction_Evaluation2.ipynb"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    artifact = ROOT / "models/chase_win_model.joblib"
    artifact_bytes = artifact.read_bytes()
    bundle = joblib.load(artifact)
    with args.archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != bundle["provenance"]["archive_sha256"]:
        parser.error("Use the Cricsheet archive recorded in the model provenance.")
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    env = {"pd": pd, "np": np, "os": os, "JSON_DIR": "", "json": SimpleNamespace(load=lambda value: value),
           "TEST_START_DATE": "2025-01-01"}
    for index in (11, 12):
        exec("".join(cells[index]["source"]), env)
    match_rows, ball_rows = [], []
    with zipfile.ZipFile(args.archive) as archive:
        for filename in sorted(archive.namelist(), key=lambda value: Path(value).name):
            if not filename.endswith(".json"):
                continue
            match = json.loads(archive.read(filename))
            if match["info"]["match_type"] in {"T20", "IT20"}:
                env["open"] = lambda _: nullcontext(match)
                match_row, match_balls = env["read_match"](Path(filename).name)
                match_rows.append(match_row)
                ball_rows.extend(match_balls)
    matches = pd.DataFrame(match_rows)
    matches["date"] = pd.to_datetime(matches["date"])
    matches["year"] = matches["date"].dt.year
    env["matches"] = matches
    env["balls"] = pd.DataFrame(ball_rows, columns=["match_id", "innings", "over", "runs", "wicket", "legal_ball"])
    del ball_rows, match_balls
    for index in (26, 28, 30, 32, 34, 36, 38, 66, 68, 70, 72, 74, 75, 79, 82, 92):
        exec("".join(cells[index]["source"]), env)
    if env["FEATURES"] != list(bundle["features"]) or len(env["X_test"]) != bundle["provenance"]["testing_rows"]:
        raise ValueError("Recreated holdout does not match the model provenance.")
    scores = bundle["model"].predict_proba(bundle["scaler"].transform(env["X_test"]))[:, 1]
    actual = env["y_test"]
    roc = {}
    for name, labels, estimates in (("Chase win", actual, scores), ("Defend win", 1 - actual, 1 - scores)):
        fpr, tpr, _ = roc_curve(labels, estimates)
        roc[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": float(roc_auc_score(labels, estimates))}
    observed, predicted = calibration_curve(actual, scores, n_bins=10)
    result = {"artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(), "rows": len(actual),
              "start": env["TEST_START_DATE"], "end": str(env["test"]["date"].max().date()),
              "roc": roc, "calibration": {"predicted": predicted.tolist(), "observed": observed.tolist()},
              "coefficients": dict(zip(bundle["features"], bundle["model"].coef_[0].tolist()))}
    out = ROOT / "assets" / "model_diagnostics.json"
    out.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    print(f"Exported diagnostics for {len(actual):,} holdout snapshots.")


if __name__ == "__main__":
    main()

