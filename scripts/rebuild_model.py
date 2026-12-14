"""Run the original notebook's selected Logistic Regression pipeline."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "T20_Chase_Win_Prediction_Evaluation2.ipynb"
CELLS = (5, 7, 11, 12, 13, 26, 28, 30, 32, 34, 36, 38, 66, 68, 70,
         72, 74, 75, 79, 82, 92, 94, 105, 148, 149, 153)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="A trusted Cricsheet JSON ZIP, ideally the original snapshot")
    args = parser.parse_args()
    archive = args.archive.resolve()
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    os.environ["MPLBACKEND"] = "Agg"
    with tempfile.TemporaryDirectory() as workspace:
        previous = Path.cwd()
        os.chdir(workspace)
        try:
            os.environ["MPLCONFIGDIR"] = str(Path(workspace) / "matplotlib")
            namespace = {}
            with zipfile.ZipFile(archive) as zipped:
                members = {}
                for info in zipped.infolist():
                    name = Path(info.filename).name
                    if name.endswith(".json"):
                        match = json.loads(zipped.read(info))
                        if match["info"]["match_type"] in {"IT20", "T20"} and name not in members:
                            members[name] = info
                if not members:
                    parser.error("The archive contains no T20 or IT20 JSON files.")
                print(f"Indexed {len(members):,} T20 fixtures", flush=True)
                namespace["match_files"] = sorted(members)
                namespace["open"] = lambda path: io.BytesIO(zipped.read(members[Path(path).name]))
                for index in CELLS:
                    code = "".join(cells[index]["source"])
                    if index == 13:
                        # Keep the notebook parser, reading the files directly from the archive.
                        code = code.replace("sorted(os.listdir(JSON_DIR))", "match_files")
                    if index == 153:
                        namespace["best_model"] = namespace["lr"]
                        namespace["best_name"] = "Logistic Regression"
                    exec(compile(code, f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)
            exec("".join(cells[150]["source"]), namespace)
            bundle_path = Path("models/chase_win_model.joblib")
            bundle = namespace["joblib"].load(bundle_path)
            bundle["provenance"] = {
                "source": "Notebook pipeline rebuild", "archive_sha256": digest,
                "last_match": str(namespace["matches"]["date"].max().date()),
                "training_rows": len(namespace["train"]), "testing_rows": len(namespace["test"]),
            }
            target = ROOT / bundle_path
            target.parent.mkdir(exist_ok=True)
            pending = target.with_suffix(".tmp")
            namespace["joblib"].dump(bundle, pending, compress=3)
            pending.replace(target)
            print(f"Saved {target} with provenance {bundle['provenance']}")
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()

