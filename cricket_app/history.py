"""Local, concurrent-safe persistence of observed predictions."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3


class History:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                match_id TEXT NOT NULL, batting TEXT NOT NULL, bowling TEXT NOT NULL,
                balls INTEGER NOT NULL, runs INTEGER NOT NULL, wickets INTEGER NOT NULL,
                target INTEGER NOT NULL, probability REAL NOT NULL,
                recorded_at TEXT NOT NULL,
                PRIMARY KEY(match_id, batting, bowling, balls, runs, wickets, target))""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def record(self, match_id, prediction):
        chase = prediction.chase
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (match_id, chase.batting, chase.bowling, chase.balls, chase.runs,
                        chase.wickets, chase.target, prediction.chase_win,
                        datetime.now(timezone.utc).isoformat()))

    def timeline(self, match_id):
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM predictions WHERE match_id = ? ORDER BY balls, recorded_at",
                (match_id,),
            ).fetchall()
        return [dict(row) for row in rows]

