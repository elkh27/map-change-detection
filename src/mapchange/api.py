"""Serve the suggestions and the map, and store what reviewers decide.

This module needs only FastAPI and the standard library. The server never runs the model, so its
image stays small and it starts in a second.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

SITE_DIR = Path(os.environ.get("MAPCHANGE_SITE", "docs/map"))
DB_PATH = Path(os.environ.get("MAPCHANGE_DB", "outputs/decisions.db"))
CSV_COLUMNS = ("rank", "kind", "confidence", "length_m", "decision", "age_wrong")

Decision = Literal["accept", "reject", "unsure"]
Kind = Literal["new_street", "old_unmapped", "missing_in_map", "not_in_photo"]


class Review(BaseModel):
    decision: Decision
    age_wrong: bool = False


class DecisionStore:
    """Decisions in one SQLite file. A new decision about the same place replaces the old one."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS decisions ("
                "list TEXT, suggestion TEXT, decision TEXT NOT NULL, age_wrong INTEGER NOT NULL, "
                "decided_at TEXT NOT NULL, PRIMARY KEY (list, suggestion))"
            )

    def _connect(self) -> sqlite3.Connection:
        # One connection per call, because FastAPI runs requests in different threads.
        return sqlite3.connect(self.path, timeout=10)

    def save(self, list_id: str, suggestion: str, review: Review) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?, ?)",
                (list_id, suggestion, review.decision, int(review.age_wrong), now),
            )

    def load(self, list_id: str) -> dict[str, dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT suggestion, decision, age_wrong FROM decisions WHERE list = ?", (list_id,)
            ).fetchall()
        return {key: {"decision": value, "age_wrong": bool(wrong)} for key, value, wrong in rows}


def load_lists(folder: Path) -> dict[str, dict]:
    lists = {}
    for path in sorted(folder.glob("*.geojson")):
        lists[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return lists


def create_app(site_dir: Path = SITE_DIR, db_path: Path = DB_PATH) -> FastAPI:
    # The files are read once. A request can only name a list that was found here, so a name in a
    # URL is never used as a file path.
    lists = load_lists(site_dir / "data")
    store = DecisionStore(db_path)
    app = FastAPI(title="Map change suggestions", version="1.0")

    def get_list(list_id: str) -> dict:
        if list_id not in lists:
            raise HTTPException(404, f"no list '{list_id}'")
        return lists[list_id]

    def reviewed(list_id: str) -> list[dict]:
        """The suggestions with the newest decisions. The file itself can hold earlier ones."""
        saved = store.load(list_id)
        return [
            {**f, "properties": {**f["properties"], **saved.get(f["id"], {})}}
            for f in get_list(list_id)["features"]
        ]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "lists": len(lists)}

    @app.get("/data/lists.json")
    def all_lists() -> dict:
        result = []
        for list_id, content in lists.items():
            decisions = [f["properties"].get("decision") for f in reviewed(list_id)]
            result.append({
                **content["list"],
                "suggestions": len(decisions),
                "decided": sum(d is not None for d in decisions),
                "accepted": decisions.count("accept"),
            })  # fmt: skip
        return {"writable": True, "lists": result}

    @app.get("/data/{list_id}.geojson")
    def suggestions(
        list_id: str,
        kind: Kind | None = None,
        min_confidence: float = Query(0, ge=0, le=1),
        limit: int | None = Query(None, ge=1),
    ) -> dict:
        features = [
            f
            for f in reviewed(list_id)
            if (kind is None or f["properties"]["kind"] == kind)
            and f["properties"]["confidence"] >= min_confidence
        ]
        return {**get_list(list_id), "features": features[:limit]}

    @app.put("/data/{list_id}/decisions/{suggestion_id}")
    def decide(list_id: str, suggestion_id: str, review: Review) -> dict:
        if all(f["id"] != suggestion_id for f in get_list(list_id)["features"]):
            raise HTTPException(404, f"no suggestion '{suggestion_id}' in this list")
        store.save(list_id, suggestion_id, review)
        return {"id": suggestion_id, **review.model_dump()}

    @app.get("/data/{list_id}/decisions.csv")
    def export(list_id: str) -> Response:
        """The same columns as the review page, so the CSV can go to labels/."""
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for feature in reviewed(list_id):
            row = feature["properties"]
            if row.get("decision"):
                wrong = "yes" if row.get("age_wrong") else "no"
                writer.writerow([*(row[c] for c in CSV_COLUMNS[:-1]), wrong])
        name = f'attachment; filename="{list_id}.csv"'
        return Response(text.getvalue(), 200, {"Content-Disposition": name}, "text/csv")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(site_dir / "index.html")

    return app
