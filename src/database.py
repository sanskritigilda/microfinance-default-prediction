"""SQLite-backed storage for borrower risk predictions."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DB_PATH


def init_db(path: str | Path | None = None) -> Path:
    """Create the prediction history table if needed and return the DB path."""
    db_path = DB_PATH if path is None else Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    borrower_id TEXT,
                    model_name TEXT,
                    default_probability REAL NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    prediction_label TEXT,
                    risk_category TEXT NOT NULL,
                    confidence TEXT,
                    inputs_json TEXT NOT NULL
                )
                """
            )
    return db_path


def save_prediction(record: dict[str, Any], path: str | Path | None = None) -> int:
    """Insert one prediction and return its row id."""
    db_path = init_db(path)
    payload = {
        "timestamp": record.get("timestamp") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "borrower_id": str(record.get("borrower_id") or ""),
        "model_name": str(record.get("model_name") or ""),
        "default_probability": float(record["probability"]),
        "predicted_class": int(record["predicted_class"]),
        "prediction_label": str(record.get("prediction_label") or ""),
        "risk_category": str(record["risk_category"]),
        "confidence": str(record.get("confidence") or ""),
        "inputs_json": json.dumps(record.get("inputs", {}), default=str),
    }
    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions
                (timestamp, borrower_id, model_name, default_probability, predicted_class,
                 prediction_label, risk_category, confidence, inputs_json)
                VALUES (:timestamp, :borrower_id, :model_name, :default_probability,
                        :predicted_class, :prediction_label, :risk_category, :confidence, :inputs_json)
                """,
                payload,
            )
            return int(cursor.lastrowid)


def fetch_predictions(
    risk: str | None = None,
    model: str | None = None,
    borrower_query: str = "",
    start_date: str | None = None,
    end_date: str | None = None,
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Fetch prediction history with optional filters."""
    db_path = init_db(path)
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if risk and risk != "All":
        clauses.append("risk_category = :risk")
        params["risk"] = risk
    if model and model != "All":
        clauses.append("model_name = :model")
        params["model"] = model
    if borrower_query:
        clauses.append("LOWER(COALESCE(borrower_id, '')) LIKE :query")
        params["query"] = f"%{borrower_query.lower()}%"
    if start_date:
        clauses.append("date(timestamp) >= date(:start_date)")
        params["start_date"] = start_date
    if end_date:
        clauses.append("date(timestamp) <= date(:end_date)")
        params["end_date"] = end_date
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    query = f"SELECT * FROM predictions{where} ORDER BY timestamp DESC, id DESC"
    with closing(sqlite3.connect(db_path)) as connection:
        return pd.read_sql_query(query, connection, params=params)


def delete_prediction(record_id: int, path: str | Path | None = None) -> None:
    """Delete a single history row."""
    db_path = init_db(path)
    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute("DELETE FROM predictions WHERE id = ?", (record_id,))


def history_to_csv(frame: pd.DataFrame) -> bytes:
    """Serialise a history table to UTF-8 CSV for download."""
    return frame.to_csv(index=False).encode("utf-8")
