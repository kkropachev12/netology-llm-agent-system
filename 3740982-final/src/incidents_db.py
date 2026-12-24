"""Parameterized and transactional local incident tracker."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT

ESCALATION = {"SEV-1": "Incident Commander + SRE Lead, 5 мин",
              "SEV-2": "дежурный SRE + владелец сервиса, 15 мин",
              "SEV-3": "владелец сервиса, 4 часа", "SEV-4": "backlog владельца, 1 рабочий день"}


class IncidentsDB:
    def __init__(self, path, seed_path=ROOT / "data" / "incidents_seed.json"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY, title TEXT NOT NULL, service TEXT NOT NULL,
                severity TEXT NOT NULL, status TEXT NOT NULL, summary TEXT NOT NULL,
                root_cause TEXT, mttr_minutes INTEGER, runbook_ref TEXT,
                created_at TEXT NOT NULL)""")
            rows = json.loads(seed_path.read_text())
            conn.executemany("""INSERT OR IGNORE INTO incidents VALUES
                (:id,:title,:service,:severity,:status,:summary,:root_cause,:mttr_minutes,:runbook_ref,:created_at)""", rows)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def query_incidents(self, service="", status="", severity="", limit=10):
        filters = {"service": service, "status": status, "severity": severity}
        active = {key: value for key, value in filters.items() if value}
        where = " AND ".join(f"LOWER({key}) = LOWER(?)" for key in active) or "1=1"
        with self.connect() as conn:
            rows = conn.execute(f"SELECT * FROM incidents WHERE {where} ORDER BY id DESC LIMIT ?",
                                [*active.values(), max(1, min(limit, 100))]).fetchall()
        return [dict(row) for row in rows]

    def create_incident(self, title, service, severity, summary, runbook_ref=""):
        if severity not in ESCALATION:
            raise ValueError("severity должна быть SEV-1, SEV-2, SEV-3 или SEV-4")
        if not all(value.strip() for value in (title, service, summary)):
            raise ValueError("title, service и summary обязательны")
        with self.connect() as conn:
            cursor = conn.execute("""INSERT INTO incidents
                (title,service,severity,status,summary,runbook_ref,created_at)
                VALUES (?,?,?,'active',?,?,?)""",
                (title, service, severity, summary, runbook_ref, datetime.now(timezone.utc).isoformat()))
            return {"ticket_id": f"INC-{cursor.lastrowid:04}", "severity": severity,
                    "status": "active", "escalation": ESCALATION[severity]}
