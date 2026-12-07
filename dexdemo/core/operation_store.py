"""Single Control writer. Reserve before dispatch, commit outcome and evidence together."""
import fcntl
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Episode:
    operation_id: str
    task_id: str
    skill: str
    mode: str
    config_hash: str
    request_digest: str


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    operation_id: str
    stamp: float
    source: str
    artifact_hash: str
    metrics: str


class OperationStore:
    def __init__(self, path):
        self.owner = None
        if path != ":memory:":
            self.owner = open(str(path) + ".lock", "a")
            try:
                fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.owner.close()
                raise
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.db as db:
            db.execute("""CREATE TABLE IF NOT EXISTS episodes(
                id TEXT PRIMARY KEY, task TEXT, skill TEXT, mode TEXT, config_hash TEXT,
                digest TEXT, started REAL, ended REAL, phase TEXT, result TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS evidence(
                id TEXT PRIMARY KEY, operation TEXT, stamp REAL, source TEXT, hash TEXT, metrics TEXT)""")
            for op, skill in db.execute("SELECT id,skill FROM episodes WHERE result IS NULL").fetchall():
                self.finish(op, {"operation_id": op, "skill": skill, "ok": False, "status": "unknown",
                                 "retryable": False, "reason": "control_restarted", "verified": False})

    def uncertain_skills(self):
        return {row[0] for row in self.db.execute("SELECT skill FROM episodes WHERE phase='unknown'")}

    def close(self):
        self.db.close()
        if self.owner:
            self.owner.close()

    def reserve(self, episode):
        with self.db as db:
            db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?,NULL,'accepted',NULL)",
                       (*vars(episode).values(), time.time()))

    def lookup(self, op, expected=None):
        row = self.db.execute("SELECT digest,result,phase,skill FROM episodes WHERE id=?", (op,)).fetchone()
        if not row:
            return None
        key, result, phase, name = row
        if expected is not None and expected != key:
            return {"ok": False, "status": "rejected", "reason": "request_conflict", "retryable": False}
        return json.loads(result) if result else dict(operation_id=op, skill=name, status=phase,
                                                      ok=False, retryable=False)

    def phase(self, op, phase):
        with self.db as db:
            db.execute("UPDATE episodes SET phase=? WHERE id=?", (phase, op))

    def finish(self, op, result):
        raw = json.dumps(result, allow_nan=False, default=str)
        ev = Evidence("ev_" + op, op, time.time(), "control", digest(json.loads(raw)), raw)
        with self.db as db:
            db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?,?)", tuple(vars(ev).values()))
            db.execute("UPDATE episodes SET result=?,ended=?,phase=? WHERE id=?",
                       (raw, ev.stamp, result["status"], op))
        return json.loads(raw)
