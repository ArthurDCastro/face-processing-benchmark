"""Durable E2 repetition journal and numeric result exports."""

import csv
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, data) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, fields, rows) -> None:
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def new_run_dir(path: Path) -> Path:
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    if any(entry.name != "execution.log" for entry in path.iterdir()):
        raise ValueError(f"Result directory already contains data; use --resume: {path}")
    return path


@contextmanager
def journal(output: Path, identity: dict, *, resume: bool):
    path = output / "progress.sqlite3"
    if resume and not path.is_file():
        raise ValueError("Run has no resume journal")
    connection = sqlite3.connect(path, timeout=0, isolation_level=None)
    try:
        connection.execute("PRAGMA locking_mode=EXCLUSIVE")
        connection.execute("BEGIN EXCLUSIVE")
        connection.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS batches ("
            "method TEXT, image_id TEXT, repetition INTEGER, rows TEXT, "
            "PRIMARY KEY (method, image_id, repetition))"
        )
        store = Journal(connection)
        if resume:
            if not store.get("identity") or fingerprint(store.get("identity")) != fingerprint(identity):
                raise ValueError("Run inputs, configuration, code or environment changed")
        else:
            store.set("identity", identity)
        connection.commit()
        yield store
    finally:
        connection.close()


class Journal:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def get(self, key: str):
        row = self.connection.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set(self, key: str, value) -> None:
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata VALUES (?, ?)",
            (key, json.dumps(value, default=str, allow_nan=False)),
        )

    def done(self, method: str) -> set[tuple[str, int]]:
        return set(self.connection.execute(
            "SELECT image_id, repetition FROM batches WHERE method = ?", (method,)
        ))

    def save(self, method: str, image_id: str, repetition: int, rows: list[dict]) -> None:
        self.connection.execute(
            "INSERT INTO batches VALUES (?, ?, ?, ?)",
            (method, image_id, repetition, json.dumps(rows, allow_nan=False)),
        )

    def save_many(self, method, image_id, repetitions):
        self.connection.execute("BEGIN")
        try:
            for repetition, rows in repetitions:
                self.save(method, image_id, repetition, rows)
        except BaseException:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def batches(self):
        for (rows,) in self.connection.execute("SELECT rows FROM batches ORDER BY rowid"):
            yield json.loads(rows)
