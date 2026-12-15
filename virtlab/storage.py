"""Small transactional store. Never persist live Python objects or executable pickles."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import zlib
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def encode(obj) -> bytes:
    def arrays(x):
        if hasattr(x, "tolist"):
            return x.tolist()
        raise TypeError(type(x).__name__)

    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=arrays, sort_keys=True
    ).encode()


def digest(obj) -> str:
    return hashlib.sha256(encode(obj)).hexdigest()


def run_digest(kind, definition, result, raw):
    # Hash canonical records independently of the zlib implementation/version.
    return hashlib.sha256(encode([kind, definition, result]) + raw).hexdigest()


def verify_run(kind, definition, result, raw, payload, expected):
    if expected != run_digest(kind, definition, result, raw) and (
        # Early local builds hashed the compressed stream.
        expected != run_digest(kind, definition, result, payload)
    ):
        raise ValueError("Run checksum mismatch")


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def child(base: Path, relative: str) -> Path:
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(base.resolve()) or path == base.resolve():
        raise ValueError("Path outside the project")
    return path


def export_path(project, destination) -> Path:
    """Prevent generated archives or reports from replacing live project inputs."""
    path = Path(destination).expanduser()
    resolved = path.resolve()
    forbidden = {"assets", "backups", "jobs", "skills"}
    if (
        resolved.name.casefold().startswith("project.virtlab")
        or resolved == project.root
        or (
            resolved.is_relative_to(project.root)
            and resolved.relative_to(project.root).parts[0].casefold() in forbidden
        )
    ):
        raise ValueError("请选择项目数据文件以外的导出位置 · Choose a separate export path")
    return path


SCHEMA = """
CREATE TABLE IF NOT EXISTS revisions (
    id INTEGER PRIMARY KEY, created TEXT NOT NULL, author TEXT NOT NULL, edit BLOB NOT NULL,
    state BLOB NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, created TEXT NOT NULL, kind TEXT NOT NULL, definition BLOB NOT NULL,
    result BLOB NOT NULL, payload BLOB NOT NULL, digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS labels (
    run TEXT PRIMARY KEY REFERENCES runs(id), data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, created TEXT NOT NULL, definition BLOB NOT NULL, status TEXT NOT NULL,
    request TEXT NOT NULL, progress BLOB NOT NULL, pid INTEGER, error TEXT, updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (
    job TEXT NOT NULL REFERENCES jobs(id), iteration INTEGER NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY(job,iteration)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, created TEXT NOT NULL, actor TEXT NOT NULL, action TEXT NOT NULL, data BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, data BLOB NOT NULL);
"""


class Store:
    def __init__(self, path, *, create=False):
        self.root = Path(path).expanduser().resolve()
        self.db = self.root / "project.virtlab"
        if create:
            self.root.mkdir(parents=True, exist_ok=True)
            self.db.touch(exist_ok=False)
            with self.connect() as db:
                db.execute("pragma journal_mode=wal")
                db.executescript(SCHEMA)
        elif not self.db.is_file():
            raise FileNotFoundError(self.db)

    @contextmanager
    def connect(self, *, write=False):
        db = sqlite3.connect(self.db.as_uri() + "?mode=rw", uri=True, timeout=15)
        try:
            db.row_factory = sqlite3.Row
            db.execute("pragma foreign_keys=on")
            db.execute("pragma trusted_schema=off")
            if write:
                db.execute("begin immediate")
            with db:
                yield db
        finally:
            db.close()

    def backup(self, destination: Path):
        destination.parent.mkdir(exist_ok=True, parents=True)
        with self.connect() as src:
            dst = sqlite3.connect(destination)
            try:
                src.backup(dst)
            finally:
                dst.close()

    def get(self, key, default=None):
        with self.connect() as db:
            row = db.execute("select data from metadata where key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def put(self, key, value):
        with self.connect(write=True) as db:
            db.execute("insert or replace into metadata values (?,?)", (key, encode(value)))

    @staticmethod
    def log(db, actor, action, data):
        db.execute(
            "insert into events(created,actor,action,data) values (?,?,?,?)",
            (now(), actor, action, encode(data)),
        )

    def events(self, limit=100):
        with self.connect() as db:
            rows = db.execute("select * from events order by id desc limit ?", (limit,))
            return [{**row, "data": json.loads(row["data"])} for row in rows]

    def record(self, kind, definition, result, frames, checkpoints, *, labels=None) -> str:
        if kind not in {"demo", "debug", "branch", "evaluation", "robot"}:
            raise ValueError(kind)
        if not frames or any(b["time"] <= a["time"] for a, b in zip(frames, frames[1:])):
            raise ValueError("Expected a non-empty, strictly increasing simulation clock")
        raw = encode(dict(frames=frames, checkpoints=checkpoints))
        payload = zlib.compress(raw, 3)
        checksum = run_digest(kind, definition, result, raw)
        with self.connect(write=True) as db:
            prefix = {"demo": "EP", "branch": "BR", "robot": "ROBOT"}.get(kind, "RUN")
            n = (
                db.execute(
                    "select max(cast(substr(id,?) as integer)) from runs where id glob ?",
                    (len(prefix) + 2, prefix + "_*"),
                ).fetchone()[0]
                or 0
            )
            rid = f"{prefix}_{n + 1:03}"
            db.execute(
                "insert into runs values(?,?,?,?,?,?,?)",
                (rid, now(), kind, encode(definition), encode(result), payload, checksum),
            )
            if labels is not None:
                db.execute("insert into labels values (?,?)", (rid, encode(labels)))
            self.log(db, definition.get("actor", "human"), "run", {"id": rid, "digest": checksum})
        return rid

    def runs(self, rid=None):
        sql = """select id,created,kind,definition,result,digest,labels.data as labels
                 from runs left join labels on run=id"""
        with self.connect() as db:
            rows = db.execute(
                sql + (" where id=?" if rid else " order by runs.rowid"), (rid,) if rid else ()
            )
            return [
                {**row, **{k: json.loads(row[k] or b"{}") for k in ("definition", "result", "labels")}}
                for row in rows
            ]

    def run(self, rid):
        records = self.runs(rid)
        if not records or not rid:
            raise KeyError(rid)
        item = records[0]
        with self.connect() as db:
            payload = db.execute("select payload from runs where id=?", (rid,)).fetchone()[0]
        try:
            raw = zlib.decompress(payload)
        except zlib.error as exc:
            raise ValueError("Invalid trajectory data") from exc
        verify_run(item["kind"], item["definition"], item["result"], raw, payload, item["digest"])
        return {**item, **json.loads(raw)}

    def annotate(self, rid, *, outcome=None, selected=None, segments=None, note=None, actor="human"):
        with self.connect(write=True) as db:
            row = db.execute(
                """select data,kind,result from labels join runs on id=run
                                where run=?""",
                (rid,),
            ).fetchone()
            if not row or row["kind"] != "demo":
                raise PermissionError("Only demonstrations may be labelled for learning")
            labels = json.loads(row["data"])
            if outcome is not None:
                if outcome not in ("success", "failure", "unknown"):
                    raise ValueError("Invalid label")
                labels["outcome"] = outcome
            if selected is not None:
                labels["selected"] = bool(selected)
            if segments is not None:
                duration = json.loads(row["result"])["duration"]
                for seg in segments:
                    if not (0 <= seg["start"] < seg["end"] <= duration + 1e-7 and seg["label"].strip()):
                        raise ValueError("Invalid segment range")
                labels["segments"] = segments
            if note is not None:
                labels["note"] = str(note)
            db.execute("update labels set data=? where run=?", (encode(labels), rid))
            self.log(db, actor, "annotate", {"id": rid, "labels": labels})
        return labels
