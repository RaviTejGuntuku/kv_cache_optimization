from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_DB_PATH = Path("generated/workload_lab/runs.sqlite")


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    workload_id: str
    source_mode: str
    output_root: str
    created_at_s: float
    num_requests: int
    num_objects: int
    num_page_accesses: int
    model_id: str
    page_tokens: int
    metadata: dict[str, Any]


def connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _init(conn)
    return conn


def _init(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            workload_id TEXT NOT NULL,
            source_mode TEXT NOT NULL,
            output_root TEXT NOT NULL,
            created_at_s REAL NOT NULL,
            num_requests INTEGER NOT NULL,
            num_objects INTEGER NOT NULL,
            num_page_accesses INTEGER NOT NULL,
            model_id TEXT NOT NULL,
            page_tokens INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS runs_created_at_idx ON runs(created_at_s DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS runs_workload_id_idx ON runs(workload_id)")
    conn.commit()


def _record_from_row(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        workload_id=row["workload_id"],
        source_mode=row["source_mode"],
        output_root=row["output_root"],
        created_at_s=float(row["created_at_s"]),
        num_requests=int(row["num_requests"]),
        num_objects=int(row["num_objects"]),
        num_page_accesses=int(row["num_page_accesses"]),
        model_id=row["model_id"],
        page_tokens=int(row["page_tokens"]),
        metadata=json.loads(row["metadata_json"]),
    )


def to_dict(record: RunRecord) -> dict[str, Any]:
    return {
        "run_id": record.run_id,
        "workload_id": record.workload_id,
        "source_mode": record.source_mode,
        "output_root": record.output_root,
        "created_at_s": record.created_at_s,
        "num_requests": record.num_requests,
        "num_objects": record.num_objects,
        "num_page_accesses": record.num_page_accesses,
        "model_id": record.model_id,
        "page_tokens": record.page_tokens,
        "metadata": record.metadata,
    }


def register_run(db_path: Path, output_root: Path, manifest: dict[str, Any], *, metadata: dict[str, Any] | None = None) -> RunRecord:
    run_id = f"{manifest['workload_id']}__{int(time.time() * 1000)}"
    record = RunRecord(
        run_id=run_id,
        workload_id=manifest["workload_id"],
        source_mode=manifest.get("source_mode", "unknown"),
        output_root=str(output_root.resolve()),
        created_at_s=time.time(),
        num_requests=int(manifest.get("num_requests", 0)),
        num_objects=int(manifest.get("num_objects", 0)),
        num_page_accesses=int(manifest.get("num_page_accesses", 0)),
        model_id=manifest.get("model", {}).get("model_id", "unknown"),
        page_tokens=int(manifest.get("page_tokens", 0)),
        metadata=metadata or {},
    )
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, workload_id, source_mode, output_root, created_at_s,
                num_requests, num_objects, num_page_accesses, model_id,
                page_tokens, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.run_id,
                record.workload_id,
                record.source_mode,
                record.output_root,
                record.created_at_s,
                record.num_requests,
                record.num_objects,
                record.num_page_accesses,
                record.model_id,
                record.page_tokens,
                json.dumps(record.metadata, sort_keys=True),
            ),
        )
        conn.commit()
    return record


def register_existing(db_path: Path, output_root: Path, *, metadata: dict[str, Any] | None = None) -> RunRecord:
    manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
    return register_run(db_path, output_root, manifest, metadata=metadata)


def list_runs(db_path: Path, *, limit: int = 200) -> list[RunRecord]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM runs ORDER BY created_at_s DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_record_from_row(row) for row in rows]


def get_run(db_path: Path, run_id: str) -> RunRecord | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    return _record_from_row(row) if row else None
