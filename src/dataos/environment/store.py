"""The shared Environment Data Layer described in paper Sections 3.4 and A.4.

Descriptions and links are append-only. Native artifacts stay at their storage
references; an immutable description does not freeze a file at a mutable path.
An association points from an outcome to a recorded dependency. These links are
provenance evidence, rather than assertions that a dependency caused an error.
"""

from __future__ import annotations

import codecs
import json
import math
import re
import sqlite3
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal
from urllib.parse import unquote, urlparse

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")


@dataclass(frozen=True)
class EnvironmentRecord:
    object_id: str
    kind: str
    version: int
    payload: dict[str, Any]
    storage_uri: str | None
    created_at: str

    @property
    def ref(self) -> str:
        return f"{self.object_id}@v{self.version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "object_id": self.object_id,
            "kind": self.kind,
            "version": self.version,
            "payload": json.loads(_json(self.payload)),
            "storage_uri": self.storage_uri,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class Association:
    source_ref: str
    target_ref: str
    relation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_ref": self.source_ref,
            "target_ref": self.target_ref,
            "relation": self.relation,
        }


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class EnvironmentStore:
    """Register fixed versions, associate evidence, and access it across processes.

    The database lives at ``root/environment.sqlite3``. Re-registering unchanged
    content resolves its current version; a changed description appends a version
    linked to the previous one. ``parent_ref`` can select an earlier branch version.
    Explicit ``reused_from`` links retain cross-branch provenance.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "environment.sqlite3"
        with self._connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS records (
                    ref TEXT PRIMARY KEY,
                    object_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    version INTEGER NOT NULL CHECK (version > 0),
                    payload TEXT NOT NULL,
                    storage_uri TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(object_id, version)
                );
                CREATE TABLE IF NOT EXISTS associations (
                    source_ref TEXT NOT NULL REFERENCES records(ref),
                    target_ref TEXT NOT NULL REFERENCES records(ref),
                    relation TEXT NOT NULL,
                    PRIMARY KEY(source_ref, target_ref, relation),
                    CHECK (source_ref != target_ref)
                );
                CREATE INDEX IF NOT EXISTS associations_target ON associations(target_ref);
                CREATE TRIGGER IF NOT EXISTS immutable_record_update
                    BEFORE UPDATE ON records BEGIN
                    SELECT RAISE(ABORT, 'environment records are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_record_delete
                    BEFORE DELETE ON records BEGIN
                    SELECT RAISE(ABORT, 'environment records are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_association_update
                    BEFORE UPDATE ON associations BEGIN
                    SELECT RAISE(ABORT, 'environment associations are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS immutable_association_delete
                    BEFORE DELETE ON associations BEGIN
                    SELECT RAISE(ABORT, 'environment associations are immutable'); END;
            """)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _record(row: sqlite3.Row) -> EnvironmentRecord:
        return EnvironmentRecord(
            object_id=row["object_id"],
            kind=row["kind"],
            version=row["version"],
            payload=json.loads(row["payload"]),
            storage_uri=row["storage_uri"],
            created_at=row["created_at"],
        )

    def get(self, ref: str) -> EnvironmentRecord:
        with self._connection() as conn:
            return self._get(conn, ref)

    def _get(self, conn: sqlite3.Connection, ref: str) -> EnvironmentRecord:
        row = conn.execute("SELECT * FROM records WHERE ref = ?", (ref,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown environment reference: {ref}")
        return self._record(row)

    def latest(self, object_id: str) -> EnvironmentRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM records WHERE object_id = ? ORDER BY version DESC LIMIT 1",
                (object_id,),
            ).fetchone()
        return self._record(row) if row else None

    def list_records(self, *, kind: str | None = None) -> list[EnvironmentRecord]:
        with self._connection() as conn:
            query = "SELECT * FROM records"
            args = ()
            if kind is not None:
                query += " WHERE kind = ?"
                args = (kind,)
            rows = conn.execute(query + " ORDER BY object_id, version", args).fetchall()
        return [self._record(row) for row in rows]

    def register(
        self,
        object_id: str,
        kind: str,
        payload: Mapping[str, Any],
        *,
        storage_uri: str | Path | None = None,
        producer_ref: str | None = None,
        parent_ref: str | None = None,
        reused_from: Sequence[str] = (),
    ) -> EnvironmentRecord:
        if not _ID.fullmatch(object_id):
            raise ValueError("object_id must contain only letters, digits, '.', '_', ':', or '-'")
        if not kind.strip():
            raise ValueError("kind must be nonblank")
        content = _json(dict(payload))
        storage = str(storage_uri) if storage_uri is not None else None
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM records WHERE object_id = ? ORDER BY version DESC LIMIT 1",
                (object_id,),
            ).fetchone()
            latest = self._record(row) if row else None
            if latest and latest.kind != kind:
                raise ValueError("Revisions must retain the registered object kind")
            parent = self._get(conn, parent_ref) if parent_ref else latest
            if parent and parent.object_id != object_id:
                raise ValueError("parent_ref must identify an earlier version of the same object")
            requested_links = {(ref, "reuses") for ref in reused_from}
            if producer_ref:
                requested_links.add((producer_ref, "produced_by"))
            for ref, _ in requested_links:
                self._get(conn, ref)
            if latest and content == _json(latest.payload) and storage == latest.storage_uri:
                existing = {
                    (item["target_ref"], item["relation"])
                    for item in conn.execute(
                        "SELECT target_ref, relation FROM associations WHERE source_ref = ?",
                        (latest.ref,),
                    )
                    if item["relation"] in {"reuses", "produced_by"}
                }
                # A distinct parent or producing execution represents distinct provenance.
                recorded_parent = conn.execute(
                    "SELECT target_ref FROM associations WHERE source_ref = ? "
                    "AND relation = 'revision_of'",
                    (latest.ref,),
                ).fetchone()
                same_parent = (
                    parent_ref is None
                    or parent_ref == latest.ref
                    or (recorded_parent is not None and recorded_parent["target_ref"] == parent_ref)
                )
                if existing == requested_links and same_parent:
                    return latest
            version = latest.version + 1 if latest else 1
            ref = f"{object_id}@v{version}"
            created_at = datetime.now(timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?)",
                (ref, object_id, kind, version, content, storage, created_at),
            )
            if parent:
                requested_links.add((parent.ref, "revision_of"))
            for target_ref, relation in sorted(requested_links):
                conn.execute(
                    "INSERT INTO associations VALUES (?, ?, ?)",
                    (ref, target_ref, relation),
                )
            return self._get(conn, ref)

    def associate(self, source_ref: str, target_ref: str, relation: str) -> Association:
        if not relation.strip():
            raise ValueError("relation must be nonblank")
        if source_ref == target_ref:
            raise ValueError("An object cannot depend on itself")
        with self._connection() as conn:
            self._get(conn, source_ref)
            self._get(conn, target_ref)
            conn.execute(
                "INSERT OR IGNORE INTO associations VALUES (?, ?, ?)",
                (source_ref, target_ref, relation),
            )
        return Association(source_ref, target_ref, relation)

    def trace(
        self,
        ref: str,
        *,
        direction: Literal["upstream", "downstream", "both"] = "upstream",
        max_depth: int | None = None,
    ) -> dict[str, Any]:
        if direction not in {"upstream", "downstream", "both"}:
            raise ValueError("direction must be upstream, downstream, or both")
        if max_depth is not None and max_depth < 0:
            raise ValueError("max_depth must be nonnegative")
        with self._connection() as conn:
            self._get(conn, ref)
            queue = deque([(ref, 0)])
            seen = {ref}
            records = []
            links: dict[tuple[str, str, str], Association] = {}
            while queue:
                current, depth = queue.popleft()
                records.append(self._get(conn, current).to_dict())
                if max_depth is not None and depth >= max_depth:
                    continue
                condition = {
                    "upstream": "source_ref = ?",
                    "downstream": "target_ref = ?",
                    "both": "source_ref = ? OR target_ref = ?",
                }[direction]
                args = (current, current) if direction == "both" else (current,)
                rows = conn.execute(
                    f"SELECT * FROM associations WHERE {condition} "
                    "ORDER BY source_ref, target_ref, relation",
                    args,
                )
                for row in rows:
                    link = Association(row["source_ref"], row["target_ref"], row["relation"])
                    links[(link.source_ref, link.target_ref, link.relation)] = link
                    neighbor = link.target_ref if link.source_ref == current else link.source_ref
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append((neighbor, depth + 1))
        return {
            "root": ref,
            "direction": direction,
            "records": records,
            "links": [link.to_dict() for _, link in sorted(links.items())],
        }

    def inspect(
        self,
        ref: str,
        *,
        read_storage: bool = False,
        start_line: int = 1,
        end_line: int | None = None,
        max_bytes: int = 262144,
    ) -> dict[str, Any]:
        """Read a fixed description and optionally a bounded native text segment."""
        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ValueError("Trace segment bounds must be positive and ordered")
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        record = self.get(ref)
        result = record.to_dict()
        with self._connection() as conn:
            result["associations"] = [
                Association(row["source_ref"], row["target_ref"], row["relation"]).to_dict()
                for row in conn.execute(
                    "SELECT * FROM associations WHERE source_ref = ? OR target_ref = ? "
                    "ORDER BY source_ref, target_ref, relation",
                    (ref, ref),
                )
            ]
        if read_storage:
            result["storage"] = _read_storage(record.storage_uri, start_line, end_line, max_bytes)
        return result

    def analyze(
        self,
        refs: Sequence[str],
        *,
        fields: Sequence[str] = (),
        object_id: str | None = None,
    ) -> dict[str, Any]:
        """Compare recorded values; causal diagnoses must be supplied by the Evolver.

        Dot-separated fields address payload values, including explicit recorded
        distribution/error statistics. Missing measurements remain missing; this
        interface never invents diagnostics from an aggregate score.
        """
        if not refs:
            raise ValueError("analyze requires at least one source reference")
        records = [self.get(ref) for ref in dict.fromkeys(refs)]
        selected = list(dict.fromkeys(fields)) or sorted(
            {key for record in records for key in record.payload}
        )
        comparisons = {}
        for name in selected:
            values = [_field(record.payload, name) for record in records]
            comparison: dict[str, Any] = {
                "values": [
                    {"ref": record.ref, "present": present, "value": value}
                    for record, (present, value) in zip(records, values, strict=True)
                ],
            }
            numeric = [
                value
                for present, value in values
                if present
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ]
            if numeric:
                comparison["numeric_summary"] = {
                    "count": len(numeric),
                    "min": min(numeric),
                    "max": max(numeric),
                    "mean": sum(numeric) / len(numeric),
                }
            comparisons[name] = comparison
        result = {
            "source_refs": [record.ref for record in records],
            "comparisons": comparisons,
        }
        if object_id:
            analysis = self.register(object_id, "analysis", result)
            for record in records:
                self.associate(analysis.ref, record.ref, "analyzes")
            result["analysis_ref"] = analysis.ref
        return result


def _field(payload: Mapping[str, Any], name: str) -> tuple[bool, Any]:
    value: Any = payload
    for part in name.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return False, None
        value = value[part]
    return True, value


def _read_storage(
    uri: str | None,
    start_line: int,
    end_line: int | None,
    max_bytes: int,
) -> dict[str, Any]:
    if not uri:
        return {"available": False, "reason": "No storage reference was registered"}
    parsed = urlparse(uri)
    if parsed.scheme not in {"", "file"} or parsed.netloc not in {"", "localhost"}:
        return {"available": False, "reason": "Storage reference requires its native access tool"}
    path = Path(unquote(parsed.path) if parsed.scheme == "file" else uri).expanduser()
    if not path.is_file():
        return {"available": False, "reason": "Storage reference is not a local file"}
    chunks = []
    size = 0
    truncated = False
    try:
        with path.open("rb") as stream:
            prefix = stream.read(min(4096, max_bytes))
            if b"\x00" in prefix:
                return {
                    "available": False,
                    "reason": "Storage is binary; use its native format reader",
                }
            codecs.getincrementaldecoder("utf-8")().decode(prefix, final=False)
            stream.seek(0)
            number = 1
            while raw := stream.readline(max_bytes + 1):
                if end_line is not None and number > end_line:
                    break
                complete_line = raw.endswith(b"\n")
                if number < start_line:
                    if complete_line:
                        number += 1
                    continue
                if size + len(raw) > max_bytes:
                    remaining = max_bytes - size
                    chunks.append(raw[:remaining].decode("utf-8", errors="replace"))
                    truncated = True
                    break
                chunks.append(raw.decode("utf-8"))
                size += len(raw)
                if complete_line:
                    number += 1
    except UnicodeDecodeError:
        return {"available": False, "reason": "Storage is binary; use its native format reader"}
    return {
        "available": True,
        "content": "".join(chunks),
        "start_line": start_line,
        "end_line": end_line,
        "truncated": truncated,
        "read_from": str(path),
    }
