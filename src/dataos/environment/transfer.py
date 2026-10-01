"""Inherit research evidence and adopted harnesses with fresh target-model state.

Only immutable environment descriptions/associations and registered harness files
are copied. Datasets, checkpoints, and raw logs keep their original storage references;
model weights, CLI sessions, and research_state.json are never copied. The destination
controller must initialize its own target model and current system configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dataos.core.io import atomic_write_json
from dataos.environment.store import EnvironmentStore
from dataos.harness import HarnessRegistry

_NAMESPACE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*\Z")
_PLAN_KINDS = {"task_plan", "evolution_plan", "maintenance_plan"}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _remap_refs(value: Any, reference_map: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return reference_map.get(value, value)
    if isinstance(value, list):
        return [_remap_refs(item, reference_map) for item in value]
    if isinstance(value, dict):
        remapped = {}
        for key, item in value.items():
            new_key = reference_map.get(key, key)
            if new_key in remapped:
                raise ValueError("reference remapping would merge distinct payload keys")
            remapped[new_key] = _remap_refs(item, reference_map)
        return remapped
    return value


def _remap_plan_ids(
    kind: str, payload: dict[str, Any], object_id_map: dict[str, str], namespace: str
) -> dict[str, Any]:
    """Remap schema identifiers without rewriting labels, operation IDs, or file refs."""

    def identifier(value: Any) -> Any:
        if not isinstance(value, str) or not _NAMESPACE.fullmatch(value):
            return value
        return object_id_map.setdefault(value, f"{namespace}.{value}")

    if kind in _PLAN_KINDS and "id" in payload:
        payload["id"] = identifier(payload["id"])
    if kind == "maintenance_plan":
        for spec, entries in (("registration", "objects"), ("versioning", "components")):
            for item in (payload.get(spec) or {}).get(entries) or []:
                if "object_id" in item:
                    original_id = item["object_id"]
                    item["object_id"] = identifier(original_id)
                    parent_ref = item.get("parent_ref")
                    if isinstance(parent_ref, str) and parent_ref.rsplit("@v", 1)[0] == original_id:
                        # An unresolved parent can occur in a failed maintenance attempt.
                        item["parent_ref"] = item["object_id"] + parent_ref[len(original_id) :]
    # Some execution/handoff descriptions also carry the unversioned plan identity.
    if kind in _PLAN_KINDS | {"execution", "handoff", "agent_invocation", "diagnostic"}:
        plan_id = payload.get("plan_id")
        if isinstance(plan_id, str) and plan_id in object_id_map:
            payload["plan_id"] = object_id_map[plan_id]
    return payload


def _source_snapshot(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    database = root / "environment.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"source environment store does not exist: {database}")
    conn = sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN")
        records = [
            dict(row) for row in conn.execute("SELECT * FROM records ORDER BY object_id, version")
        ]
        links = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM associations ORDER BY source_ref, target_ref, relation"
            )
        ]
    finally:
        conn.close()
    return records, links


def _copy_harness(source: Path, destination: Path) -> dict[str, Any]:
    if not source.is_dir():
        return {"included": False, "reason": "source_has_no_harness"}
    registry = HarnessRegistry(source)
    active_ref = registry.active_ref
    refs = sorted(
        path.name
        for path in registry.versions_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if active_ref is not None and active_ref not in refs:
        raise ValueError("source active harness is absent from its version snapshots")
    target = HarnessRegistry(destination)
    copied_files = 0
    for ref in refs:
        manifest = registry.manifest(ref)
        source_dir = registry.versions_dir / ref
        target_dir = target.versions_dir / ref
        target_dir.mkdir()
        for relative in manifest["files"]:
            file_path = target_dir / relative
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes((source_dir / relative).read_bytes())
            copied_files += 1
        atomic_write_json(target_dir / "manifest.json", manifest)
        target.manifest(ref)
    if active_ref is not None:
        target.activate(active_ref)
    return {
        "included": True,
        "active_ref": active_ref,
        "versions": refs,
        "registered_files_copied": copied_files,
    }


def inherit_environment(
    source_root: str | Path,
    destination_root: str | Path,
    namespace: str,
    *,
    include_harness: bool = True,
) -> dict[str, Any]:
    """Publish research inheritance into a fresh, absent or empty destination root.

    Namespaced object IDs and fixed-version references prevent collisions with the
    destination's subsequently registered initial model/data/protocol. Exact known
    environment references are recursively remapped inside payloads. Typed plan IDs and
    maintenance object IDs are namespaced; arbitrary text, local operation IDs, native
    harness UUIDs, and artifact paths remain unchanged. Versions and timestamps are
    preserved verbatim, including failed/partial executions and rejected candidates.
    """
    if not isinstance(namespace, str) or not _NAMESPACE.fullmatch(namespace):
        raise ValueError("namespace must contain letters, digits, '.', '_', ':', or '-'")
    source_root = Path(source_root).expanduser().resolve()
    destination_root = Path(destination_root).expanduser().resolve()
    if destination_root.exists() and (
        not destination_root.is_dir() or any(destination_root.iterdir())
    ):
        raise FileExistsError(f"inheritance destination must be empty: {destination_root}")
    records, associations = _source_snapshot(source_root)
    object_id_map = {
        record["object_id"]: f"{namespace}.{record['object_id']}" for record in records
    }
    reference_map = {}
    for record in records:
        expected = f"{record['object_id']}@v{record['version']}"
        if record["ref"] != expected:
            raise ValueError(
                f"source record has an inconsistent fixed-version reference: {record['ref']}"
            )
        reference_map[record["ref"]] = f"{object_id_map[record['object_id']]}@v{record['version']}"
    destination_root.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(
        tempfile.mkdtemp(prefix=f".{destination_root.name}.", dir=destination_root.parent)
    )
    try:
        destination = EnvironmentStore(pending)
        with destination._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for record in records:
                payload = _remap_refs(json.loads(record["payload"]), reference_map)
                payload = _remap_plan_ids(record["kind"], payload, object_id_map, namespace)
                conn.execute(
                    "INSERT INTO records (ref, object_id, kind, version, payload, storage_uri, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        reference_map[record["ref"]],
                        object_id_map[record["object_id"]],
                        record["kind"],
                        record["version"],
                        _json(payload),
                        record["storage_uri"],
                        record["created_at"],
                    ),
                )
            for association in associations:
                conn.execute(
                    "INSERT INTO associations (source_ref, target_ref, relation) VALUES (?, ?, ?)",
                    (
                        reference_map[association["source_ref"]],
                        reference_map[association["target_ref"]],
                        association["relation"],
                    ),
                )
        harness = (
            _copy_harness(source_root / "harness", pending / "harness")
            if include_harness
            else {"included": False, "reason": "not_requested"}
        )
        receipt = {
            "schema_version": 1,
            "source_root": str(source_root),
            "source_snapshot_sha256": hashlib.sha256(
                _json(
                    {
                        "records": records,
                        "associations": associations,
                    }
                ).encode("utf-8")
            ).hexdigest(),
            "namespace": namespace,
            "object_id_map": object_id_map,
            "reference_map": reference_map,
            "records_copied": len(records),
            "associations_copied": len(associations),
            "harness": harness,
            "native_artifacts": "historical storage references retained; payloads never copied",
            "target_weights_imported": False,
            "agent_sessions_copied": False,
            "research_state_copied": False,
            "destination_initialization": "register a fresh target base model and current system state",
        }
        atomic_write_json(pending / "inheritance.json", receipt)
        pending.rename(destination_root)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source EnvironmentStore root")
    parser.add_argument(
        "--destination", type=Path, required=True, help="Fresh destination store root"
    )
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--no-harness", action="store_true")
    args = parser.parse_args(argv)
    try:
        receipt = inherit_environment(
            args.source,
            args.destination,
            args.namespace,
            include_harness=not args.no_harness,
        )
    except (KeyError, ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
