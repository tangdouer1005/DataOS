"""Immutable harness snapshots with a separately applied active-version decision.

The registry stores resolved prompts, not prompt-generation logic. Candidate files are
copied into their own version directory; registering an operator or pipeline never loads
or executes it. Invocation adapters resolve the active version again for each new call.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from dataos.core.io import atomic_write_json

_REF = re.compile(r"harness-[a-f0-9]{32}\Z")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _relative_file(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"invalid harness-relative file path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value or value == ".":
        raise ValueError(f"invalid harness-relative file path: {value!r}")
    if value == "manifest.json":
        raise ValueError("manifest.json is reserved for the harness snapshot")
    return value


@dataclass(frozen=True)
class ResolvedRole:
    """Detached invocation configuration from one fixed harness version."""

    ref: str
    role: str
    prompt: str
    settings: dict[str, Any]
    operator_paths: dict[str, str]
    pipeline_paths: dict[str, str]

    @property
    def operator_plugin_paths(self) -> tuple[str, ...]:
        """Directories suitable for an invocation-local DATAOS_OPERATOR_PLUGINS."""
        return tuple(sorted({str(Path(path).parent) for path in self.operator_paths.values()}))


class HarnessRegistry:
    """Persist source and candidate versions; activation is a separate explicit action.

    ``initialize`` is idempotent when resuming a registry that already has an active
    version. ``stage`` copies a parent and overlays the supplied changes, leaving the
    active version untouched. Role settings merge per role; prompts replace per role.
    Operator/pipeline mappings refer to snapshot-relative files or existing absolute
    source files, whose bytes are copied. A mapping value of ``None`` removes that entry.
    ``files`` maps safe relative paths to text or bytes to include in the new version.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.versions_dir = self.root / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self._active_path = self.root / "active.json"

    @property
    def active_ref(self) -> str | None:
        if not self._active_path.exists():
            return None
        pointer = json.loads(self._active_path.read_text(encoding="utf-8"))
        ref = pointer["ref"]
        self._version_dir(ref)
        return ref

    def initialize(
        self,
        prompts: Mapping[str, str],
        role_settings: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        operators: Mapping[str, str] | None = None,
        pipelines: Mapping[str, str] | None = None,
        files: Mapping[str, str | bytes] | None = None,
    ) -> str:
        """Register and activate initial resolved sources once, preserving resumed state."""
        existing = self.active_ref
        if existing is not None:
            self.manifest(existing)
            return existing
        ref = self._publish(
            parent_ref=None,
            prompts=dict(prompts),
            settings={role: dict(value) for role, value in (role_settings or {}).items()},
            operators=dict(operators or {}),
            pipelines=dict(pipelines or {}),
            payloads=self._file_payloads(files),
        )
        return self.activate(ref)

    def stage(
        self,
        parent_ref: str,
        *,
        prompts: Mapping[str, str] | None = None,
        role_settings: Mapping[str, Mapping[str, Any]] | None = None,
        operators: Mapping[str, str | None] | None = None,
        pipelines: Mapping[str, str | None] | None = None,
        files: Mapping[str, str | bytes] | None = None,
    ) -> str:
        """Publish an inactive candidate from any retained parent version."""
        parent = self.manifest(parent_ref)
        version_dir = self._version_dir(parent_ref)
        payloads = {name: (version_dir / name).read_bytes() for name in parent["files"]}
        payloads.update(self._file_payloads(files))
        updated_prompts = parent["prompts"]
        updated_prompts.update(prompts or {})
        settings = parent["role_settings"]
        for role, patch in (role_settings or {}).items():
            settings.setdefault(role, {}).update(patch)
        updated_operators = self._overlay_refs(parent["operators"], operators)
        updated_pipelines = self._overlay_refs(parent["pipelines"], pipelines)
        return self._publish(
            parent_ref=parent_ref,
            prompts=updated_prompts,
            settings=settings,
            operators=updated_operators,
            pipelines=updated_pipelines,
            payloads=payloads,
        )

    def activate(self, ref: str) -> str:
        """Apply an adoption decision only after verifying the entire selected snapshot."""
        self.manifest(ref)
        atomic_write_json(self._active_path, {"ref": ref})
        return ref

    def manifest(self, ref: str) -> dict[str, Any]:
        """Read a detached snapshot, rejecting damaged metadata or file contents."""
        version_dir = self._version_dir(ref)
        snapshot = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
        checksum = snapshot.pop("sha256")
        if snapshot.get("ref") != ref or _digest(snapshot) != checksum:
            raise ValueError(f"harness snapshot metadata changed: {ref}")
        for name, expected in snapshot["files"].items():
            name = _relative_file(name)
            path = version_dir / name
            if not path.resolve().is_relative_to(version_dir) or not path.is_file():
                raise ValueError(f"missing or unsafe harness file: {name}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"harness snapshot file changed: {name}")
        # Plugin discovery imports every Python source in a configured directory.
        # Hashing only listed files would leave newly added operators unversioned.
        for path in version_dir.rglob("*.py"):
            if path.is_file() and path.relative_to(version_dir).as_posix() not in snapshot["files"]:
                raise ValueError(
                    f"unregistered harness source file: {path.relative_to(version_dir)}"
                )
        snapshot["sha256"] = checksum
        return snapshot

    def resolve(self, role: str, ref: str | None = None) -> ResolvedRole:
        """Resolve the active prompt and settings afresh for the next invocation."""
        ref = ref or self.active_ref
        if ref is None:
            raise ValueError("harness registry has no active version; initialize it first")
        snapshot = self.manifest(ref)
        if role not in snapshot["prompts"]:
            raise KeyError(f"role {role!r} is absent from harness {ref}")
        version_dir = self._version_dir(ref)
        return ResolvedRole(
            ref=ref,
            role=role,
            prompt=snapshot["prompts"][role],
            settings=snapshot["role_settings"].get(role, {}),
            operator_paths={
                name: str(version_dir / path) for name, path in snapshot["operators"].items()
            },
            pipeline_paths={
                name: str(version_dir / path) for name, path in snapshot["pipelines"].items()
            },
        )

    def _version_dir(self, ref: str) -> Path:
        if not isinstance(ref, str) or not _REF.fullmatch(ref):
            raise ValueError(f"invalid harness version reference: {ref!r}")
        directory = self.versions_dir / ref
        if directory.resolve().parent != self.versions_dir.resolve():
            raise ValueError(f"unsafe harness version reference: {ref!r}")
        return directory

    @staticmethod
    def _file_payloads(files: Mapping[str, str | bytes] | None) -> dict[str, bytes]:
        payloads = {}
        for name, content in (files or {}).items():
            name = _relative_file(name)
            if isinstance(content, str):
                content = content.encode("utf-8")
            if not isinstance(content, bytes):
                raise TypeError(f"harness file {name!r} must contain text or bytes")
            payloads[name] = content
        return payloads

    @staticmethod
    def _overlay_refs(
        original: dict[str, str], patch: Mapping[str, str | None] | None
    ) -> dict[str, str]:
        for name, path in (patch or {}).items():
            if path is None:
                original.pop(name, None)
            else:
                original[name] = path
        return original

    @staticmethod
    def _copy_refs(
        refs: Mapping[str, str], category: str, payloads: dict[str, bytes]
    ) -> dict[str, str]:
        result = {}
        for name, source in refs.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise ValueError(f"invalid harness component name: {name!r}")
            if not isinstance(source, str):
                raise TypeError(f"harness component {name!r} must reference a file")
            path = Path(source)
            if path.is_absolute():
                if not path.is_file():
                    raise ValueError(f"harness component source does not exist: {source}")
                relative = _relative_file(f"files/{category}/{name}/{path.name}")
                payloads[relative] = path.read_bytes()
            else:
                relative = _relative_file(source)
                if relative not in payloads:
                    raise ValueError(f"harness component file was not supplied: {relative}")
            result[name] = relative
        return result

    def _publish(
        self,
        *,
        parent_ref: str | None,
        prompts: dict[str, str],
        settings: dict[str, dict[str, Any]],
        operators: dict[str, str],
        pipelines: dict[str, str],
        payloads: dict[str, bytes],
    ) -> str:
        if not prompts or any(
            not isinstance(role, str) or not role or not isinstance(value, str)
            for role, value in prompts.items()
        ):
            raise ValueError("harness prompts must map nonempty role names to prompt text")
        if set(settings) - set(prompts):
            raise ValueError("harness settings must refer to registered roles")
        settings = _json_copy(settings)
        operators = self._copy_refs(operators, "operators", payloads)
        pipelines = self._copy_refs(pipelines, "pipelines", payloads)
        ref = f"harness-{uuid4().hex}"
        snapshot = {
            "ref": ref,
            "parent_ref": parent_ref,
            "origin": "source" if parent_ref is None else "candidate",
            "created_at": datetime.now(UTC).isoformat(),
            "prompts": dict(prompts),
            "role_settings": settings,
            "operators": operators,
            "pipelines": pipelines,
            "files": {
                name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()
            },
        }
        snapshot["sha256"] = _digest(snapshot)
        pending = self.versions_dir / f".{ref}.pending"
        pending.mkdir()
        try:
            for name, content in payloads.items():
                destination = pending / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
            atomic_write_json(pending / "manifest.json", snapshot)
            pending.rename(self._version_dir(ref))
        except BaseException:
            shutil.rmtree(pending, ignore_errors=True)
            raise
        return ref
