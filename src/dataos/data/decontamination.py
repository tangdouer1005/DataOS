"""Streaming PTB pool overlap filtering from DataOS paper Appendix B.1.3.

All string values in a record, including answers and nested options, contribute to
the text. Object keys are traversed in sorted order and arrays retain their order.
This field order is a deterministic implementation choice; the paper does not specify
one. Kept JSONL records preserve their original fields, formatting, and row order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from dataos.core.io import atomic_write_json

_NON_WORD = re.compile(r"\W+", flags=re.UNICODE)


@dataclass(frozen=True)
class PoolSource:
    name: str
    path: str | Path
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReferenceSource:
    name: str
    path: str | Path


def _text_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key in sorted(value):
            yield from _text_values(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _text_values(item)


def normalize_record_text(record: Mapping[str, Any]) -> str:
    """Lowercase recursive string values, replace non-word characters, collapse spaces."""
    text = " ".join(_text_values(record)).lower()
    return " ".join(_NON_WORD.sub(" ", text).split())


def iter_record_hashes(record: Mapping[str, Any], ngram_size: int = 13) -> Iterator[int]:
    """Hash contiguous normalized token spans; short nonempty records hash in full."""
    if not isinstance(ngram_size, int) or isinstance(ngram_size, bool) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer")
    tokens = normalize_record_text(record).split()
    if not tokens:
        return
    span_size = min(ngram_size, len(tokens))
    for offset in range(len(tokens) - span_size + 1):
        span = " ".join(tokens[offset : offset + span_size]).encode("utf-8")
        yield int.from_bytes(hashlib.blake2b(span, digest_size=8).digest(), "big")


@dataclass
class _JsonlStats:
    path: Path
    digest: Any = field(default_factory=hashlib.sha256)
    records: int = 0
    bytes: int = 0

    def descriptor(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.digest.hexdigest(),
            "bytes": self.bytes,
            "records": self.records,
        }


def _jsonl_records(stats: _JsonlStats) -> Iterator[tuple[int, dict[str, Any], bytes]]:
    with stats.path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            stats.digest.update(raw)
            stats.bytes += len(raw)
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"invalid JSONL at {stats.path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record must be an object at {stats.path}:{line_number}")
            stats.records += 1
            yield line_number, record, raw


def _build_reference_index(
    references: Sequence[ReferenceSource], ngram_size: int
) -> tuple[set[int], list[dict[str, Any]]]:
    index: set[int] = set()
    descriptions = []
    for reference in references:
        stats = _JsonlStats(Path(reference.path).expanduser().resolve())
        hashes: set[int] = set()
        nonempty_records = 0
        for _, record, _ in _jsonl_records(stats):
            record_hashes = set(iter_record_hashes(record, ngram_size))
            nonempty_records += bool(record_hashes)
            hashes.update(record_hashes)
        index.update(hashes)
        descriptions.append(
            {
                "name": reference.name,
                **stats.descriptor(),
                "nonempty_records": nonempty_records,
                "unique_hashes": len(hashes),
            }
        )
    return index, descriptions


def _check_names(items: Sequence[PoolSource] | Sequence[ReferenceSource], kind: str) -> None:
    names = [item.name for item in items]
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{kind} names must be nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{kind} names must be unique")


def decontaminate_pool(
    sources: Iterable[PoolSource],
    references: Iterable[ReferenceSource],
    output_dir: str | Path,
    *,
    ngram_size: int = 13,
    max_overlap_ratio: float = 0.03,
    min_remaining_records: int = 1000,
) -> dict[str, Any]:
    """Filter a local JSONL pool and atomically publish a deterministic manifest.

    Source records are streamed once; only reference span hashes live in memory. A
    source is excluded if its flagged fraction is strictly above the allowed ratio or
    too few records survive. Excluded sources are still represented in the manifest.
    The output directory must be new so an earlier pool cannot be silently replaced.
    """
    sources, references = list(sources), list(references)
    if not sources or not references:
        raise ValueError("at least one pool source and one evaluation reference are required")
    _check_names(sources, "source")
    _check_names(references, "reference")
    if not isinstance(ngram_size, int) or isinstance(ngram_size, bool) or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer")
    ratio_limit = Decimal(str(max_overlap_ratio))
    if not ratio_limit.is_finite() or not 0 <= ratio_limit <= 1:
        raise ValueError("max_overlap_ratio must be between 0 and 1")
    if (
        not isinstance(min_remaining_records, int)
        or isinstance(min_remaining_records, bool)
        or min_remaining_records < 0
    ):
        raise ValueError("min_remaining_records must be a nonnegative integer")
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"output pool already exists: {output_dir}")
    index, reference_descriptions = _build_reference_index(references, ngram_size)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    source_descriptions = []
    try:
        (pending / "sources").mkdir()
        for source_number, source in enumerate(sources):
            metadata = json.loads(json.dumps(dict(source.metadata), allow_nan=False))
            stats = _JsonlStats(Path(source.path).expanduser().resolve())
            slug = re.sub(r"[^A-Za-z0-9_.-]", "_", source.name).strip(".") or "source"
            relative_output = f"sources/{source_number:04d}-{slug[:80]}.jsonl"
            output_path = pending / relative_output
            flagged = 0
            candidate_records = 0
            output_digest = hashlib.sha256()
            output_bytes = 0
            available_fields: set[str] = set()
            with output_path.open("wb") as target:
                for _, record, raw in _jsonl_records(stats):
                    available_fields.update(record)
                    if any(value in index for value in iter_record_hashes(record, ngram_size)):
                        flagged += 1
                        continue
                    encoded = raw if raw.endswith(b"\n") else raw + b"\n"
                    target.write(encoded)
                    output_digest.update(encoded)
                    output_bytes += len(encoded)
                    candidate_records += 1
            reasons = []
            if Decimal(flagged) > ratio_limit * stats.records:
                reasons.append("overlap_ratio_above_max")
            if candidate_records < min_remaining_records:
                reasons.append("fewer_than_min_remaining_records")
            if reasons:
                output_path.unlink()
            source_descriptions.append(
                {
                    "name": source.name,
                    "metadata": metadata,
                    "available_fields": sorted(available_fields),
                    "input": stats.descriptor(),
                    "flagged_records": flagged,
                    "overlap_ratio": flagged / stats.records if stats.records else 0.0,
                    "candidate_records": candidate_records,
                    "excluded": bool(reasons),
                    "exclusion_reasons": reasons,
                    "retained_records": 0 if reasons else candidate_records,
                    "output": None
                    if reasons
                    else {
                        "path": relative_output,
                        "sha256": output_digest.hexdigest(),
                        "bytes": output_bytes,
                        "records": candidate_records,
                    },
                }
            )
        manifest = {
            "schema_version": 1,
            "protocol": "DataOS PTB candidate-pool decontamination; Appendix B.1.3",
            "rules": {
                "text_fields": "all recursive string values; sorted object keys; array order",
                "normalization": "lowercase; Unicode non-word characters to spaces; collapse whitespace",
                "ngram_size": ngram_size,
                "short_records": "hash complete normalized text when nonempty and shorter than ngram_size",
                "hash_algorithm": "BLAKE2b, 64 bits; UTF-8 space-joined tokens",
                "record_exclusion": "any hash matches any evaluation reference",
                "max_overlap_ratio": float(ratio_limit),
                "source_overlap_comparison": "strictly greater than max_overlap_ratio",
                "min_remaining_records": min_remaining_records,
            },
            "references": reference_descriptions,
            "unique_reference_hashes": len(index),
            "sources": source_descriptions,
            "totals": {
                "input_sources": len(sources),
                "retained_sources": sum(not row["excluded"] for row in source_descriptions),
                "input_records": sum(row["input"]["records"] for row in source_descriptions),
                "flagged_records": sum(row["flagged_records"] for row in source_descriptions),
                "retained_records": sum(row["retained_records"] for row in source_descriptions),
            },
        }
        atomic_write_json(pending / "manifest.json", manifest)
        pending.rename(output_dir)
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    return manifest


def _named_path(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=JSONL_PATH")
    return name, Path(path)


def _manifest_sources(path: Path) -> list[PoolSource]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    sources = []
    for source in payload["sources"]:
        source_path = Path(source["path"]).expanduser()
        if not source_path.is_absolute():
            source_path = path.parent / source_path
        metadata = {key: value for key, value in source.items() if key not in {"name", "path"}}
        sources.append(PoolSource(source["name"], source_path, metadata))
    return sources


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="append", required=True, type=_named_path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--source", action="append", type=_named_path)
    selection.add_argument("--pool-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ngram-size", type=int, default=13)
    parser.add_argument("--max-overlap-ratio", type=float, default=0.03)
    parser.add_argument("--min-remaining-records", type=int, default=1000)
    args = parser.parse_args(argv)
    sources = (
        _manifest_sources(args.pool_manifest)
        if args.pool_manifest
        else [PoolSource(name, path) for name, path in args.source]
    )
    manifest = decontaminate_pool(
        sources,
        [ReferenceSource(name, path) for name, path in args.reference],
        args.output,
        ngram_size=args.ngram_size,
        max_overlap_ratio=args.max_overlap_ratio,
        min_remaining_records=args.min_remaining_records,
    )
    print(
        json.dumps({"manifest": str(args.output.resolve() / "manifest.json"), **manifest["totals"]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
