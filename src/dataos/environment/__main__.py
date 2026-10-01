"""JSON CLI for role access: ``python -m dataos.environment --root PATH ...``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataos.environment import EnvironmentStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Versioned DataOS environment records")
    parser.add_argument("--root", required=True, help="Directory for environment.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)

    register = commands.add_parser("register", help="Register or revise an immutable description")
    register.add_argument("object_id")
    register.add_argument("kind")
    payload = register.add_mutually_exclusive_group(required=True)
    payload.add_argument("--payload", type=Path, help="Path to a JSON object")
    payload.add_argument("--json", help="A JSON object")
    register.add_argument("--storage-uri")
    register.add_argument("--producer-ref")
    register.add_argument("--parent-ref")
    register.add_argument("--reuse", action="append", default=[])

    associate = commands.add_parser("associate", help="Link an outcome to a recorded dependency")
    associate.add_argument("source_ref")
    associate.add_argument("target_ref")
    associate.add_argument("relation")

    trace = commands.add_parser("trace", help="Follow recorded dependencies")
    trace.add_argument("ref")
    trace.add_argument(
        "--direction", choices=["upstream", "downstream", "both"], default="upstream"
    )
    trace.add_argument("--max-depth", type=int)

    inspect = commands.add_parser("inspect", help="Read a description or native trace segment")
    inspect.add_argument("ref")
    inspect.add_argument("--read-storage", action="store_true")
    inspect.add_argument("--start-line", type=int, default=1)
    inspect.add_argument("--end-line", type=int)
    inspect.add_argument("--max-bytes", type=int, default=262144)

    analyze = commands.add_parser(
        "analyze", help="Compare recorded fields without inventing diagnoses"
    )
    analyze.add_argument("refs", nargs="+")
    analyze.add_argument("--field", action="append", default=[])
    analyze.add_argument("--persist-as", dest="object_id")

    listing = commands.add_parser("list", help="List fixed record versions")
    listing.add_argument("--kind")
    args = parser.parse_args(argv)
    store = EnvironmentStore(args.root)
    try:
        match args.command:
            case "register":
                raw = args.payload.read_text(encoding="utf-8") if args.payload else args.json
                payload_value = json.loads(raw)
                if not isinstance(payload_value, dict):
                    raise ValueError("Registration payload must be a JSON object")
                result = store.register(
                    args.object_id,
                    args.kind,
                    payload_value,
                    storage_uri=args.storage_uri,
                    producer_ref=args.producer_ref,
                    parent_ref=args.parent_ref,
                    reused_from=args.reuse,
                ).to_dict()
            case "associate":
                result = store.associate(args.source_ref, args.target_ref, args.relation).to_dict()
            case "trace":
                result = store.trace(args.ref, direction=args.direction, max_depth=args.max_depth)
            case "inspect":
                result = store.inspect(
                    args.ref,
                    read_storage=args.read_storage,
                    start_line=args.start_line,
                    end_line=args.end_line,
                    max_bytes=args.max_bytes,
                )
            case "analyze":
                result = store.analyze(args.refs, fields=args.field, object_id=args.object_id)
            case "list":
                result = {
                    "records": [item.to_dict() for item in store.list_records(kind=args.kind)]
                }
            case _:
                raise ValueError(f"Unknown command: {args.command}")
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
