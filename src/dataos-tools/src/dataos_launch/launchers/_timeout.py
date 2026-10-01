"""Portable local-job watchdog; invoked as a script without package dependencies."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from contextlib import suppress


def _stop_group(process: subprocess.Popen) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # The command may have exited while leaving descendants that ignored TERM.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run(command: list[str], timeout_s: float) -> int:
    process = subprocess.Popen(command, start_new_session=True)

    def cancelled(signum, _frame):
        _stop_group(process)
        raise SystemExit(128 + signum)

    previous = {
        signum: signal.signal(signum, cancelled) for signum in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        try:
            code = process.wait(timeout=timeout_s if timeout_s > 0 else None)
        except subprocess.TimeoutExpired:
            return 124
        return code if code >= 0 else 128 - code
    finally:
        _stop_group(process)
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[2:], float(sys.argv[1])))
