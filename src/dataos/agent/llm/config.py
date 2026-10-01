"""Code-agent CLI connection config + the single constructor for a ``CliAgent``.

Connection settings are ambient env, read by the provider CLI itself — never by
DataOS and never from :class:`AutoRunConfig`:

  - the CLI's own account login (no API key), or
  - its endpoint env vars (e.g. ``ANTHROPIC_BASE_URL`` + ``ANTHROPIC_AUTH_TOKEN``).

So the only settings this layer owns are the *provider*, the *model* and the
per-role *step budget*, taken from the run's :class:`AutoRunConfig` here. Routing
every role through :func:`build_agent` guarantees the leader and the execution
workers build the same backend the same way.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from dataos_agent import context_filename

from dataos.agent.llm.cli_agent import CliAgent
from dataos.agent.naming import canonical_role

if TYPE_CHECKING:
    from dataos.agent.config import AutoRunConfig

# Each run and role has a private working directory outside the source checkout.
# Role context files, sessions and working memory are isolated; CLI login settings stay shared.
_AGENT_ROOT = Path.home() / ".cache" / "dataos-agent"


def role_cwd(project_id: str, role: str) -> str:
    """The working directory for one role of one run.

    Deterministic, so it is the same directory on a later call and after a process restart. It is
    the ONLY isolation this layer does: the CLI's own config root stays shared with the host,
    because that root holds an OAuth credential with a single-use refresh token which cannot be
    replicated across concurrent runs (see ``dataos_agent._home``)."""
    role = canonical_role(role)
    cwd = _AGENT_ROOT / project_id / role / "cwd"
    cwd.mkdir(parents=True, exist_ok=True)
    return str(cwd)


def resumed_workspace(
    cfg: "AutoRunConfig", role: str, session_id: str, *,
    saved_workspace: str | None = None, legacy_role: str | None = None,
) -> str | None:
    """Locate the original native session cwd before refreshing its context file.

    Codex resumes retain their recorded cwd. Only read session metadata, never credentials
    or conversation bodies. Older records can also use the existing per-role cache directory.
    An unknown cwd returns None so the caller can continue persistent state in a fresh session.
    """
    if cfg.agent_provider == "codex":
        sessions = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "sessions"
        if sessions.is_dir():
            for path in sessions.rglob("*.jsonl"):
                if session_id not in path.name:
                    continue
                try:
                    with path.open(encoding="utf-8") as stream:
                        metadata = json.loads(stream.readline())
                    payload = metadata.get("payload") or {}
                    cwd = payload.get("cwd")
                    if (metadata.get("type") == "session_meta"
                        and payload.get("id") == session_id):
                        # A known unavailable cwd cannot be replaced for native Codex resume.
                        return cwd if (isinstance(cwd, str) and Path(cwd).is_absolute()
                                       and Path(cwd).is_dir()) else None
                except (OSError, ValueError, AttributeError):
                    continue
    if isinstance(saved_workspace, str):
        path = Path(saved_workspace)
        if path.is_absolute() and path.is_dir():
            return str(path)
    directory_role = legacy_role or canonical_role(role)
    path = _AGENT_ROOT / cfg.project_id / directory_role / "cwd"
    return str(path) if path.is_dir() else None


def build_agent(
    cfg: "AutoRunConfig",
    *,
    role: str,
    instructions: str,
    max_steps: int | None = None,
    transcript: str | None = None,
    operation: str | None = None,
    workspace: str | None = None,
) -> CliAgent:
    """Build the ``CliAgent`` for a role.

    ``provider``/``model`` always come from ``cfg.agent_provider`` /
    ``cfg.agent_model`` (``None`` model -> the CLI's default model). ``max_steps``
    defaults to ``cfg.max_steps``; callers that need a bigger turn budget
    (execution workers) pass their own. ``transcript`` is the JSONL
    run-record path (tee'd neutral events) when activity should be persisted.

    ``instructions`` is the role's high-level prompt. It is written into the role's cwd
    as the CLI's own global context file (``AGENTS.md`` / ``CLAUDE.md`` / ``QWEN.md``), so
    it rides that CLI's native channel — re-injected on every resume, never part of the
    compactable conversation — instead of being prepended to each turn's prompt. Rewritten
    unconditionally: the prompt source may have changed since the last run.
    """
    if role == "investigator":
        operation = operation or "recon"
    role = canonical_role(role)
    operation_instructions = instructions if operation else None
    cwd = workspace or role_cwd(cfg.project_id, role)
    Path(cwd).mkdir(parents=True, exist_ok=True)
    ctx_name = context_filename(cfg.agent_provider)
    if instructions and ctx_name:
        (Path(cwd) / ctx_name).write_text(instructions, encoding="utf-8")
        instructions = ""  # delivered as the context file; don't also send it per turn
    account = getattr(cfg, "wall_clock_account", None)
    return CliAgent(
        instructions=instructions,
        workspace=cwd,
        provider=cfg.agent_provider,
        model=cfg.agent_model,
        max_steps=cfg.max_steps if max_steps is None else max_steps,
        transcript=transcript,
        effort=cfg.agent_effort,
        idle_timeout=cfg.agent_idle_timeout_s or None,  # 0/None disables the watchdog
        harness_root=getattr(cfg, "harness_root", None),
        harness_ref=getattr(cfg, "invocation_harness_ref", None) if role == "worker" else None,
        environment_root=getattr(cfg, "environment_root", None),
        role=role,
        operation=operation,
        operation_instructions=operation_instructions,
        plan_ref=getattr(cfg, "invocation_plan_ref", None),
        deadline=getattr(cfg, "agent_deadline", None),
        deadline_reader=account.read_deadline if account is not None else None,
        invocation_facts={
            "project_id": cfg.project_id,
            "runtime_config_path": getattr(cfg, "runtime_config_path", None),
            "target_bench": getattr(cfg, "target_bench", None),
            "root_model": getattr(cfg, "h100_base_model", None) or getattr(cfg, "base_model_id", None),
            "task": (getattr(cfg, "runtime_config", {}) or {}).get("task", "posttrainbench"),
            "environment_root": getattr(cfg, "environment_root", None),
            "budget": cfg.budget.as_dict() if getattr(cfg, "budget", None) else None,
        },
    )
