"""Construct the agent for a role — the single place that knows about backend choice.

Roles: ``leader`` (task planning and output selection), ``evolver`` (system diagnosis and
revision), ``worker`` (task, diagnostic and revision execution), and ``maintainer``
(registration, association and versioning). Reconnaissance is a Worker operation.

- ``backend == "cli"`` → a code-agent CLI (claude / kimi / qwen ..., chosen by
  ``cfg.agent_provider``) via dataos_agent, using the CLI's own local login — NO API
  key. See :mod:`dataos.agent.llm.cli_agent` and :func:`dataos.agent.llm.config.build_agent`.
"""

from __future__ import annotations

from pathlib import Path

from dataos import prompt as _prompt

from .config import AutoRunConfig
from .llm.config import build_agent
from .naming import canonical_role


# Role -> the ORDER its context blocks compose in. Every block lives in
# src/dataos/prompt/<role>/context/ and belongs to exactly ONE role: a block shared by two
# roles has to be written to serve both, so neither gets the sharpest version. Membership is
# the directory's business; this table only fixes
# the order, which is a real decision — the hardest constraints go first, domain knowledge
# last, because a long context file buries whatever trails it.
_BLOCKS = {
    "leader": (
        "leader/context/role",
        "leader/context/search_discipline",
        "leader/context/operator_selection",
    ),
    "worker": (
        "worker/context/role",
        "worker/context/operator_use",
        "worker/context/operator_custom",
        "worker/context/training",
        "worker/context/cluster_discipline",
        "worker/context/eval_contract",
        "worker/context/report_contract",
        "worker/context/failure_diagnosis",
    ),
    "evolver": ("evolver/context/role",),
    "maintainer": ("maintainer/context/role",),
}

_WORKER_RECON_BLOCKS = tuple(
    f"worker/recon/context/{block}"
    for block in ("role", "pool_survey", "cluster_discipline", "eval_contract")
)


def prompt_facts(cfg: AutoRunConfig) -> dict:
    """The run-level facts a CONTEXT template may reference — and the only ones it may.

    A context block is written once per run into the CLI's context file, so it can only
    carry values that hold for the whole run. Anything that changes between turns
    (parent model, remaining minutes, the experiment's recipe) belongs in a turn template.
    The returned keys define the context templates' run-level facts."""
    # Optional run facts use the same defaults across all four roles.
    budget = getattr(cfg, "budget", None)
    budget_h = (getattr(budget, "max_wall_clock_s", None) or 0) / 3600 or 10
    budget_hours = int(budget_h) if budget_h == int(budget_h) else round(budget_h, 1)
    runtime = getattr(cfg, "runtime_config", None) or {}
    gres = str((runtime.get("cluster") or {}).get("gres", "gpu:1"))
    try:
        gpus = int(gres.rsplit(":", 1)[-1])
    except ValueError:
        gpus = 1
    # the eval policy as a NAME, so a context block can carry only the branch that applies
    # instead of explaining every mode and its magic number. Mirrors loop._effective_eval_limit.
    limit = getattr(cfg, "eval_limit", None) or (
        20 if getattr(cfg, "ptb_profile", "") == "smoke" else 200
    )
    cluster = runtime.get("cluster") or {}
    qos = cluster.get("qos")
    return {
        "runtime_config_path": getattr(cfg, "runtime_config_path", None),
        "budget_hours": budget_hours,
        "budget_iterations": getattr(budget, "max_rounds", None),
        "gpus": gpus,
        # Discipline templates combine deployment facts with shared execution constraints.
        "qos": qos,
        # the choice's CONSEQUENCE, resolved here rather than re-derived in prose: only the
        # guarded QOS needs the memory-placeholder + idle-matmul prescription, and an environment
        # that carried both branches as text is what produced two near-identical env files.
        "has_gpu_guard": bool(qos) and qos == cluster.get("guard_qos"),
        "mem_per_gpu_mb": cluster.get("mem_per_gpu_mb") or 125000,
        "cpus_per_gpu": cluster.get("cpus_per_gpu") or 11,
        "gres_required": cluster.get("gres_required") or "gpu:1",
        "node_pool": cluster.get("node_pool") or "",
        "nodes_without_libcuda_link": cluster.get("nodes_without_libcuda_link") or "",
        # the single PTB bench this run optimizes; lets a context block name it instead of
        # carrying prose about benches this run will never touch
        "bench": getattr(cfg, "target_bench", None) or "the target benchmark",
        "eval_mode": "auto" if limit == -2 else ("full" if limit == -1 else "fixed"),
        "eval_limit": limit,
    }


def system_prompt(role: str, cfg: AutoRunConfig, *, operation: str | None = None) -> str:
    """Compose the role's context prompt from src/dataos/prompt/<role>/context/."""
    # Archived callers can still ask for reconnaissance using its former role name.
    if role == "investigator":
        operation = operation or "recon"
    role = canonical_role(role)
    if operation is not None:
        if role != "worker" or operation != "recon":
            raise ValueError(f"unknown operation {operation!r} for role {role!r}")
        return "\n\n".join(
            _prompt.render(block, **prompt_facts(cfg)) for block in _WORKER_RECON_BLOCKS
        )
    from .runtime_compose import task_agent_config

    configured = task_agent_config(cfg).get("context") or {}
    blocks = tuple(configured.get(role) or _BLOCKS[role])
    # Every block gets the same facts: a template that ignores them renders identically, and
    # any block is then free to reference a fact without a special case here.
    facts = prompt_facts(cfg)
    return "\n\n".join(_prompt.render(b, **facts) for b in blocks)


def make_agent(role: str, cfg: AutoRunConfig):
    """Build a Leader, Evolver, Worker or Maintainer agent.

    The role's private cwd comes from ``role_cwd``. Run records are stored under
    ``_agent``, outside the project directory whose subdirectories represent studies."""
    if cfg.backend != "cli":
        raise ValueError(f"unknown backend {cfg.backend!r}; use 'cli'")
    operation = "recon" if role == "investigator" else None
    instructions = system_prompt(role, cfg, operation=operation)
    role = canonical_role(role)
    rec_dir = Path(cfg.workspace) / "_agent" / cfg.project_id / role
    rec_dir.mkdir(parents=True, exist_ok=True)

    # A code-agent CLI with its own local login — no API key handled here.
    return build_agent(
        cfg,
        role=role,
        instructions=instructions,
        operation=operation,
        transcript=str(rec_dir / "transcript.jsonl"),
    )
