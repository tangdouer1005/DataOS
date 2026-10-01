"""Run configuration for the autonomous loop.

``Criterion`` / ``Budget`` are the persisted stop-policy (written into project.json
via ``Project.set_goal`` so a killed run can read them back on resume). ``AutoRunConfig``
bundles the execution settings for one ``run_auto`` call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PTB_WALL_CLOCK_S = 10 * 3600  # PostTrainBench: 10h / 1 GPU per (base, bench) — the single stop condition


@dataclass
class Criterion:
    """Stop condition #1 — bench score target.

    ``metric == "score"`` → the headline ``study.summary()["best"]["score"]``
    (macro-average for a suite). A bench name → that per-task score on the best
    experiment (best-effort; falls back to never-met if unavailable).
    """

    metric: str = "score"
    threshold: float | None = None
    direction: str = "max"  # "max" | "min"

    def as_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "threshold": self.threshold, "direction": self.direction}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Criterion":
        d = d or {}
        return cls(
            metric=d.get("metric", "score"),
            threshold=d.get("threshold"),
            direction=d.get("direction", "max"),
        )


@dataclass
class Budget:
    """Task-selected run budget.

    PostTrainBench sets ``max_wall_clock_s``; iteration-limited tasks such as
    Curation-Bench set ``max_rounds``. Production run configs select exactly one.
    """

    max_rounds: int | None = None
    max_wall_clock_s: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"max_rounds": self.max_rounds, "max_wall_clock_s": self.max_wall_clock_s}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Budget":
        d = d or {}
        return cls(max_rounds=d.get("max_rounds"), max_wall_clock_s=d.get("max_wall_clock_s"))


@dataclass
class AutoRunConfig:
    """Everything one autonomous run needs.

    The task contract selects a wall-clock or iteration budget (the default remains
    PTB's 10h wall-clock protocol);
    ``criterion`` is only the eval target/metric for historical summaries,
    NOT a stop condition."""

    project_id: str
    instruct: str = ""
    goal: str = ""
    scenario: str = "generic"

    criterion: Criterion = field(default_factory=Criterion)
    budget: Budget = field(default_factory=lambda: Budget(max_wall_clock_s=PTB_WALL_CLOCK_S))

    # execution
    workspace: str = "workspace"
    poll_interval_s: float = 10.0

    # LLM backend
    backend: str = "cli"  # a code-agent CLI via dataos_agent
    agent_provider: str = "kimi"  # dataos_agent registry name: kimi | claude | qwen | ...
    agent_model: str | None = None  # all four roles; None = the CLI's own default model
    agent_effort: str | None = None  # thinking level (claude: low/medium/high/xhigh/max)
    # stall watchdog: kill + resume a CLI agent after Ns of stdout silence (0/None disables)
    agent_idle_timeout_s: float = 1800.0
    max_steps: int = 12

    # data / eval
    eval_cfg: dict | None = None  # evaluation is selected by the frozen task protocol
    ptb_profile: str = "formal"  # PostTrainBench limit profile: "formal" | "smoke"
    eval_limit: int | None = None  # eval size: -1 full benchmark; -2 auto (agent picks); N subset
    target_bench: str | None = None  # PTB single-bench target (per-(base,bench)); None = 7-suite
    monitor_port: int = 8765  # live-monitor HTTP port (host-side infra fact; 0 disables)

    runtime_config: dict = field(default_factory=dict)  # cluster paths/envs injected into workers
    runtime_config_path: str | None = None  # provenance for runtime_config when loaded from disk
    h100_base_model: str | None = None  # exec-host -Base model path (e.g. <hf_cache>/hub/Qwen3-1.7B-Base)
    base_model_id: str | None = None  # logical HF id for the downstream local eval

    # Invocation state derived by the coordinator; these are not run-JSON strategy knobs.
    harness_root: str | None = field(default=None, init=False, repr=False)
    environment_root: str | None = field(default=None, init=False, repr=False)
    invocation_plan_ref: str | None = field(default=None, init=False, repr=False)
    invocation_harness_ref: str | None = field(default=None, init=False, repr=False)
    agent_deadline: float | None = field(default=None, init=False, repr=False)
    wall_clock_account: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.backend != "cli":
            raise ValueError(f"unknown backend {self.backend!r}; use 'cli'")
