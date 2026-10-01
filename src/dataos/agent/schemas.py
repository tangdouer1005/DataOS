"""Structured-output contracts for the agentic main loop.

The leader is a Claude Code dialog. It proposes exactly one next experiment
plan at a time, then reviews the completed report. Python owns validation and
state mutation: a JSON reply becomes durable tree state only after it validates
against these models and repository-side invariants.
"""

from __future__ import annotations

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class ExperimentPlan(BaseModel):
    """The leader's next experiment plan.

    The agent chooses a parent node and executable data/train knobs. Code generates
    the child node id, injects the parent model path, freezes eval, and writes state.
    """

    model_config = ConfigDict(extra="forbid")

    parent_node_id: str = Field(description="existing tree node to continue training from")
    name: str = Field(description="short experiment name, unique within this project")
    hypothesis: str = Field(description="what this child experiment is testing")
    estimated_hours: float | None = Field(
        default=None,
        description="rough wall-clock estimate for the full data/train/eval experiment",
    )
    data: dict = Field(
        default_factory=dict,
        description="executable fixed-pool data recipe: sources plus operator pipeline",
    )
    train: dict = Field(
        default_factory=dict,
        description="SFT hyperparameters; do not include model_name_or_path",
    )
    eval_limit: int | None = Field(
        default=None,
        description="eval size for THIS experiment: -1 = full frozen benchmark, or a "
        "positive subset size no smaller than eval_policy.probe_floor. REQUIRED when the run's "
        "eval mode is auto — exploration probe -> a subset at or above the floor; a "
        "candidate-best confirmation -> -1 (full). Ignored in fixed-limit runs.",
    )
    expected_signal: str = Field(
        default="",
        description="the concrete outcome that would confirm the hypothesis, in numbers where "
        "you can — the review of this node is shown this prediction next to what actually "
        "happened, so state something that can turn out wrong",
    )
    worker_brief: str = Field(
        default="",
        validation_alias=AliasChoices("worker_brief", "subagent_brief"),
        description="only what data/train cannot already say: the intent behind this recipe, and "
        "any judgement call the worker has to make. Do not restate the recipe values",
    )


class EvolutionIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)


class TaskSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_node_id: str = Field(min_length=1)
    evaluation_ref: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class ReviewOut(BaseModel):
    """The leader's interpretation of one completed node."""

    model_config = ConfigDict(extra="forbid")

    interpretation: str = Field(description="what the report means, grounded in metrics/logs")
    lesson: str = Field(default="", description="what this node teaches the future search")
    recommendation_for_future_growth: str = Field(
        default="",
        description="a concrete hint for later parent/plan choices",
    )
    evolution_issue: EvolutionIssue | None = Field(
        default=None,
        description="Concrete limitation, evidence references and objective to hand to the Evolver",
    )
    task_output_selection: TaskSelection | None = Field(
        default=None,
        description="Current eligible task checkpoint selection, separate from system adoption",
    )
