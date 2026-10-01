"""Adapt the existing executable task specification into a versioned Task Plan."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from .schemas import ComponentRefs, DataSpec, EvalSpec, OperationSpec, TaskPlan, TrainingSpec


def task_from_experiment(
    spec: Mapping[str, Any],
    *,
    plan_id: str,
    eval_protocol_ref: str,
    component_refs: ComponentRefs | Mapping[str, str],
    source_refs: Sequence[str] = (),
    version: int = 1,
    objective: str | None = None,
    constraints: Mapping[str, Any] | None = None,
) -> TaskPlan:
    """Retain executable settings, while identifying fixed component and eval versions.

    ``spec`` is the existing data/train/eval worker input. Paths are access metadata;
    caller-supplied refs identify versions registered in the environment store. Expected
    output descriptions are deliberately not registered artifact references.
    """
    components = ComponentRefs.model_validate(component_refs)
    data = deepcopy(dict(spec.get("data") or {}))
    train = deepcopy(dict(spec.get("train") or {}))
    evaluation = deepcopy(dict(spec.get("eval") or {}))
    initial_model = spec.get("init_model") or train.pop("model_name_or_path", None)
    train.pop("model_name_or_path", None)
    operations = []
    for index, row in enumerate(data.get("recipe") or []):
        if not isinstance(row, dict) or not row.get("op"):
            raise ValueError("each executable recipe step requires an operator name")
        operations.append(
            OperationSpec(
                id=f"data-{index:04d}",
                operator=row["op"],
                parameters=deepcopy(row.get("params") or {}),
                depends_on=[f"data-{index - 1:04d}"] if index else [],
            )
        )
    eval_limit = spec.get("eval_limit")
    if eval_limit is not None:
        evaluation["limit"] = eval_limit
    task_constraints = dict(constraints or {})
    for key in ("iteration", "max_iterations", "suite_target", "suite_target_state"):
        if spec.get(key) is not None:
            task_constraints[key] = deepcopy(spec[key])
    expected = spec.get("expected_signal")
    return TaskPlan(
        id=plan_id,
        version=version,
        objective=objective or spec.get("hypothesis") or str(spec.get("name") or plan_id),
        constraints=task_constraints,
        component_refs=components,
        data=DataSpec(
            source_refs=list(source_refs) or [components.data],
            selection={
                key: deepcopy(data[key])
                for key in ("sources", "fields", "subset")
                if key in data
            },
            operations=operations,
            output_format=data.get("output_format") or "task-defined",
            settings=data,
        ),
        training=TrainingSpec(
            starting_checkpoint_ref=components.model,
            starting_checkpoint_location=initial_model,
            method=train.get("finetuning_type") or train.get("method") or "task-defined",
            objective=train.get("stage") or train.get("objective") or "task-defined",
            hyperparameters=train,
            backend=train.get("backend") or "task-defined",
        ),
        evaluation=EvalSpec(
            protocol_ref=eval_protocol_ref,
            evaluator=evaluation.get("provider") or evaluation.get("driver") or "task-defined",
            inference={"limit": eval_limit} if eval_limit is not None else {},
            settings=evaluation,
        ),
        expected_observations=[expected] if expected else [],
    )
