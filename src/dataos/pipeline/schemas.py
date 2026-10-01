"""Versioned plan and handoff contracts for the Pipeline Layer (paper Appendix A.2).

Plans describe intended work. Execution and diagnostic records describe observations,
and selection decisions describe an interpretation of those observations. References
always identify a fixed version in the Environment Data Layer; filesystem locations
are separate access metadata and never stand in for a component version.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")]
Reference = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*@v[1-9][0-9]*$")]
Text = Annotated[str, Field(min_length=1)]
Component = Literal["data", "model", "harness"]
Role = Literal["leader", "evolver", "worker", "maintainer"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Plan(Contract):
    id: Identifier
    version: int = Field(default=1, ge=1, strict=True)
    objective: Text
    constraints: dict[str, Any] = Field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"{self.id}@v{self.version}"


class ComponentRefs(Contract):
    data: Reference
    model: Reference
    harness: Reference


class OperationSpec(Contract):
    id: Identifier
    operator: Text
    parameters: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[Identifier] = Field(default_factory=list)
    input_refs: list[Reference] = Field(default_factory=list)
    expected_outputs: list[Text] = Field(default_factory=list)


class DataSpec(Contract):
    source_refs: list[Reference] = Field(default_factory=list)
    selection: dict[str, Any] = Field(default_factory=dict)
    operations: list[OperationSpec] = Field(default_factory=list)
    output_format: Text = "task-defined"
    expected_outputs: list[Text] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_dependencies(self) -> DataSpec:
        ids = [op.id for op in self.operations]
        if len(ids) != len(set(ids)):
            raise ValueError("data operation ids must be unique")
        available: set[str] = set()
        for operation in self.operations:
            if not set(operation.depends_on) <= available:
                raise ValueError("operation dependencies must name preceding data operations")
            available.add(operation.id)
        return self


class TrainingSpec(Contract):
    starting_checkpoint_ref: Reference
    starting_checkpoint_location: str | None = None
    training_data_refs: list[Reference] = Field(default_factory=list)
    data_from_task: bool = True
    method: Text = "task-defined"
    objective: Text = "task-defined"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    backend: Text = "task-defined"
    compute: dict[str, Any] = Field(default_factory=dict)
    expected_outputs: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_training_data_source(self) -> TrainingSpec:
        if not self.data_from_task and not self.training_data_refs:
            raise ValueError("training reuse requires existing training data references")
        return self


class EvalSpec(Contract):
    protocol_ref: Reference
    evaluated_artifact_ref: Reference | None = None
    artifact_from_training: bool = True
    dataset_refs: list[Reference] = Field(default_factory=list)
    evaluator: Text = "task-defined"
    inference: dict[str, Any] = Field(default_factory=dict)
    metrics: list[Text] = Field(default_factory=list)
    aggregation: dict[str, Any] = Field(default_factory=dict)
    retained_outputs: list[Text] = Field(default_factory=list)
    settings: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_artifact_source(self) -> EvalSpec:
        if not self.artifact_from_training and self.evaluated_artifact_ref is None:
            raise ValueError("evaluation reuse requires an evaluated artifact reference")
        return self


class TaskPlan(Plan):
    component_refs: ComponentRefs
    data: DataSpec
    training: TrainingSpec
    evaluation: EvalSpec
    expected_observations: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_model_version(self) -> TaskPlan:
        if self.training.starting_checkpoint_ref != self.component_refs.model:
            raise ValueError("training checkpoint must match the declared model component version")
        return self


class AnalysisSpec(Contract):
    question: Text
    source_refs: list[Reference] = Field(min_length=1)
    inspections: list[Text] = Field(default_factory=list)
    computations: list[Text] = Field(default_factory=list)
    expected_observations: list[Text] = Field(min_length=1)


class ComponentChange(Contract):
    component: Component
    description: Text
    operations: list[Text] = Field(min_length=1)
    resource_refs: list[Reference] = Field(default_factory=list)
    expected_artifacts: list[Text] = Field(default_factory=list)
    expected_effect: Text


class HarnessChange(Contract):
    kind: Literal["role_prompt", "operator", "pipeline"]
    path: Text
    description: Text
    content: str | None = None

    @field_validator("path")
    @classmethod
    def check_path(cls, path: str) -> str:
        parsed = PurePosixPath(path)
        if (
            parsed.is_absolute() or ".." in parsed.parts or "\\" in path
            or str(parsed) != path or path == "."
        ):
            raise ValueError("harness paths must be relative repository paths without traversal")
        return path


class RevisionSpec(Contract):
    parent_variant_ref: Reference
    diagnosis_ref: Reference
    supporting_evidence_refs: list[Reference] = Field(min_length=1)
    changes: list[ComponentChange] = Field(min_length=1)
    candidate_task_plan_ref: Reference
    task_overrides: dict[str, Any] = Field(default_factory=dict)
    harness_changes: list[HarnessChange] = Field(default_factory=list)
    reused_refs: list[Reference] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_harness_target(self) -> RevisionSpec:
        if self.harness_changes and not any(c.component == "harness" for c in self.changes):
            raise ValueError("harness edits require a declared harness component change")
        if "eval" in self.task_overrides or "evaluation" in self.task_overrides:
            raise ValueError("revision overrides cannot change the fixed evaluation protocol")
        return self


class DiagnosticObservation(Contract):
    id: Identifier
    description: Text
    expected_effect: Text


class SelectionCriterion(Contract):
    id: Identifier
    kind: Literal["performance", "diagnostic"]
    condition: Text
    observation_ids: list[Identifier] = Field(default_factory=list)
    required: bool = True


class ValidationSpec(Contract):
    task_plan_ref: Reference
    comparison_refs: list[Reference] = Field(min_length=1)
    protocol_ref: Reference
    diagnostic_observations: list[DiagnosticObservation] = Field(min_length=1)
    selection_criteria: list[SelectionCriterion] = Field(min_length=1)

    @model_validator(mode="after")
    def check_criteria(self) -> ValidationSpec:
        comparisons = self.comparison_refs
        if len(comparisons) != len(set(comparisons)):
            raise ValueError("comparison references must be unique")
        ids = [o.id for o in self.diagnostic_observations]
        if len(ids) != len(set(ids)):
            raise ValueError("diagnostic observation ids must be unique")
        criterion_ids = [c.id for c in self.selection_criteria]
        if len(criterion_ids) != len(set(criterion_ids)):
            raise ValueError("selection criterion ids must be unique")
        for criterion in self.selection_criteria:
            if not set(criterion.observation_ids) <= set(ids):
                raise ValueError("selection criterion references an undeclared observation")
            if criterion.kind == "diagnostic" and not criterion.observation_ids:
                raise ValueError("diagnostic criteria must reference declared observations")
        for kind in ("performance", "diagnostic"):
            if not any(c.kind == kind and c.required for c in self.selection_criteria):
                raise ValueError(f"validation requires a mandatory {kind} criterion")
        return self


class EvolutionPlan(Plan):
    analysis: AnalysisSpec
    revision: RevisionSpec | None = None
    validation: ValidationSpec | None = None

    @model_validator(mode="after")
    def check_revision_validation(self) -> EvolutionPlan:
        if (self.revision is None) != (self.validation is None):
            raise ValueError("complete revision and validation specifications together")
        if self.revision and self.validation:
            if self.revision.candidate_task_plan_ref != self.validation.task_plan_ref:
                raise ValueError("revision and validation must reference the same candidate Task Plan")
        return self


class RegistrationRequest(Contract):
    object_id: Identifier
    kind: Text
    metadata: dict[str, Any] = Field(default_factory=dict)
    access_uri: str | None = None
    source_refs: list[Reference] = Field(default_factory=list)


class RegistrationSpec(Contract):
    objects: list[RegistrationRequest] = Field(default_factory=list)


class AssociationRequest(Contract):
    source_ref: Reference
    target_ref: Reference
    relation: Text
    axis: Literal["horizontal", "vertical"]


class AssociationSpec(Contract):
    links: list[AssociationRequest] = Field(default_factory=list)


class ComponentVersionRequest(Contract):
    component: Component
    object_id: Identifier
    parent_ref: Reference
    modification_execution_ref: Reference
    reused_from_refs: list[Reference] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_parent_identity(self) -> ComponentVersionRequest:
        if self.parent_ref.rsplit("@v", 1)[0] != self.object_id:
            raise ValueError("a component version parent must belong to the same object")
        return self


class VersioningSpec(Contract):
    components: list[ComponentVersionRequest] = Field(default_factory=list)


class MaintenancePlan(Plan):
    registration: RegistrationSpec
    association: AssociationSpec
    versioning: VersioningSpec


class ExecutionAllocation(Contract):
    """Runtime allocation assigned after the executable Task Plan is frozen."""

    iteration: int | None = Field(default=None, ge=1, strict=True)
    suite_target: Text | None = None
    suite_target_state: Text | None = None


class Handoff(Contract):
    plan_ref: Reference
    operation: Literal[
        "execute_task", "analyze", "implement_and_validate", "apply_decision", "maintain"
    ]
    from_role: Role
    to_role: Role
    input_refs: list[Reference] = Field(default_factory=list)
    decision_ref: Reference | None = None
    evolution_plan_ref: Reference | None = None
    execution_allocation: ExecutionAllocation = Field(default_factory=ExecutionAllocation)

    @model_validator(mode="after")
    def check_receiver(self) -> Handoff:
        receiver = {
            "execute_task": "worker",
            "analyze": "evolver",
            "implement_and_validate": "worker",
            "apply_decision": "worker",
            "maintain": "maintainer",
        }[self.operation]
        if self.to_role != receiver:
            raise ValueError(f"{self.operation} must be handed to the {receiver}")
        if self.operation == "apply_decision" and self.decision_ref is None:
            raise ValueError("applying a decision requires its fixed decision reference")
        if self.operation == "implement_and_validate" and self.evolution_plan_ref is None:
            raise ValueError("candidate execution requires its fixed Evolution Plan reference")
        if self.operation != "apply_decision" and self.decision_ref is not None:
            raise ValueError("only decision application can declare a decision reference")
        if self.operation not in {"implement_and_validate", "apply_decision"} and (
            self.evolution_plan_ref is not None
        ):
            raise ValueError("an Evolution Plan reference belongs to candidate work or application")
        if self.operation == "apply_decision" and self.evolution_plan_ref not in {None, self.plan_ref}:
            raise ValueError("decision application must preserve its originating Evolution Plan")
        sender = {"execute_task": "leader", "analyze": "leader",
                  "implement_and_validate": "evolver", "apply_decision": "evolver"}
        if self.operation in sender and self.from_role != sender[self.operation]:
            raise ValueError(f"{self.operation} must originate from the {sender[self.operation]}")
        return self


class ExecutionRecord(Contract):
    plan_ref: Reference
    handoff_ref: Reference | None = None
    status: Literal["completed", "failed", "partial", "cancelled"]
    actual_component_refs: ComponentRefs | None = None
    actual_input_refs: list[Reference] = Field(default_factory=list)
    actual_output_refs: list[Reference] = Field(default_factory=list)
    actual_operations: list[dict[str, Any]] = Field(default_factory=list)
    observation_refs: list[Reference] = Field(default_factory=list)
    configuration_refs: list[Reference] = Field(default_factory=list)
    agent_invocation_refs: list[Reference] = Field(default_factory=list)
    missing_provenance: list[Text] = Field(default_factory=list)
    report: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_missing_components(self) -> ExecutionRecord:
        if self.actual_component_refs is None and not self.missing_provenance:
            raise ValueError("unreported actual components require explicit missing provenance")
        if self.report.get("plan_ref") not in {None, self.plan_ref}:
            raise ValueError("actual report must preserve its originating Task Plan reference")
        return self


class DiagnosticResult(Contract):
    analysis_plan_ref: Reference
    responsible_component: Component
    responsible_operation: str | None = None
    explanation: Text
    observation_refs: list[Reference] = Field(min_length=1)
    limitations: list[Text] = Field(default_factory=list)
    # Diagnostic reasoning is an interpretation, rather than a claim of causal proof.
    interpretation: Literal["hypothesis", "supported_association"] = "hypothesis"


class CriterionResult(Contract):
    criterion_id: Identifier
    status: Literal["pass", "fail", "unresolved"]
    observation_refs: list[Reference] = Field(default_factory=list)
    explanation: Text


class EvolutionDecision(Contract):
    plan_ref: Reference
    outcome: Literal["adopt", "retain"]
    candidate_variant_ref: Reference | None = None
    retained_variant_ref: Reference
    comparison_refs: list[Reference] = Field(min_length=1)
    protocol_ref: Reference
    evaluation_refs: list[Reference] = Field(default_factory=list)
    criterion_results: list[CriterionResult] = Field(default_factory=list)
    explanation: Text


def validate_decision(plan: EvolutionPlan, decision: EvolutionDecision) -> EvolutionDecision:
    """Check selection against the criteria frozen before candidate execution.

    Evidence references must additionally be resolved by the Environment Data Layer.
    A diagnostic interpretation can support a selection; this check does not turn
    referenced observations into causal proof.
    """
    validation = plan.validation
    if validation is None or plan.revision is None:
        raise ValueError("an analysis-only plan cannot produce an adoption decision")
    if decision.plan_ref != plan.ref:
        raise ValueError("decision must identify the executed Evolution Plan version")
    if decision.protocol_ref != validation.protocol_ref:
        raise ValueError("decision changed the declared evaluation protocol")
    if (
        len(decision.comparison_refs) != len(set(decision.comparison_refs))
        or set(decision.comparison_refs) != set(validation.comparison_refs)
    ):
        raise ValueError("decision changed the declared comparison references")
    criteria = {c.id: c for c in validation.selection_criteria}
    results = {r.criterion_id: r for r in decision.criterion_results}
    if len(results) != len(decision.criterion_results):
        raise ValueError("criterion results must have unique ids")
    if not set(results) <= set(criteria):
        raise ValueError("decision assessed an undeclared selection criterion")
    if decision.outcome == "adopt":
        if decision.candidate_variant_ref is None:
            raise ValueError("adoption requires a realized candidate variant reference")
        if decision.retained_variant_ref != decision.candidate_variant_ref:
            raise ValueError("adoption must retain the realized candidate variant")
        if not decision.evaluation_refs:
            raise ValueError("adoption requires evaluation evidence")
        for criterion in criteria.values():
            result = results.get(criterion.id)
            if criterion.required and (
                result is None or result.status != "pass" or not result.observation_refs
            ):
                raise ValueError(f"adoption requires observed passing criterion {criterion.id!r}")
    elif decision.retained_variant_ref != plan.revision.parent_variant_ref:
        raise ValueError("retention must keep the declared parent variant")
    return decision
