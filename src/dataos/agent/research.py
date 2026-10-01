"""Couple task execution and system evolution through maintained environment data.

The existing experiment executor remains the Worker. This coordinator preserves
planned and actual records separately, schedules revision validation as an ordinary
budgeted experiment, and applies a separately recorded Evolver selection decision.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from pathlib import Path

from dataos import prompt
from dataos.core.io import atomic_write_json
from dataos.environment import EnvironmentStore
from dataos.pipeline import (
    ComponentRefs,
    EvolutionDecision,
    EvolutionPlan,
    MaintenancePlan,
    TaskPlan,
    task_from_experiment,
    validate_decision,
)
from .backend import _BLOCKS, make_agent, system_prompt
from .llm.structured import run_structured_dialog
from .schemas import ExperimentPlan, TaskSelection

log = logging.getLogger(__name__)

# The Maintainer describes and links existing facts. These kinds are produced by
# their execution/decision owners; a cited source cannot turn prose into a measurement.
_OWNED_FACT_KINDS = {
    "analysis", "diagnostic", "execution", "evaluation_protocol", "system_variant",
    "task_plan", "evolution_plan", "maintenance_plan", "handoff", "evolution_decision",
    "task_output_selection", "task_endpoint",
    "agent_invocation", "revision_application", "evolution_attempt", "budget_stop",
}
_REALIZED_COMPONENT_KINDS = {"dataset", "model", "harness"}
_OBSERVED_RELATIONS = {
    "evaluates", "actual_input", "actual_component", "actual_harness", "uses_protocol",
    "produced_by", "originating_plan", "originating_handoff",
}


def _owned_fact_kind(kind):
    return kind in _OWNED_FACT_KINDS or kind.endswith("_execution")


class ResearchState:
    def __init__(self, cfg, project_dir: Path, eval_config: dict):
        from dataos.harness import HarnessRegistry

        self.cfg = cfg
        self.project_dir = Path(project_dir)
        self.eval_config = json.loads(json.dumps(eval_config))
        self.store = EnvironmentStore(Path(cfg.workspace) / "_environment" / cfg.project_id)
        self.state_path = self.store.root / "research_state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.harness = HarnessRegistry(self.store.root / "harness")
        self.harness.initialize(
            {role: system_prompt(role, cfg) for role in _BLOCKS},
            {
                role: {
                    "provider": cfg.agent_provider,
                    "model": cfg.agent_model,
                    "effort": cfg.agent_effort,
                    "tools": True,
                }
                for role in _BLOCKS
            },
        )
        cfg.harness_root = str(self.harness.root)
        cfg.environment_root = str(self.store.root)
        protocol = {
            "evaluation": eval_config,
            "task": cfg.runtime_config.get("task", "posttrainbench"),
            "bench": cfg.target_bench,
            "eval_limit": cfg.eval_limit,
        }
        # Pin the actual task assets as well as the resolved evaluator configuration.
        from .runtime_compose import _REPO_ROOT

        task_dir = _REPO_ROOT / "configs" / "tasks" / protocol["task"]
        protocol["assets"] = {
            str(p.relative_to(task_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in task_dir.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        }
        previous = self.store.latest("protocol")
        if previous and previous.payload != protocol:
            raise ValueError("The frozen evaluation/task protocol changed while resuming")
        self.protocol_ref = self.store.register("protocol", "evaluation_protocol", protocol).ref
        initial_data = {
            "location": (cfg.runtime_config.get("paths") or {}).get("fixed_pool"),
            "registration": "initial_resource",
            "missing_provenance": ["pool construction record"],
        }
        initial_model = {
            "location": cfg.h100_base_model or cfg.base_model_id or "base",
            "registration": "initial_resource",
        }
        for identity, payload in (("initial.data", initial_data), ("initial.model", initial_model)):
            existing = self.store.latest(identity)
            if existing and existing.payload != payload:
                raise ValueError("Initial dataset/model resources changed while resuming")
        data = self.store.register("initial.data", "dataset", initial_data)
        model = self.store.register("initial.model", "model", initial_model)
        href = self.register_harness(self.harness.active_ref)
        root = self.store.latest("variant.n0000")
        if root:
            self.root_refs = dict(root.payload["components"])
            if (self.root_refs["data"], self.root_refs["model"]) != (data.ref, model.ref):
                raise ValueError("Initial dataset/model resources changed while resuming")
        else:
            self.root_refs = {"data": data.ref, "model": model.ref, "harness": href}
            root = self.store.register(
                "variant.n0000",
                "system_variant",
                {
                    "components": self.root_refs,
                },
            )
        self.state.setdefault("active_variant_ref", root.ref)
        self.save()

    def save(self):
        atomic_write_json(self.state_path, self.state)

    def register_harness(self, ref):
        manifest = self.harness.manifest(ref)
        reused_from = []
        inheritance_path = self.store.root / "inheritance.json"
        if inheritance_path.is_file():
            inheritance = json.loads(inheritance_path.read_text(encoding="utf-8"))
            inherited_id = inheritance.get("object_id_map", {}).get(ref)
            for source_ref, inherited_ref in inheritance.get("reference_map", {}).items():
                if source_ref.rsplit("@v", 1)[0] != ref:
                    continue
                inherited = self.store.get(inherited_ref)
                if (
                    inherited.object_id != inherited_id
                    or inherited.kind != "harness"
                    or inherited.payload.get("sha256") != manifest["sha256"]
                ):
                    raise ValueError("Inherited harness evidence disagrees with its snapshot")
                reused_from.append(inherited.ref)
        record = self.store.register(ref, "harness", manifest, reused_from=reused_from)
        if manifest.get("parent_ref"):
            parent_ref = self.register_harness(manifest["parent_ref"])
            self.store.associate(record.ref, parent_ref, "revision_of")
        return record.ref

    def context(self):
        return {
            "root": str(self.store.root),
            "protocol_ref": self.protocol_ref,
            "active_variant_ref": self.state["active_variant_ref"],
            "access_command": [
                sys.executable,
                "-m",
                "dataos.environment",
                "--root",
                str(self.store.root),
            ],
            "records": [
                {"ref": r.ref, "kind": r.kind, "storage_uri": r.storage_uri}
                for r in self.store.list_records()[-80:]
            ],
        }

    def components(self, node):
        # A historical task branch can retain its original model/data while using
        # the currently adopted harness; Curation-Bench resets model weights below.
        parent = self.store.latest("variant." + str(node.get("parent") or "n0000"))
        refs = dict(parent.payload["components"] if parent else self.root_refs)
        from .runtime_compose import task_agent_config

        if task_agent_config(self.cfg).get("model_initialization") == "root":
            refs["model"] = self.root_refs["model"]
        refs["harness"] = self.register_harness(
            node.get("candidate_harness_ref") or self.harness.active_ref,
        )
        return refs

    def prepare_task(self, node, spec):
        if node.get("evolution_plan_ref"):
            evolution = EvolutionPlan.model_validate(
                self.store.get(node["evolution_plan_ref"]).payload,
            )
            if evolution.validation is None:
                raise ValueError("An analysis-only Evolution Plan cannot schedule a candidate")
            rec = self.store.get(evolution.validation.task_plan_ref)
            task = TaskPlan.model_validate(rec.payload)
            if task.ref != rec.ref:
                raise ValueError("Candidate Task Plan version disagrees with its fixed reference")
            refs = task.component_refs.model_dump()
            actual = task_from_experiment(
                spec,
                plan_id=task.id,
                version=task.version,
                component_refs=self.components(node),
                eval_protocol_ref=self.protocol_ref,
                source_refs=task.data.source_refs,
                constraints=task.constraints,
            )
            # Official iteration allocation belongs to the invocation handoff. It
            # cannot be assigned until the already-frozen candidate is scheduled.
            for key in ("iteration", "suite_target", "suite_target_state"):
                actual.constraints.pop(key, None)
            if actual.model_dump() != task.model_dump():
                raise ValueError("Executable candidate differs from its declared Task Plan")
        else:
            refs = self.components(node)
            plan_id = "task." + node["id"]
            current = self.store.latest(plan_id)
            task = task_from_experiment(
                spec,
                plan_id=plan_id,
                version=current.version if current else 1,
                component_refs=refs,
                eval_protocol_ref=self.protocol_ref,
                source_refs=[refs["data"]],
                constraints={"frozen_protocol_ref": self.protocol_ref},
            )
            payload = task.model_dump()
            if current and current.payload != payload:
                task.version += 1
                payload = task.model_dump()
            rec = self.store.register(plan_id, "task_plan", payload)
        if rec.ref != task.ref:
            raise ValueError("Task plan version disagrees with the environment record")
        node["task_plan_ref"] = rec.ref
        spec["task_plan_ref"] = rec.ref
        spec["component_refs"] = refs
        spec["environment_data"] = self.context()
        spec["harness_ref"] = node.get("candidate_harness_ref") or self.harness.active_ref
        if node.get("evolution_plan_ref"):
            spec["evolution_plan_ref"] = node["evolution_plan_ref"]
        self.store.associate(rec.ref, self.protocol_ref, "uses_protocol")
        for ref in refs.values():
            self.store.associate(rec.ref, ref, "planned_component")
        handoff = self.store.register(
            "handoff." + node["id"],
            "handoff",
            {
                "plan_ref": rec.ref,
                "operation": "implement_and_validate"
                if node.get("evolution_plan_ref")
                else "execute_task",
                "from_role": "evolver" if node.get("evolution_plan_ref") else "leader",
                "to_role": "worker",
                "input_refs": list(refs.values()),
                **(
                    {"evolution_plan_ref": node["evolution_plan_ref"]}
                    if node.get("evolution_plan_ref")
                    else {}
                ),
                "execution_allocation": {
                    key: spec[key]
                    for key in ("iteration", "suite_target", "suite_target_state")
                    if spec.get(key) is not None
                },
            },
        )
        self.store.associate(handoff.ref, rec.ref, "originating_plan")
        if node.get("evolution_plan_ref"):
            self.store.associate(handoff.ref, node["evolution_plan_ref"], "evolution_plan")
        node["handoff_ref"] = handoff.ref
        spec["handoff_ref"] = handoff.ref
        return rec.ref

    def record_task(self, node, report_path):
        raw = (
            json.loads(Path(report_path).read_text())
            if Path(report_path).exists()
            else {
                "status": "failed",
                "error": "Worker produced no report",
            }
        )
        plan_ref = node["task_plan_ref"]
        task = self.store.get(plan_ref)
        actual = raw.get("actual") or {}
        declared_components = actual.get("component_refs")
        missing = []
        refs = dict(task.payload["component_refs"])
        if declared_components is None:
            missing.append("Worker did not declare actual component version references")
        else:
            resolved = ComponentRefs.model_validate(declared_components).model_dump()
            for ref in resolved.values():
                self.store.get(ref)
            refs = resolved
        execution = self.store.register(
            "execution." + node["id"],
            "execution",
            {
                "plan_ref": plan_ref,
                "handoff_ref": node.get("handoff_ref"),
                "status": raw.get("status", "failed"),
                "actual_component_refs": declared_components,
                "report": raw,
                "missing_provenance": missing,
            },
        )
        self.store.associate(execution.ref, plan_ref, "originating_plan")
        if node.get("handoff_ref"):
            handoff = self.store.get(node["handoff_ref"])
            if handoff.payload["plan_ref"] != plan_ref:
                raise ValueError("Execution handoff identifies a different Task Plan version")
            self.store.associate(execution.ref, handoff.ref, "originating_handoff")
        if declared_components is not None:
            for ref in refs.values():
                self.store.associate(execution.ref, ref, "actual_component")
        stages = raw.get("stages") or {}
        stage_refs = {}
        for name in ("data", "train", "eval", "review"):
            if not isinstance(stages.get(name), dict):
                continue
            details = stages[name]
            configuration = details.get("actual_configuration")
            configuration = configuration if isinstance(configuration, dict) else {}
            actual_protocol = details.get("actual_protocol_ref") or configuration.get(
                "protocol_ref"
            )
            stage_missing = [
                key
                for key in ("actual_inputs", "actual_configuration", "status")
                if key not in details
            ]
            if name == "eval" and not actual_protocol:
                stage_missing.append("actual_protocol_ref")
                missing.append("Evaluation did not attest its actual protocol version")
            stage = self.store.register(
                f"{name}.{node['id']}",
                f"{name}_execution",
                {
                    "plan_ref": plan_ref,
                    "observations": details,
                    "actual_inputs": details.get("actual_inputs"),
                    "actual_configuration": details.get("actual_configuration"),
                    "status": details.get("status"),
                    "missing_provenance": stage_missing,
                    **(
                        {
                            "protocol_ref": actual_protocol,
                            "planned_protocol_ref": self.protocol_ref,
                            "eval_limit": details.get("limit"),
                        }
                        if name == "eval"
                        else {}
                    ),
                },
                producer_ref=execution.ref,
            )
            self.store.associate(stage.ref, plan_ref, "originating_plan")
            stage_refs[name] = stage.ref
            for ref in details.get("actual_input_refs") or []:
                self.store.get(ref)
                self.store.associate(stage.ref, ref, "actual_input")
            paths = list(details.get("actual_input_paths") or [])
            if name == "train":
                checkpoint_path = details.get("starting_checkpoint_path") or configuration.get(
                    "model_name_or_path",
                )
                if checkpoint_path:
                    paths.append(checkpoint_path)
            for ref in refs.values():
                resource = self.store.get(ref)
                location = resource.storage_uri or resource.payload.get("location")
                if location and location in paths:
                    self.store.associate(stage.ref, ref, "actual_input")
            location = details.get("location") or details.get("dataset_path") or details.get("path")
            material_data = (
                isinstance(details.get("rows"), int)
                and not isinstance(details.get("rows"), bool)
                and details["rows"] >= 0
            ) or bool(details.get("fingerprint") or location)
            if name == "data" and material_data:
                dataset = self.store.register(
                    f"dataset.{node['id']}",
                    "dataset",
                    details,
                    producer_ref=stage.ref,
                    storage_uri=location,
                )
                refs["data"] = dataset.ref
            elif name == "train" and details.get("model_path"):
                model = self.store.register(
                    f"model.{node['id']}",
                    "model",
                    {
                        "location": details["model_path"],
                        "observations": details,
                    },
                    producer_ref=stage.ref,
                )
                refs["model"] = model.ref
            elif name == "eval":
                evaluated = details.get("model_path") or details.get("evaluated_model_path")
                model_ref = details.get("actual_model_ref") or refs["model"]
                model = self.store.get(model_ref)
                if (
                    model.kind == "model"
                    and evaluated
                    and evaluated == model.payload.get("location")
                ):
                    self.store.associate(stage.ref, model_ref, "evaluates")
                else:
                    missing.append("Evaluation did not identify its actual checkpoint")
                self.store.associate(stage.ref, self.protocol_ref, "planned_protocol")
                if actual_protocol:
                    self.store.get(actual_protocol)
                    self.store.associate(stage.ref, actual_protocol, "uses_protocol")
        parent = self.store.latest("variant." + node["parent"])
        variant = self.store.register(
            "variant." + node["id"],
            "system_variant",
            {
                "components": refs,
                "execution_ref": execution.ref,
                "status": raw.get("status"),
                "missing_provenance": missing,
                "component_resolution": "declared"
                if declared_components is not None
                else "planned_unverified",
                "parent_variant_ref": parent.ref if parent else None,
            },
            producer_ref=execution.ref,
        )
        if parent:
            self.store.associate(variant.ref, parent.ref, "parent_variant")
        node["variant_ref"] = variant.ref
        node["execution_ref"] = execution.ref
        node["evaluation_ref"] = stage_refs.get("eval")
        node["component_refs"] = refs
        self.maintain(
            "boundary." + node["id"], [plan_ref, execution.ref, variant.ref, *stage_refs.values()]
        )
        return raw

    def maintain(self, boundary_id, incoming):
        identity = "maintenance." + boundary_id
        current = self.store.latest(identity)
        receipt = self.store.latest("update." + boundary_id)
        if receipt and receipt.payload.get("status") == "completed":
            return current.ref
        context = {
            **self.context(),
            "plan_id": identity,
            "version": 1,
            "incoming_refs": incoming,
            "incoming": [self.store.inspect(ref) for ref in incoming],
        }
        if current:
            plan = MaintenancePlan.model_validate(current.payload)
        else:
            plan, _ = run_structured_dialog(
                make_agent("maintainer", self.cfg),
                prompt.render("maintainer/turn/maintain", context_json=json.dumps(context)),
                MaintenancePlan,
            )
        if plan.id != identity or plan.version != 1:
            raise ValueError("Maintainer changed the assigned plan identity")
        rec = self.store.register(identity, "maintenance_plan", plan.model_dump())
        # Measurements remain immutable; supplemental descriptions require source evidence.
        for item in plan.registration.objects:
            if _owned_fact_kind(item.kind) or item.kind in _REALIZED_COMPONENT_KINDS:
                raise ValueError(
                    "Maintainer registration cannot create runtime-owned observations, plans, "
                    "decisions or realized components; use a supplemental description kind"
                )
            if not item.source_refs:
                raise ValueError("Supplemental maintenance objects require source references")
            for ref in item.source_refs:
                self.store.get(ref)
            obj = self.store.register(
                item.object_id,
                item.kind,
                item.metadata,
                storage_uri=item.access_uri,
                reused_from=item.source_refs,
            )
            self.store.associate(obj.ref, rec.ref, "maintenance_plan")
        for link in plan.association.links:
            if link.relation in _OBSERVED_RELATIONS:
                observed = any(
                    edge["source_ref"] == link.source_ref
                    and edge["target_ref"] == link.target_ref
                    and edge["relation"] == link.relation
                    for edge in self.store.inspect(link.source_ref)["associations"]
                )
                if not observed:
                    raise ValueError(
                        "Maintainer cannot add runtime-observed relationships; "
                        "only an existing exact fact can be replayed"
                    )
            self.store.associate(link.source_ref, link.target_ref, link.relation)
        for update in plan.versioning.components:
            parent = self.store.get(update.parent_ref)
            source = self.store.get(update.modification_execution_ref)
            if _owned_fact_kind(parent.kind):
                raise ValueError("Maintainer versioning cannot revise runtime-owned facts")
            if parent.object_id != update.object_id:
                raise ValueError("Component revision parent must belong to the same object")
            if source.kind != "execution" and not source.kind.endswith("_execution"):
                raise ValueError("Component revisions require an actual modification execution")
            obj = self.store.register(
                update.object_id,
                parent.kind,
                {
                    **parent.payload,
                    "modification_execution_ref": source.ref,
                },
                producer_ref=source.ref,
                parent_ref=parent.ref,
                reused_from=update.reused_from_refs,
            )
            self.store.associate(obj.ref, rec.ref, "maintenance_plan")
        self.store.register(
            "update." + boundary_id,
            "maintenance_execution",
            {
                "plan_ref": rec.ref,
                "status": "completed",
                "incoming_refs": incoming,
            },
            producer_ref=rec.ref,
        )
        return rec.ref

    def request_evolution(self, issue, node, tree):
        if self.state.get("pending"):
            return
        for ref in issue.evidence_refs:
            self.store.get(ref)
        identity = "evolution." + node["id"]
        pending_task = self.store.register(
            "candidate-task." + node["id"],
            "task_plan",
            {
                "pending": True,
                "source_task_plan_ref": node["task_plan_ref"],
            },
        )
        context = {
            **self.context(),
            "issue": issue.model_dump(),
            "plan_id": identity,
            "version": 1,
            "candidate_task_plan_ref": pending_task.ref,
            "tree": tree.to_context(),
            "parent_variant_ref": node["variant_ref"],
            "evidence": [self.store.inspect(ref) for ref in issue.evidence_refs],
        }
        agent = make_agent("evolver", self.cfg)
        plan, sid = run_structured_dialog(
            agent,
            prompt.render("evolver/turn/plan", context_json=json.dumps(context)),
            EvolutionPlan,
        )
        if plan.id != identity or plan.version != 1:
            raise ValueError("Evolver changed the assigned plan identity")
        self._register_evolution_plan(plan)
        if plan.revision is None:
            diagnostic = self.run_diagnostics(plan)
            context.update(
                {
                    "version": 2,
                    "diagnostic_ref": diagnostic.ref,
                    "diagnostic": self.store.inspect(diagnostic.ref),
                    "analysis_plan_ref": plan.ref,
                }
            )
            plan, _ = run_structured_dialog(
                agent,
                prompt.render("evolver/turn/plan", context_json=json.dumps(context)),
                EvolutionPlan,
                session_id=sid,
            )
            if plan.id != identity or plan.version != 2:
                raise ValueError(
                    "Updated Evolution Plan must preserve identity and increment version"
                )
            self._register_evolution_plan(plan)
        if plan.revision is None:
            self.store.register(
                "attempt." + node["id"],
                "evolution_attempt",
                {
                    "plan_ref": plan.ref,
                    "status": "pending",
                    "issue": issue.model_dump(),
                    "reason": "Diagnosis unresolved; revision and validation remain pending",
                },
            )
            return
        revision = plan.revision
        self.store.get(revision.diagnosis_ref)
        for ref in [
            *revision.supporting_evidence_refs,
            *revision.reused_refs,
            *plan.validation.comparison_refs,
        ]:
            self.store.get(ref)
        if plan.validation.protocol_ref != self.protocol_ref:
            raise ValueError("Evolution attempted to change the frozen protocol")
        variants = {n.get("variant_ref"): n for n in tree.nodes if n.get("variant_ref")}
        parent = variants.get(revision.parent_variant_ref)
        if parent is None or parent["status"] != "completed":
            raise ValueError("Evolution parent must be an existing completed variant")
        overrides = dict(revision.task_overrides)
        legacy_brief = overrides.pop("subagent_brief", None)
        if "worker_brief" not in overrides and legacy_brief is not None:
            overrides["worker_brief"] = legacy_brief
        allowed = {
            "name",
            "hypothesis",
            "estimated_hours",
            "data",
            "train",
            "expected_signal",
            "worker_brief",
        }
        if set(overrides) - allowed:
            raise ValueError("Evolution task overrides contain unsupported or frozen fields")
        from .runtime_compose import task_stage_config

        if task_stage_config(self.cfg, "train").get("ownership") == "frozen" and overrides.get(
            "train"
        ):
            raise ValueError("This benchmark freezes the training recipe")
        base = dict(parent.get("plan") or {})
        legacy_brief = base.pop("subagent_brief", None)
        if "worker_brief" not in base and legacy_brief is not None:
            base["worker_brief"] = legacy_brief
        base.update(overrides)
        base["parent_node_id"] = parent["id"]
        base["name"] = overrides.get("name", "revision-" + node["id"])
        base["hypothesis"] = overrides.get("hypothesis", issue.objective)
        experiment = ExperimentPlan.model_validate(base)
        href = self.store.get(parent["component_refs"]["harness"]).payload["ref"]
        if revision.harness_changes:
            files, prompts, operators, pipelines = {}, {}, {}, {}
            for change in revision.harness_changes:
                if change.content is None:
                    raise ValueError("Harness changes must include reviewable candidate content")
                if change.kind == "role_prompt":
                    role = Path(change.path).stem
                    if role not in _BLOCKS:
                        raise ValueError("Prompt revision must name a DataOS role")
                    prompts[role] = change.content
                else:
                    files[change.path] = change.content
                    target = operators if change.kind == "operator" else pipelines
                    target[Path(change.path).stem] = change.path
            href = self.harness.stage(
                href, prompts=prompts, operators=operators, pipelines=pipelines, files=files
            )
        self.register_harness(href)
        # Resolve the executable candidate Task Plan before running any validation.
        spec = {
            **experiment.model_dump(),
            "init_model": parent.get("model_path"),
            "eval": self.eval_config,
            "max_iterations": self.cfg.budget.max_rounds,
        }
        refs = dict(parent["component_refs"])
        from .runtime_compose import task_agent_config

        if task_agent_config(self.cfg).get("model_initialization") == "root":
            refs["model"] = self.root_refs["model"]
            spec["init_model"] = self.cfg.h100_base_model or self.cfg.base_model_id
        refs["harness"] = self.register_harness(href)
        candidate = task_from_experiment(
            spec,
            plan_id=pending_task.object_id,
            version=2,
            component_refs=refs,
            eval_protocol_ref=self.protocol_ref,
            source_refs=[refs["data"]],
            constraints={"frozen_protocol_ref": self.protocol_ref},
        )
        actual_task = self.store.register(candidate.id, "task_plan", candidate.model_dump())
        if actual_task.ref != candidate.ref:
            raise ValueError("Executable candidate Task Plan version changed during preparation")
        plan.version += 1
        plan.revision.candidate_task_plan_ref = actual_task.ref
        plan.validation.task_plan_ref = actual_task.ref
        self._register_evolution_plan(plan)
        self.state["pending"] = {
            "plan_ref": plan.ref,
            "experiment": experiment.model_dump(),
            "harness_ref": href,
        }
        self.save()

    def _register_evolution_plan(self, plan):
        current = self.store.latest(plan.id)
        if current and current.version >= plan.version:
            recorded = self.store.get(plan.ref)
            if recorded.payload != plan.model_dump():
                raise ValueError("Completed Evolution Plan versions cannot be overwritten")
            return recorded.ref
        if plan.version != (current.version + 1 if current else 1):
            raise ValueError("Evolution Plan version must increment sequentially")
        links = {(ref, "analysis_source") for ref in plan.analysis.source_refs}
        if plan.revision:
            links.add((plan.revision.parent_variant_ref, "revision_parent"))
            links.add((plan.revision.diagnosis_ref, "diagnosis"))
            links.add((plan.revision.candidate_task_plan_ref, "candidate_task"))
            links.update(
                (ref, "revision_evidence") for ref in plan.revision.supporting_evidence_refs
            )
            links.update((ref, "reuses") for ref in plan.revision.reused_refs)
            links.update((ref, "comparison") for ref in plan.validation.comparison_refs)
            links.add((plan.validation.protocol_ref, "uses_protocol"))
        for ref, _ in links:
            self.store.get(ref)
        rec = self.store.register(plan.id, "evolution_plan", plan.model_dump())
        if rec.ref != plan.ref:
            raise ValueError("Evolution Plan version must increment sequentially")
        for ref, relation in sorted(links):
            self.store.associate(rec.ref, ref, relation)
        return rec.ref

    def run_diagnostics(self, plan):
        path = self.store.root / (plan.id + ".diagnostics.json")
        if not path.exists():
            task = prompt.render(
                "worker/turn/diagnostics",
                report_path=str(path),
                context_json=json.dumps({**self.context(), "plan": plan.model_dump()}),
            )
            make_agent("worker", self.cfg).run(task)
        if not path.exists():
            raise ValueError("Worker did not return the requested diagnostic report")
        raw = json.loads(path.read_text())
        if raw.get("plan_ref") != plan.ref:
            raise ValueError("Diagnostic report must identify the executed analysis plan")
        sources = raw.get("source_refs") or []
        for ref in sources:
            self.store.get(ref)
        record = self.store.register("diagnostic." + plan.id, "diagnostic", raw)
        self.store.associate(record.ref, plan.ref, "originating_plan")
        for ref in sources:
            self.store.associate(record.ref, ref, "observed_source")
        return record

    def pending_experiment(self, node=None):
        pending = self.state.get("pending")
        if not pending:
            return None
        if node is not None:
            node["evolution_plan_ref"] = pending["plan_ref"]
            node["candidate_harness_ref"] = pending["harness_ref"]
        return ExperimentPlan.model_validate(pending["experiment"])

    def select_task_output(self, tree, selection=None, *, invoke=True):
        """Record the Leader's task artifact selection independently of adoption."""
        from .loop import _effective_eval_limit
        from .runtime_compose import task_agent_config

        requested_limit = _effective_eval_limit(self.cfg)
        eligible = []
        for node in tree.nodes:
            score = node.get("score")
            if (
                node.get("status") != "completed"
                or not node.get("model_path")
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not node.get("evaluation_ref")
            ):
                continue
            evaluation = self.store.get(node["evaluation_ref"])
            if evaluation.kind != "eval_execution":
                continue
            if evaluation.payload.get("protocol_ref") != self.protocol_ref:
                continue
            limit = evaluation.payload.get("eval_limit")
            if limit != (-1 if requested_limit in {-1, -2} else requested_limit):
                continue
            linked = [
                link
                for link in self.store.inspect(evaluation.ref)["associations"]
                if link["source_ref"] == evaluation.ref and link["relation"] == "evaluates"
            ]
            if not any(
                self.store.get(link["target_ref"]).payload.get("location") == node["model_path"]
                for link in linked
            ):
                continue
            eligible.append(node)
        if not eligible:
            return None, None
        output_policy = task_agent_config(self.cfg).get("output_selection")
        highest_mean = output_policy == "highest_normalized_mean"
        from_cache = False
        deadline = getattr(self.cfg, "agent_deadline", None)
        if deadline is not None and time.monotonic() >= deadline:
            invoke = False
        if selection is not None:
            selection = TaskSelection.model_validate(selection)
        elif highest_mean:
            chosen = max(eligible, key=lambda node: node["score"])
            selection = TaskSelection(
                selected_node_id=chosen["id"],
                evaluation_ref=chosen["evaluation_ref"],
                reason="Task protocol requires the highest normalized eight-benchmark mean",
            )
        elif not invoke:
            cached = self.store.latest("task-output-selection")
            if not cached:
                return None, None
            selection = TaskSelection.model_validate(
                {
                    key: cached.payload[key]
                    for key in ("selected_node_id", "evaluation_ref", "reason")
                }
            )
            from_cache = True
        else:
            try:
                selection, _ = run_structured_dialog(
                    make_agent("leader", self.cfg),
                    prompt.render(
                        "leader/turn/select",
                        context_json=json.dumps(
                            {
                                **self.context(),
                                "candidates": eligible,
                            }
                        ),
                    ),
                    TaskSelection,
                )
            except Exception as exc:
                log.exception(
                    "Task-output selection failed; preserving the previous recorded selection"
                )
                attempt = self.store.register(
                    "task-selection-attempt",
                    "task_selection_execution",
                    {
                        "status": "failed",
                        "error": str(exc),
                        "protocol_ref": self.protocol_ref,
                        "evaluation_refs": [node["evaluation_ref"] for node in eligible],
                    },
                )
                for node in eligible:
                    self.store.associate(attempt.ref, node["evaluation_ref"], "selection_input")
                return self.select_task_output(tree, invoke=False)
        chosen = next((node for node in eligible if node["id"] == selection.selected_node_id), None)
        if chosen is None or chosen["evaluation_ref"] != selection.evaluation_ref:
            if from_cache:
                return None, None
            raise ValueError("Task selection must identify an eligible evaluated checkpoint")
        if highest_mean and chosen["score"] < max(node["score"] for node in eligible):
            raise ValueError("Curation task output must have the highest normalized mean")
        record = self.store.register(
            "task-output-selection",
            "task_output_selection",
            {
                **selection.model_dump(),
                "model_path": chosen["model_path"],
                "protocol_ref": self.protocol_ref,
                "missing_provenance": self.store.get(chosen["variant_ref"]).payload.get(
                    "missing_provenance",
                    [],
                )
                if chosen.get("variant_ref")
                else [],
            },
        )
        self.store.associate(record.ref, selection.evaluation_ref, "supported_by")
        if chosen.get("variant_ref"):
            self.store.associate(record.ref, chosen["variant_ref"], "selected_variant")
        return chosen, record.ref

    def assess_candidate(self, node):
        plan_ref = node.get("evolution_plan_ref")
        if not plan_ref:
            return
        plan = EvolutionPlan.model_validate(self.store.get(plan_ref).payload)
        existing = self.store.latest("decision." + node["id"])
        if existing:
            decision = EvolutionDecision.model_validate(existing.payload)
        else:
            context = {
                **self.context(),
                "plan": plan.model_dump(),
                "candidate_variant_ref": node["variant_ref"],
                "candidate_execution": self.store.inspect(node["execution_ref"]),
                "evaluation_ref": node.get("evaluation_ref"),
                "comparisons": [self.store.inspect(ref) for ref in plan.validation.comparison_refs],
            }
            decision, _ = run_structured_dialog(
                make_agent("evolver", self.cfg),
                prompt.render("evolver/turn/select", context_json=json.dumps(context)),
                EvolutionDecision,
            )
        refs = self._validate_candidate_decision(plan, decision, node)
        if not existing:
            existing = self.store.register(
                "decision." + node["id"], "evolution_decision", decision.model_dump()
            )
            self.store.associate(existing.ref, plan_ref, "originating_plan")
            for ref in refs:
                self.store.associate(existing.ref, ref, "supporting_evidence")
        handoff = self.store.register(
            "handoff.apply." + node["id"],
            "handoff",
            {
                "plan_ref": plan_ref,
                "operation": "apply_decision",
                "from_role": "evolver",
                "to_role": "worker",
                "decision_ref": existing.ref,
                "input_refs": [decision.retained_variant_ref],
            },
        )
        self.store.associate(handoff.ref, existing.ref, "selection_decision")
        self.store.associate(handoff.ref, plan_ref, "originating_plan")
        # Runtime application is idempotent and happens after the immutable selection record.
        if decision.outcome == "adopt":
            self.harness.activate(node["candidate_harness_ref"])
        self.state["active_variant_ref"] = decision.retained_variant_ref
        self.state.pop("pending", None)
        self.save()
        applied = self.store.register(
            "application." + node["id"],
            "revision_application",
            {
                "decision_ref": existing.ref,
                "handoff_ref": handoff.ref,
                "role": "worker",
                "outcome": decision.outcome,
                "active_variant_ref": self.state["active_variant_ref"],
                "status": "completed",
            },
        )
        self.store.associate(applied.ref, existing.ref, "applies_decision")
        self.store.associate(applied.ref, handoff.ref, "originating_handoff")
        node["evolution_decision_ref"] = existing.ref
        node["adoption"] = decision.outcome
        self.maintain("selection." + node["id"], [existing.ref, applied.ref])

    def _validate_candidate_decision(self, plan, decision, node):
        validate_decision(plan, decision)
        if decision.candidate_variant_ref != node["variant_ref"]:
            raise ValueError("Selection must reference the candidate actually executed")
        if node.get("task_plan_ref") != plan.validation.task_plan_ref:
            raise ValueError("Candidate did not execute the Task Plan declared for validation")
        refs = [
            *decision.evaluation_refs,
            *(ref for result in decision.criterion_results for ref in result.observation_refs),
        ]
        for ref in refs:
            self.store.get(ref)
        if decision.outcome != "adopt":
            return refs
        if (
            node.get("status") != "completed"
            or node.get("evaluation_ref") not in decision.evaluation_refs
        ):
            raise ValueError("Adoption requires this candidate's completed evaluation")
        candidate = self.store.get(node["evaluation_ref"])
        if (
            candidate.kind != "eval_execution"
            or candidate.payload.get("protocol_ref") != self.protocol_ref
        ):
            raise ValueError("Adoption requires an actual evaluation under the frozen protocol")
        linked_models = [
            link["target_ref"]
            for link in self.store.inspect(candidate.ref)["associations"]
            if link["source_ref"] == candidate.ref and link["relation"] == "evaluates"
        ]
        if not any(
            self.store.get(ref).payload.get("location") == node.get("model_path")
            for ref in linked_models
        ):
            raise ValueError("Adoption requires the candidate's actual evaluated checkpoint")
        current = candidate.payload
        observed = current.get("observations") or {}
        count = observed.get("n_samples")
        if (
            current.get("eval_limit") is None
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
        ):
            raise ValueError("Adoption requires observed evaluation sample counts")
        sample_identity = observed.get("sample_fingerprint") or observed.get("sample_ids")
        if current["eval_limit"] != -1 and not sample_identity:
            raise ValueError("Subset adoption requires the actual sampled evaluation item identity")
        for ref in plan.validation.comparison_refs:
            comparison = self.store.get(ref)
            if comparison.kind != "eval_execution":
                raise ValueError("Comparison reference must identify an actual evaluation")
            prior = comparison.payload
            prior_observed = prior.get("observations") or {}
            prior_identity = prior_observed.get("sample_fingerprint") or prior_observed.get(
                "sample_ids"
            )
            if (
                prior.get("protocol_ref"),
                prior.get("eval_limit"),
                prior_observed.get("n_samples"),
            ) != (
                self.protocol_ref,
                current.get("eval_limit"),
                count,
            ) or (sample_identity is not None and sample_identity != prior_identity):
                raise ValueError(
                    "Candidate and reference require the same protocol and actual sample count"
                )
        kinds = {criterion.id: criterion.kind for criterion in plan.validation.selection_criteria}
        for result in decision.criterion_results:
            if kinds[result.criterion_id] == "diagnostic" and result.status == "pass":
                if not any(
                    self.store.get(ref).kind
                    in {
                        "diagnostic",
                        "analysis",
                        "review_execution",
                        "data_execution",
                    }
                    for ref in result.observation_refs
                ):
                    raise ValueError("Diagnostic criterion requires recorded diagnostic evidence")
        return refs
