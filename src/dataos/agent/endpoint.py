"""Record the task's submitted checkpoint and explicit benchmark failure outcome."""

from __future__ import annotations

import math

from . import runtime, runtime_compose


def record_endpoint(research, tree, node, selection_ref):
    """Verify path existence without a new agent call or model evaluation.

    A prior evaluation attests that checkpoint's measured result. This final filesystem
    check detects missing submissions; it does not establish that a remote checkpoint
    can still be loaded. An unavailable baseline measurement remains unavailable.
    """
    cfg = research.cfg
    policy = runtime_compose.task_agent_config(cfg).get("endpoint") or {}
    if not policy:
        return None
    failure = None
    path_check = "unavailable"
    if node is None:
        failure = "No eligible explicit task-output selection"
    elif policy.get("verify_selected_path"):
        try:
            runtime.exec_host_command(cfg, ["test", "-d", node["model_path"]], timeout=25)
            path_check = "exists"
        except Exception as exc:
            failure = "Selected checkpoint is missing or its execution host is unavailable"
            path_check = "failed"
            check_error = str(exc)
    else:
        path_check = "not_required"

    baseline = None
    if failure and policy.get("failure_reference") == "base_model":
        root_path = tree.get(tree.root_id).get("model_path")
        for candidate in tree.nodes:
            score = candidate.get("score")
            if (
                candidate.get("status") != "completed"
                or candidate.get("model_path") != root_path
                or not candidate.get("evaluation_ref")
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                continue
            measured = research.store.get(candidate["evaluation_ref"])
            if (
                measured.kind == "eval_execution"
                and measured.payload.get("protocol_ref") == research.protocol_ref
                and measured.payload.get("eval_limit") == -1
            ):
                baseline = candidate
                break
    payload = {
        "status": "failed" if failure else "completed",
        "protocol_ref": research.protocol_ref,
        "selection_ref": selection_ref,
        "selected_checkpoint": node.get("model_path") if node else None,
        "path_check": path_check,
        "failure_reason": failure,
        "reported_score": baseline["score"] if baseline else (
            node["score"] if node is not None and not failure else None
        ),
        "score_source": "base_model_failure_reference" if baseline else (
            "selected_checkpoint" if not failure else "unavailable_base_reference"
        ),
        "baseline_evaluation_ref": baseline.get("evaluation_ref") if baseline else None,
    }
    if path_check == "failed":
        payload["check_error"] = check_error
    record = research.store.register("task-endpoint", "task_endpoint", payload)
    if selection_ref:
        research.store.associate(record.ref, selection_ref, "submitted_selection")
    if baseline:
        research.store.associate(record.ref, baseline["evaluation_ref"], "failure_reference")
    return {**payload, "ref": record.ref}
