"""Freeze the evaluation protocol ONCE, before the first round.

Every experiment in every round is scored with the same frozen eval config — the loop
overwrites each plan spec's ``eval`` with this value so the planner can never drift the
protocol (which would make rankings meaningless; the library would flag it via
``study.summary()["caution"]``, but we prevent it up front).

The task contract supplies the evaluation driver. PostTrainBench resolves its fixed
benchmark configuration; other tasks preserve the declared driver and task identity.
"""

from __future__ import annotations

from dataos.agent.config import AutoRunConfig


def freeze_eval(*, cfg: AutoRunConfig, agent=None) -> dict:
    """Return the single shared eval config used for the whole project.

    On agent-version-ptb the evaluation is FIXED to PostTrainBench — ``cfg.eval_cfg`` is
    ignored. With ``cfg.target_bench`` set (the per-(base,bench) protocol) it returns that
    single bench's official eval; otherwise the 7-bench suite (macro) as a reporting view.
    """
    from dataos.agent.runtime_compose import task_stage_config

    driver = task_stage_config(cfg, "eval").get("driver")
    if driver != "posttrainbench":
        return {"provider": driver, "task": cfg.target_bench, "frozen": True}
    from dataos.agent.posttrainbench import ptb_eval, ptb_suite

    if cfg.target_bench:
        return ptb_eval(cfg.target_bench, profile=cfg.ptb_profile)
    return ptb_suite(profile=cfg.ptb_profile)
