"""The 'cli' agent backend — drive a code-agent CLI (claude / kimi / qwen ...) via dataos_agent.

The agent host's agents run on whatever CLI ``provider`` names (dataos_agent's registry);
connection settings are ambient env read by that CLI itself (its own account login or
endpoint env vars) — never by DataOS. Transport self-healing (endpoint drops → backoff
→ resume-reconnect) lives INSIDE dataos_agent, so every caller of this adapter inherits
it for free.

Structured output presents the same ``.run(task, output=Model) -> result.output``
contract the rest of the runtime uses: the schema is rendered into the prompt and the
final text is parsed with :func:`dataos.agent.llm._output.parse_output`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dataos import prompt as _prompt
from dataos.agent.budget import BudgetExhausted


async def _query_with_deadline(
    query: Awaitable[Any], deadline_reader: Callable[[], float], deadline: float,
) -> Any:
    """Keep a running query bounded by the changing shared task balance."""
    task = asyncio.ensure_future(query)
    try:
        while not task.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                deadline = await asyncio.to_thread(deadline_reader)
                if task.done():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise BudgetExhausted("cli_agent timed out: shared run time budget exhausted")
            done, _ = await asyncio.wait({task}, timeout=min(1.0, remaining))
            if done:
                break
            deadline = await asyncio.to_thread(deadline_reader)
        return await task
    finally:
        if not task.done():
            task.cancel()
            # aquery closes the provider generator, whose finally tears down the CLI.
            await asyncio.gather(task, return_exceptions=True)


class AgentError(RuntimeError):
    """A genuine (non-transport) failure from the cli agent backend.

    Raised for a real ``error``/``disconnected`` result (bad auth, reconnect budget
    exhausted, etc.). Never a transient transport fault — those are retried inside
    dataos_agent before a result ever reaches here."""

    def __init__(self, message: str, *, session_id: str | None = None):
        super().__init__(message)
        self.session_id = session_id


class CliAgent:
    """The runtime's ``.run(task, *, output=...)`` agent contract, backed by a
    code-agent CLI through dataos_agent (provider-agnostic)."""

    supports_dialog = True

    def __init__(
        self,
        *,
        instructions: str = "",
        workspace: str = ".",
        provider: str = "claude",
        model: str | None = None,
        max_steps: int = 12,
        transcript: str | None = None,
        effort: str | None = None,
        idle_timeout: float | None = None,
        harness_root: str | None = None,
        harness_ref: str | None = None,
        environment_root: str | None = None,
        role: str | None = None,
        plan_ref: str | None = None,
        deadline: float | None = None,
        deadline_reader: Callable[[], float] | None = None,
        invocation_facts: dict | None = None,
        operation: str | None = None,
        operation_instructions: str | None = None,
    ) -> None:
        self.instructions = instructions or ""
        self.workspace = str(workspace)
        self.provider = provider
        self.model = model  # None -> the CLI's default model
        self.max_steps = max_steps
        self.transcript = transcript  # provider-neutral JSONL run record (see dataos_agent)
        self.effort = effort  # thinking level, mapped by the provider's CLI
        self.idle_timeout = idle_timeout  # stall watchdog (None disables)
        self.harness_root = harness_root
        self.harness_ref = harness_ref
        self.environment_root = environment_root
        self.role = role
        self.plan_ref = plan_ref
        self.deadline = deadline
        self.deadline_reader = deadline_reader
        self.invocation_facts = invocation_facts
        self.operation = operation
        self.operation_instructions = operation_instructions
        Path(self.workspace).mkdir(parents=True, exist_ok=True)

    def run(self, task: str, *, output: Any = None, resume: Any = None,
            timeout: float | None = None) -> SimpleNamespace:
        import dataos_agent

        from dataos.agent.llm._output import parse_output

        prompt = task
        if output is not None:
            schema = json.dumps(output.model_json_schema())
            prompt = _prompt.render("_adapter/structured_schema", task=task, schema=schema)
        if self.operation_instructions:
            # A Worker operation remains explicit after the harness refreshes role context.
            prompt = _prompt.render(
                "_adapter/operation_context", task=prompt,
                operation=self.operation, instructions=self.operation_instructions,
            )

        log = logging.getLogger(__name__)
        provider, model, effort = self.provider, self.model, self.effort
        tools, settings, invocation_harness = True, {}, None
        extra = {"resume": str(resume)} if resume else {}
        if self.harness_root and self.role:
            from dataos.harness import HarnessRegistry
            resolved = HarnessRegistry(self.harness_root).resolve(self.role, self.harness_ref)
            invocation_harness = resolved.ref
            settings = resolved.settings
            provider = settings.get("provider", provider)
            model, effort = settings.get("model", model), settings.get("effort", effort)
            tools = settings.get("tools", True)
            from dataos_agent import context_filename
            ctx_name = context_filename(provider)
            if ctx_name:
                context = resolved.prompt
                if self.invocation_facts:
                    context += "\n\n" + _prompt.render(
                        "_adapter/invocation_context",
                        facts_json=json.dumps(self.invocation_facts, ensure_ascii=False),
                    )
                (Path(self.workspace) / ctx_name).write_text(context, encoding="utf-8")
            if resolved.operator_plugin_paths:
                extra["env"] = {"DATAOS_OPERATOR_PLUGINS": os.pathsep.join(
                    str(p) for p in resolved.operator_plugin_paths)}
            if resolved.pipeline_paths or resolved.operator_paths:
                prompt += "\n\n" + _prompt.render(
                    "worker/turn/harness_resources",
                    resources_json=json.dumps({"pipelines": resolved.pipeline_paths,
                                               "operators": resolved.operator_paths}, default=str),
                )
        shared_deadline = None
        if self.deadline_reader is not None:
            shared_deadline = self.deadline_reader()
            if shared_deadline <= time.monotonic():
                raise BudgetExhausted("The shared run time budget is exhausted")
            extra["shared_budget_guard"] = True
        elif self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise BudgetExhausted("The shared run time budget is exhausted")
            timeout = remaining if timeout is None else min(timeout, remaining)
        settings = {
            **settings, "provider": provider, "model": model, "effort": effort,
            "tools": tools, "max_steps": max(2, self.max_steps),
            "idle_timeout": self.idle_timeout, "timeout": timeout,
            "shared_budget_guard": self.deadline_reader is not None,
        }
        invocation_id = "invocation." + uuid.uuid4().hex
        invocation_path = None
        if self.environment_root:
            invocation_path = Path(self.environment_root) / "invocations" / invocation_id
            invocation_path.mkdir(parents=True, exist_ok=True)
            (invocation_path / "prompt.txt").write_text(prompt, encoding="utf-8")
        invocation_started = time.monotonic()
        # Explicit hard caps remain native; the shared guard tracks scheduler exemptions
        # throughout a call, including transport reconnects and provider cleanup.
        try:
            query = dataos_agent.aquery(
                    prompt,
                    provider=provider,
                    model=model,
                    instructions=self.instructions or None,
                    workspace=self.workspace,
                    max_steps=max(2, self.max_steps),
                    tools=tools,
                    permission="auto",
                    timeout=timeout,
                    idle_timeout=self.idle_timeout,
                    transcript=self.transcript,
                    effort=effort,
                    extra=extra,
                )
            if self.deadline_reader is not None:
                result = asyncio.run(_query_with_deadline(query, self.deadline_reader, shared_deadline))
            else:
                result = asyncio.run(query)
        except Exception as e:
            self._record_invocation(invocation_id, invocation_path, invocation_started,
                                    invocation_harness, settings, status="failed", error=str(e))
            if isinstance(e, TimeoutError):
                if self.deadline_reader is None and self.deadline is not None \
                        and self.deadline <= time.monotonic():
                    raise BudgetExhausted("cli_agent timed out: shared run time budget exhausted") from e
                raise RuntimeError(f"cli_agent timed out after {timeout}s") from e
            raise

        self._record_invocation(
            invocation_id, invocation_path, invocation_started, invocation_harness, settings,
            status=result.status, text=result.text, error=result.error, session_id=result.session_id,
        )

        text = result.text
        # max_steps (the CLI's max-turns) is a benign, RESUMABLE boundary for a free-form
        # executor agent (``output is None``): the caller drives it in max-turns-sized
        # chunks and resumes its session until it writes its terminal artifact, so we
        # return normally here (carrying session_id) instead of failing the whole
        # experiment. Structured single-shot calls (planner/reviewer, ``output`` set)
        # genuinely fail when they run out of turns without a complete answer.
        if result.status != "done" and not (result.status == "max_steps" and output is None):
            raise AgentError(
                f"cli_agent error ({result.status}): {result.error or text[:200]}",
                session_id=result.session_id,
            )

        if output is not None:
            # log a short preview so a downstream parse failure is debuggable from the run log
            preview = " ".join(text[:300].split())
            log.info(
                "cli_agent response (%d chars): %s%s", len(text), preview,
                "…" if len(text) > 300 else "",
            )
        parsed = parse_output(text, output) if output is not None else None
        return SimpleNamespace(
            text=text,
            output=parsed,
            plan=[],
            files={},
            steps=[],
            session_id=result.session_id,
        )

    def _record_invocation(self, identity, path, started, harness_ref, settings, **outcome):
        if not self.environment_root:
            return
        from dataos.environment import EnvironmentStore
        store = EnvironmentStore(self.environment_root)
        record = store.register(identity, "agent_invocation", {
            "role": self.role, "operation": self.operation,
            "workspace": self.workspace,
            "harness_ref": harness_ref, "settings": settings,
            "plan_ref": self.plan_ref, "elapsed_s": time.monotonic() - started,
            "prompt_path": str(path / "prompt.txt"), "transcript_path": self.transcript,
            **outcome,
        })
        if self.plan_ref:
            store.associate(record.ref, self.plan_ref, "originating_plan")
        harness = store.latest(harness_ref) if harness_ref else None
        if harness:
            store.associate(record.ref, harness.ref, "actual_harness")
