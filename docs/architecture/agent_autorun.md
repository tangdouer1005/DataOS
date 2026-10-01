# Task execution and system evolution

DataOS coordinates task execution and system evolution through Leader, Evolver, Worker and
Maintainer. The controller manages budgets, plan validation, durable state and application of
recorded decisions. Native code-agent CLIs provide role reasoning and Worker execution.

## Configure and run

```bash
uv sync
cp configs/runs/example-paper-posttrainbench.json configs/runs/my-run.json
uv run dataos configs/runs/my-run.json
uv run dataos configs/runs/my-run.json --resume
```

Fill the deployment, model and pool paths before starting. The run config selects the environment,
task, benchmark, initial resources, execution paths, budget and agent provider. Its fields are
specified in [the configuration contract](../../configs/CONTRACT.md). Experiment recipes and
system revisions belong to versioned plans.

A new run gets a fresh workspace identity; `--resume` continues its persisted state. GPU work is
submitted through the deployment's launcher. The execution environment supplies `dataos-data`,
`dataos-train`, `dataos-eval` and their framework dependencies.

## Task workflow

```text
load task/environment facts and persisted state
freeze the evaluation protocol
initialize or restore environment data and the active Harness
for each budgeted experiment:
    Leader proposes a task or selects a pending Evolver candidate
    validate parent, recipe, resources and task constraints
    persist the Task Plan and fixed component references
    Worker executes data processing, training and evaluation
    record actual observations, artifacts, errors and status
    Maintainer registers records, associations and component versions
    Leader reviews task evidence and may request system evolution
    Evolver assesses a validated candidate when one is present
    record the selection decision and apply it separately
select and check the final task output
```

`ExperimentPlan` is the compact task proposal. `pipeline.task_from_experiment()` resolves it
into a Task Plan with Data, Training and Eval Specs, component references and a fixed protocol
reference. Worker reports record realized inputs and outputs independently of planned outputs.

## Evolution workflow

A Leader review can identify an `EvolutionIssue` with a limitation, objective and evidence
references. The Evolver traces environment data and may first request diagnostics through an
Analysis Spec. A completed Evolution Plan contains:

- **Analysis Spec:** diagnostic question, source evidence and expected observations.
- **Revision Spec:** parent variant, diagnosis, supporting evidence, Data/Model/Harness changes,
  reusable resources and a candidate Task Plan.
- **Validation Spec:** candidate task, frozen protocol, comparison references, performance
  criteria and diagnostic observations declared before execution.

Candidate validation uses the ordinary task execution path and consumes the task budget.
Harness changes are staged in immutable candidate snapshots. The Worker resolves that explicit
snapshot for validation; other invocations use the active snapshot.

The Evolver records an adopt/retain decision after assessment. Required performance and
diagnostic criteria must have recorded evidence. Adoption activates the selected Harness for
subsequent invocations; retain preserves the parent configuration. Failed attempts, rejected
candidates and earlier plan/component versions remain accessible.

## Environment data and Harness

`EnvironmentStore` supports registration, association, versioning, trace, inspect and analyze.
A reference such as `task.n0001@v1` identifies an immutable record; a model directory is its
access location. Native datasets, checkpoints and raw logs retain their storage formats.

```bash
uv run python -m dataos.environment --root /path/to/store list
uv run python -m dataos.environment --root /path/to/store trace task.n0001@v1
uv run python -m dataos.environment --root /path/to/store inspect task.n0001@v1
```

Harness snapshot identities are `harness-<32 hex digits>`. Snapshots include prompts, role
settings, operators and pipeline files with content hashes. New invocations resolve their
assigned snapshot and record its identity. Role prompts live under
`src/dataos/prompt/{leader,evolver,worker,maintainer}/`; Worker reconnaissance has dedicated
`worker/recon/context/` and `worker/turn/recon` templates.

## Budget, output and resumption

PostTrainBench uses a 10-hour wall-clock budget per model/benchmark. Consumption persists in
`budget_state.json`; scheduler waiting intervals are merged and excluded. Clean pauses do not
consume budget. Recovery after an unclean interruption conservatively accounts for at most one
20-second heartbeat interval. Concurrent invocations cannot spend the same project balance.

Curation-Bench uses 10 official iterations. Its seeded random baseline occupies iteration 1;
a failed activated target consumes an iteration, and recovery reuses its durable allocation.
Each iteration starts from the original target-model weights and follows the fixed recipe.

PTB records the selected checkpoint in `endpoint.json` and checks it on the execution host.
An inaccessible submission produces a failed endpoint, with a measured base-model reference
when available. Curation selects the checkpoint with the highest normalized eight-benchmark
mean. Final task selection is separate from system adoption.

An interrupted Worker continues its saved native session when its original working directory
is available. The controller locates that directory from provider metadata, `agent_workspace`
or the role cache and refreshes the context with the current Harness. If the directory is
unavailable, a new Worker session continues the durable task state and preserves
`previous_session_id`. Changes to the frozen task/evaluation protocol reject resumption.

## Run artifacts

```text
<workspace>/<project>/tree.json
<workspace>/<project>/budget_state.json
<workspace>/<project>/endpoint.json
<workspace>/<project>/leader_session.json
<workspace>/<project>/worker_recon.jsonl
<workspace>/<project>/worker_recon_session.json
<workspace>/<project>/<study>/plan.json
<workspace>/<project>/<study>/review.json
<workspace>/<project>/<study>/experiments/<experiment>/report.json
<workspace>/<project>/<study>/experiments/<experiment>/worker_state.json
<workspace>/_environment/<project>/environment.sqlite3
<workspace>/_environment/<project>/research_state.json
<workspace>/_environment/<project>/harness/active.json
<workspace>/_environment/<project>/harness/versions/<snapshot>/manifest.json
```

The monitor displays experiment trees, stage status, evidence and role transcripts. It observes
execution; selection decisions remain recorded role outputs. Configure its HTTP port through
`monitor_port` or `DATAOS_MONITOR_PORT`.
