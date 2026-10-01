# DataOS

**A Recursive Self-Improvement System Driven by Environment Data**

DataOS couples task execution and system evolution through persistent environment data.
It records datasets, models, plans, executions, diagnostics and decisions as versioned
objects, then uses this evidence to improve data, models and the agent Harness.

[中文](README.zh-CN.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Execution guide](docs/architecture/agent_autorun.md) · [Configuration](configs/CONTRACT.md)

## Architecture

| Layer | Responsibility | Implementation |
|---|---|---|
| Agent Layer | Leader plans task experiments and selects outputs; Evolver diagnoses and selects revisions; Worker executes; Maintainer organizes evidence | `src/dataos/agent/`, `src/dataos/prompt/` |
| Pipeline Layer | Versioned Task, Evolution and Maintenance Plans, handoffs and selection decisions | `src/dataos/pipeline/` |
| Runtime Layer | Data operators, training, evaluation, job submission and Harness application | `src/dataos-tools/`, `src/operator/`, `src/dataos/harness/` |
| Environment Data Layer | Resource registration, associations, immutable versions and trace/inspect/analyze | `src/dataos/environment/` |

The task workflow plans, executes, records and reviews an experiment. The evolution workflow
traces evidence, diagnoses a limitation, proposes a Data/Model/Harness revision, validates it
under the fixed task protocol and records an adopt/retain decision. Candidate execution and
adoption are separate operations. Failed attempts and rejected candidates remain available
for subsequent research.

Harness snapshots contain role prompts, tool settings, operators and pipeline files.
Candidates are staged separately from the active version; an adopted snapshot supplies the
configuration of subsequent agent invocations.

## Installation and execution

Requirements: Python >=3.11, [uv](https://docs.astral.sh/uv/), an installed and authenticated
code-agent CLI, and an execution environment containing the target models, data and task tools.
Supported agent backends include Codex, Claude, Kimi and Qwen. GPU jobs can run locally or
through a configured remote launcher such as SSH/Slurm.

```bash
uv sync
cp -r configs/environments/example-slurm configs/environments/my-cluster
cp configs/runs/example-paper-posttrainbench.json configs/runs/my-run.json
```

Set the deployment coordinates, model/data paths, execution resources and agent backend in
these files, then start or resume the run:

```bash
uv run dataos configs/runs/my-run.json
uv run dataos configs/runs/my-run.json --resume
```

The environment contract supplies machine capabilities; the task contract fixes the benchmark
and its training/evaluation ownership; the run JSON supplies inputs, resources and budget.
Recipes and revision strategies are recorded in plans. The live monitor displays the experiment
tree, stage progress and agent transcripts; set `monitor_port` to `0` to disable it.

## Reproduction protocols

| Setting | PostTrainBench | Curation-Bench |
|---|---|---|
| Input pool | Fixed decontaminated 103-source pool | LLaVA-665K |
| Target models | Qwen3-1.7B-Base, Qwen3-4B-Base, SmolLM3-3B-Base, Gemma-3-4B-PT | LLaVA-1.5-7B, Qwen2.5-VL-3B-Instruct, SmolVLM-Base |
| Resources | One H100, eight CPUs | One A100 with the model-specific fixed recipe |
| Budget | 10 hours per model/benchmark, excluding scheduler queue time | 10 official iterations per target |
| Model initialization | Selected parent permitted by the task | Original target-model weights every iteration |
| Evaluation | Frozen full benchmark | Fixed eight-benchmark protocol from one checkpoint |
| Output | Leader's explicit eligible checkpoint selection | Highest normalized eight-benchmark mean |

Use `configs/runs/example-paper-posttrainbench.json` for PTB and
`configs/runs/example-curationbench.json` for Curation-Bench. PTB runs each target separately on
GSM8K, AIME 2025, HumanEval, BFCL, GPQA Main, HealthBench and ArenaHard-Writing. Set
`budget.time_hours: 10`, `budget.eval_samples: -1`, one GPU/eight CPUs and
`agent.effort: medium`. Curation uses exactly 10,000 selected records per iteration,
`budget.iterations: 10`, one GPU and medium researcher effort. Its judge is Qwen3.5-27B with
four API workers.

Provision the execution host with the specified hardware, target checkpoints, reference data,
frozen evaluator and task-specific training environments. Curation requires a pinned external
harness and a profile mapping its datasets, models and evaluation assets. Dataset revisions,
model identities, generation/scoring parameters and researcher settings must match the paper
protocol. Runtime paths and resource declarations should describe the actual deployment.

### PTB data decontamination

The offline JSONL utility recursively normalizes text from all record fields and removes
records sharing a 13-token span with an evaluation reference. Non-empty shorter records use
a whole-record hash. Hashes use BLAKE2b64; sources are excluded when overlap exceeds 3% or
fewer than 1,000 records remain.

```bash
uv run python -m dataos.data.decontamination \
  --reference gsm8k=/data/references/gsm8k.jsonl \
  --reference aime2025=/data/references/aime2025.jsonl \
  --reference humaneval=/data/references/humaneval.jsonl \
  --reference bfcl=/data/references/bfcl.jsonl \
  --reference gpqamain=/data/references/gpqamain.jsonl \
  --reference healthbench=/data/references/healthbench.jsonl \
  --reference arenahardwriting=/data/references/arenahardwriting.jsonl \
  --pool-manifest /data/pool_sources.json --output /data/filtered-pool
```

The pool manifest supplies a `sources` array of source names, JSONL paths and upstream
metadata. The output records input/output content hashes, overlap counts and exclusion
reasons. Materialize its filtered JSONL files into the execution host's configured pool layout.

## Environment data and inheritance

Environment data lives at `workspace/_environment/<project>/`. A reference such as
`task.n0002@v1` identifies one immutable record version; datasets, checkpoints and raw logs
keep separate native storage locations.

```bash
uv run python -m dataos.environment --root /path/to/store list
uv run python -m dataos.environment --root /path/to/store trace task.n0002@v1
uv run python -m dataos.environment --root /path/to/store inspect task.n0002@v1
uv run python -m dataos.environment --root /path/to/store analyze eval.n0002@v1 --field observations.score
```

Transfer research evidence and adopted Harness snapshots into a fresh destination environment:

```bash
uv run python -m dataos.environment.transfer \
  --source /path/to/source-store \
  --destination /path/to/new-workspace/_environment/new-project \
  --namespace source-research
```

Configure the destination run with its own target base model and inputs. Inheritance preserves
namespaced records and provenance links; native datasets/checkpoints remain references. Model
weights, agent sessions and the source run's active task state are not transferred.
