# DataOS training tools

`dataos-train` implements the DataOS Runtime Layer's training interface. A `TrainSpec` describes
the base model, prepared data, training method, resources and framework environment. The backend
validates the specification, materializes native configuration and returns a launcher-independent
job. The launcher submits the job; collection produces a `TrainResult` with checkpoint paths,
metrics, status and errors.

## Installation

From the DataOS repository root:

```bash
uv sync
```

Install the selected training framework in the execution environment declared by the deployment.
LLaMA-Factory provides supervised and supported alignment methods; verl provides GRPO/RL.
The framework environments and repository tool versions are pinned in the environment contract.

## Discover methods and parameters

```bash
dataos-train capabilities
dataos-train capabilities llamafactory
dataos-train schema --backend llamafactory
dataos-train schema --method sft
```

Use these outputs to choose an available backend/method and its typed parameters. The task
contract determines which training settings are agent-controlled and which are frozen.

## TrainSpec

```python
from dataos_train import TrainSpec

spec = TrainSpec(
    name="experiment",
    backend="llamafactory",
    base_model="/models/Qwen3-1.7B-Base",
    run_dir="/runs/experiment/train",
    dataset={"path": "/runs/experiment/train.jsonl", "format": "alpaca"},
    method={"kind": "sft", "finetuning_type": "lora", "learning_rate": 1.5e-4},
    resources={"nodes": 1, "gpus": 1, "cpus": 8, "time_h": 6},
    env={
        "backends": {"llamafactory": "/envs/llamafactory"},
        "deploy_root": "/path/to/DATAOS",
    },
)
```

Input/output paths, base-model identity and execution resources come from the task/run context.
Placement choices such as partition, queue and node are resolved by the configured launcher.
Native configuration is rendered from the specification.

## CLI lifecycle

```bash
dataos-train validate trainspec.json
dataos-train build trainspec.json --repo /path/to/DATAOS --environment my-cluster
dataos-train submit /runs/experiment/train/job.json \
  --repo /path/to/DATAOS --environment my-cluster
dataos-train status /runs/experiment/train/handle.json
dataos-train logs /runs/experiment/train/handle.json --tail 50
dataos-train collect /runs/experiment/train/handle.json
```

`build` prints the rendered job and writes its assets into `run_dir`. `submit` returns a durable
handle without waiting for training. Use the returned handle path for status, logs and collection.
`--qos`, `--nodelist` and `--partition` select deployment-supported placement choices. Blocking
execution is also available:

```bash
dataos-train run trainspec.json --repo /path/to/DATAOS --environment my-environment
```

The environment selects local or Slurm execution. `collect` requires a terminal job and writes
`result.json`; `cancel` stops the job identified by a handle. Successful training normalizes
outputs to a complete Hugging Face `final_model` directory, including adapter merging where
required by the backend.

## Python API

```python
from dataos_train import get_backend
from dataos_train.stage import TrainStage

stage = TrainStage.from_repo("/path/to/DATAOS", "my-cluster")
job = stage.prepare(spec)
handle = stage.submit(spec)
status = stage.status(handle)
# Collect after status.is_terminal() becomes true.
result = get_backend(spec.backend).collect(handle.run_dir)
print(result.model_path, result.metrics)
```

`prepare()` validates schema, backend requirements and storage before building. The stage loads
deployment facts from `env.yaml`; the launcher resolves resources and placement. `TrainResult`
contains a `report_fragment` for the Worker execution report.

## Online operators and model jobs

Online operators interact with training through the backend-neutral select/reweight/step hook
protocol. Configure them through `TrainSpec.online_ops`; external operator packages publish
implementations through `dataos_train.online_ops`.

```python
from dataos_train import OnlineOpSpec

spec.online_ops = [
    OnlineOpSpec(op="loss_reweight", hook="reweight", params={"alpha": 1.0})
]
```

Offline model jobs produce per-record losses or gradient features for subsequent data selection:

```bash
dataos-train modeljob-validate modeljob.json
dataos-train modeljob-build modeljob.json
dataos-train modeljob-collect /runs/modeljob
```

The full operator/model-job contracts are described in [online_ops.md](online_ops.md).
