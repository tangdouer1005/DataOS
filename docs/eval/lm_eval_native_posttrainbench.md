# PostTrainBench evaluation

The PostTrainBench evaluator is declared in
[`configs/tasks/posttrainbench/eval/task.yaml`](../../configs/tasks/posttrainbench/eval/task.yaml).
Its benchmark and model-family settings are fixed by
[`protocol.yaml`](../../configs/tasks/posttrainbench/eval/protocol.yaml). The Worker submits
and collects evaluations through `dataos-eval` in the configured execution environment.

## Evaluation lifecycle

```bash
dataos-eval submit \
  --repo /path/to/DATAOS --environment my-cluster --task-config posttrainbench \
  --task gsm8k --model-path /models/checkpoint --model-name checkpoint \
  --output-dir /runs/experiment/eval --run-root /runs/experiment \
  --gpus 1 --cpus 8 --limit -1

dataos-eval status /path/to/returned.eval_handle.json
dataos-eval collect /path/to/returned.eval_handle.json
```

Use the handle path returned by `submit`; the durable handle identifies the actual execution.
The task contract owns the scorer, question set, model-family template and generation settings.
Placement and execution tools come from the environment/run configuration.

Supported benchmark identifiers are `gsm8k`, `aime2025`, `humaneval`, `bfcl`, `gpqamain`,
`healthbench` and `arenahardwriting`. `--limit -1` evaluates the full benchmark. A probe with a
smaller limit must retain that sample scope in its report and cannot replace a full-protocol
final evaluation.

## Model templates and scoring

`dataos-eval` resolves the chat template from the model's `config.json` `model_type` and the
frozen protocol. Model labels do not select a different evaluation template. The paired training
format must emit the same turn tokens; see the
[template reference](../../configs/tasks/posttrainbench/eval/lmeval/templates/README.md).

The runner uses lm-evaluation-harness and the declared inference backend. Its output includes
`summary.json`, generated responses, scoring artifacts and a protocol content hash. A score
is recorded with the evaluated checkpoint, protocol identity and actual sample scope.

Judge-based benchmarks may separate GPU generation from network scoring. GPU jobs write
predictions on the compute host; `dataos-eval collect` completes the task's judge command using
the declared endpoint and judge model, then returns the final score. A pending judge stage does
not constitute a completed measurement.

## Reproduction

Use the same frozen question sets, templates, generation parameters and scoring definitions
for the base model and every candidate. The paper protocol allocates one H100, eight CPUs and
10 hours per target/benchmark, excluding scheduler queue time. The final PTB checkpoint is the
Leader's explicit eligible selection and must be accessible on the execution host.
