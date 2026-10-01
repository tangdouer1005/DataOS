# Runtime troubleshooting

Runtime paths, launchers, tools and cluster constraints are declared by the
[environment contract](../configs/CONTRACT.md). Check those facts against the actual deployment
before starting a research run.

## Model and dataset availability

- Prepare target checkpoints and dataset snapshots on a networked host when compute nodes
  have no network access. Copy complete snapshots to the paths declared in the run/profile.
- Check model index files and every referenced weight shard. A directory containing only
  configuration files is insufficient for training or evaluation.
- Resolve gated dataset/model access before launching jobs. Keep credentials in the native
  client environment or key-file locations used by the deployment.
- Hugging Face downloads may require `HF_HUB_DISABLE_XET=1` when the host cannot reach the
  Xet transport. Use a reachable upstream endpoint to populate the cache.

## Remote execution

- Use absolute execution-host paths. Agent-host paths do not identify files on a remote node.
- Submit through the configured lifecycle commands and poll the returned durable handle.
  Keep launch and status commands separate so a long-lived SSH connection is not required.
- If SSH authentication fails, inspect the configured agent/key and host identity. Repeated
  retries do not repair an unavailable credential.
- Set the execution environment's `PATH` to its absolute tool directory before invoking
  framework commands. For JIT compilation, CUDA libraries and compiler tools must also be
  visible on the selected node.
- Put node-specific allocation rules in the environment's resource/discipline configuration;
  GPU memory and CPU limits must match the selected partition and queue.

## Installation and deployment

The agent host and execution host need the declared package versions. Use
`scripts/sync_envs.py` to install the repository tools into the tracked execution environments,
and `scripts/doctor.py` to inspect deployment paths and installed versions.

For a checkout path that prevents editable installation, use a non-editable install and point
execution at the source directories:

```bash
uv sync --no-editable
PYTHONPATH="$PWD/src:$PWD/src/operator:$PWD/src/dataos-tools/src" \
  uv run --no-sync dataos configs/runs/my-run.json
```

## Interrupted runs

Resume the same run with `--resume`; retain its configuration, task protocol and native artifacts.
PTB keeps the previously consumed budget. A Worker resumes its native session when the saved
working directory is available; otherwise it continues durable task state in a new session.
If GPU evaluation completed but network judging is pending, collect the existing evaluation
handle rather than generating a second set of predictions.
