# Code-agent CLI interface

`dataos_agent` provides a provider-neutral interface to installed code-agent CLIs. DataOS uses
it for Leader, Evolver, Worker and Maintainer calls, retaining native tools, permissions,
sessions and event streams.

Supported backends are Claude, Kimi, Qwen and Codex. Install and authenticate the chosen CLI
on the agent host, then install DataOS dependencies with `uv sync`.

## Call an agent

```python
from dataos_agent import query

result = query(
    "Describe the files in this workspace.",
    provider="codex",
    workspace="/path/to/workspace",
    tools=True,
)
print(result.status, result.text, result.session_id)
```

`query()` is synchronous; `aquery()` provides the corresponding asynchronous call. `Client`
supports streaming and multiple turns within a session.

## Structured output

```python
from pydantic import BaseModel
from dataos_agent import query

class Plan(BaseModel):
    objective: str
    steps: list[str]

result = query(
    'Return JSON with "objective" and "steps".',
    provider="claude",
    schema=Plan,
)
print(result.data)
```

The interface parses and validates the structured payload. Invalid output raises
`OutputParseError`.

## Configuration and results

| Setting | Purpose |
|---|---|
| `provider`, `model` | Native CLI and its model |
| `instructions`, `effort` | Role instructions and reasoning setting |
| `tools`, `permission` | Tool availability and approval behavior |
| `workspace` | Native working directory |
| `timeout`, `idle_timeout`, `net_retries` | Call duration, inactivity detection and reconnect policy |
| `extra` | Provider-specific arguments and explicit session resumption |

`Result` contains text, structured data, status, errors, usage, steps and session identity.
Network interruptions use bounded reconnects with the saved native session. The DataOS
controller separately records invocation evidence and resolves role settings from the assigned
Harness version.

See [usage](USAGE.md) for streaming calls and [the API reference](API.md) for argument and
result contracts.
