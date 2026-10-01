"""Each CLI's own *context file* name — the file it reads as standing instructions.

    AGENTS.md (codex, kimi) · CLAUDE.md (claude) · QWEN.md (qwen)

:func:`context_filename` only reports the name. Building that file is the caller's job, because
its content is the caller's, not this package's: point ``workspace`` at a directory you control,
write the file there, and the CLI picks it up.

The CLI's config root remains shared with the host so account credentials and rotating refresh
tokens have a single authoritative store. Role context is isolated through a private working
directory for each run and role (see ``dataos.agent.llm.config.role_cwd``). Global CLI settings,
skills and connections remain available to the role agents.
"""

from __future__ import annotations

#: provider -> the name of the context file that provider reads
_CONTEXT_FILE = {
    "claude": "CLAUDE.md",
    "codex": "AGENTS.md",
    "kimi": "AGENTS.md",
    "qwen": "QWEN.md",
}


def context_filename(provider: str) -> str | None:
    """The name of the CLI's context file, or None for a provider that has none."""
    return _CONTEXT_FILE.get(provider)
