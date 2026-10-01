"""Importing this package self-registers the built-in providers."""

# Native CLI backends self-register on import.
for _m in ("claude", "kimi", "qwen", "codex"):
    try:
        __import__(f"{__name__}.{_m}")
    except ImportError:
        pass  # optional provider dependency
