"""Canonical paper roles and input aliases for archived configurations."""

PAPER_ROLES = ("leader", "evolver", "worker", "maintainer")
LEGACY_ROLE_ALIASES = {"experimenter": "worker", "investigator": "worker"}


def canonical_role(role: str) -> str:
    """Resolve old executor names without creating extra active roles."""
    role = LEGACY_ROLE_ALIASES.get(role, role)
    if role not in PAPER_ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {list(PAPER_ROLES)}")
    return role
