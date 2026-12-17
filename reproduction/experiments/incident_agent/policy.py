"""E08: permission policy for side-effecting tools."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Decision(Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass
class PolicyResult:
    decision: Decision
    reason: str


DANGEROUS = {"rollback_deploy", "shell"}


def check_tool(tool_name: str, *, approved: set[str]) -> PolicyResult:
    if tool_name in DANGEROUS and tool_name not in approved:
        return PolicyResult(Decision.REQUIRE_APPROVAL, f"{tool_name} needs human approval")
    if tool_name in DANGEROUS and tool_name in approved:
        return PolicyResult(Decision.ALLOW, "pre-approved")
    return PolicyResult(Decision.ALLOW, "read-only or safe tool")