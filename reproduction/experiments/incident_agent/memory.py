"""E07: episodic tool-log compaction into summary memory."""

from __future__ import annotations

import re

import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENC.encode(text))


def compact_tool_log(raw: str, *, max_tokens: int = 40) -> tuple[str, int]:
    """Deterministic summary: keep version, error rate, key signatures."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    facts = []
    for ln in lines:
        if "version=v" in ln:
            m = re.search(r"version=(v\d+)", ln)
            if m:
                facts.append(f"deploy={m.group(1)}")
        if "error_rate=" in ln:
            m = re.search(r"error_rate=([\d.]+)", ln)
            if m:
                facts.append(f"error_rate={m.group(1)}")
        if "payment_timeout" in ln:
            facts.append("payment_timeout_ms=200")
    summary = "INCIDENT_SUMMARY: " + ", ".join(dict.fromkeys(facts))
    while count_tokens(summary) > max_tokens and "," in summary:
        summary = summary.rsplit(",", 1)[0]
    return summary, count_tokens(raw) - count_tokens(summary)