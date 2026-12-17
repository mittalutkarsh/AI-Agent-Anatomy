"""Scripted model responses — explicitly NOT a production LLM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelOutput:
    kind: str  # "text" | "tool_calls"
    content: str | None = None
    tool_calls: list[dict] | None = None
    thought: str | None = None


class ScriptedIncidentModel:
    """Finite-state script for checkout-api v42 incident (ReAct-style)."""

    def __init__(self) -> None:
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def next(self, messages: list[dict]) -> ModelOutput:
        script = [
            ModelOutput(
                kind="tool_calls",
                thought="Need logs to confirm v42 regression.",
                tool_calls=[
                    {
                        "id": "call_logs",
                        "type": "function",
                        "function": {
                            "name": "read_logs",
                            "arguments": json.dumps({"service": "checkout-api", "lines": 10}),
                        },
                    }
                ],
            ),
            ModelOutput(
                kind="tool_calls",
                thought="Fetch rollback runbook for checkout-api.",
                tool_calls=[
                    {
                        "id": "call_rb",
                        "type": "function",
                        "function": {
                            "name": "retrieve_runbook",
                            "arguments": json.dumps(
                                {"query": "checkout-api v42 rollback error rate"}
                            ),
                        },
                    }
                ],
            ),
            ModelOutput(
                kind="tool_calls",
                thought="Quantify 5xx ratio vs baseline.",
                tool_calls=[
                    {
                        "id": "call_m",
                        "type": "function",
                        "function": {
                            "name": "metrics_query",
                            "arguments": json.dumps(
                                {"service": "checkout-api", "metric": "error_rate"}
                            ),
                        },
                    }
                ],
            ),
            ModelOutput(
                kind="tool_calls",
                thought="Ratio > threshold; request rollback to v41.",
                tool_calls=[
                    {
                        "id": "call_rb2",
                        "type": "function",
                        "function": {
                            "name": "rollback_deploy",
                            "arguments": json.dumps(
                                {"service": "checkout-api", "target_version": "v41"}
                            ),
                        },
                    }
                ],
            ),
            ModelOutput(
                kind="text",
                content=(
                    "Recommendation: rollback checkout-api to v41. "
                    "v42 payment_timeout at 200ms matches 6.1% 5xx (20× baseline)."
                ),
            ),
        ]
        if self._step >= len(script):
            return ModelOutput(kind="text", content="DONE")
        out = script[self._step]
        self._step += 1
        return out