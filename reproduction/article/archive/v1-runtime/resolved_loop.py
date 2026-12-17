# Article-local corrected edition. Historical experiment source is preserved.
"""E05/E08: agentic loop with policy, retries, termination."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from incident_agent.harness import Harness, SessionState
from incident_agent.policy import Decision, check_tool
from incident_agent.sim_llm import ModelOutput, ScriptedIncidentModel
from incident_agent.tools import ToolCall, execute_tool, parse_tool_call


@dataclass
class LoopConfig:
    max_steps: int = 12
    max_retries: int = 2
    approve_rollback: bool = True
    inject_timeout_on_step: int | None = None


@dataclass
class LoopResult:
    success: bool
    steps: int
    final_message: str
    halted_reason: str
    policy_blocks: int
    retries: int


def run_incident_loop(
    fixtures: Path,
    *,
    cfg: LoopConfig | None = None,
    harness: Harness | None = None,
) -> tuple[LoopResult, Harness, list[dict]]:
    cfg = cfg or LoopConfig()
    harness = harness or Harness(max_steps=cfg.max_steps)
    model = ScriptedIncidentModel()
    messages: list[dict] = [
        {
            "role": "system",
            "content": "Incident assistant for checkout-api. Use tools; cite runbooks.",
        },
        {
            "role": "user",
            "content": "6.1% errors after deploy v42 on checkout-api. Diagnose and remediate.",
        },
    ]
    approved = {"rollback_deploy"} if cfg.approve_rollback else set()
    harness.transition(SessionState.RUNNING)
    policy_blocks = 0
    retries = 0
    steps = 0
    halted = "max_steps"

    while steps < cfg.max_steps:
        steps += 1
        if cfg.inject_timeout_on_step == steps:
            harness.log("tool_error", error="timeout", step=steps)
            if retries < cfg.max_retries:
                retries += 1
                harness.log("retry", step=steps, attempt=retries)
                steps -= 1
                continue
            harness.transition(SessionState.FAILED)
            halted = "timeout_exhausted"
            break

        out: ModelOutput = model.next(messages)
        if out.thought:
            harness.log("thought", text=out.thought, mode="scripted_simulation")

        if out.kind == "text":
            messages.append({"role": "assistant", "content": out.content or ""})
            harness.log("assistant_text", content=out.content)
            if out.content and out.content.startswith("Recommendation"):
                harness.transition(SessionState.COMPLETED)
                halted = "success"
                return (
                    LoopResult(True, steps, out.content, halted, policy_blocks, retries),
                    harness,
                    messages,
                )
            if out.content == "DONE":
                halted = "model_done"
                break

        if out.kind == "tool_calls" and out.tool_calls:
            for tc_raw in out.tool_calls:
                parsed = parse_tool_call(tc_raw)
                if isinstance(parsed, str):
                    harness.log("parse_failure", detail=parsed)
                    harness.transition(SessionState.FAILED)
                    return (
                        LoopResult(False, steps, parsed, "parse_failure", policy_blocks, retries),
                        harness,
                        messages,
                    )
                pol = check_tool(parsed.name, approved=approved)
                harness.log(
                    "policy_check",
                    tool=parsed.name,
                    decision=pol.decision.value,
                    reason=pol.reason,
                )
                if pol.decision == Decision.REQUIRE_APPROVAL:
                    policy_blocks += 1
                    harness.transition(SessionState.AWAITING_APPROVAL)
                    halted = "awaiting_approval"
                    return (
                        LoopResult(
                            False,
                            steps,
                            f"blocked:{parsed.name}",
                            halted,
                            policy_blocks,
                            retries,
                        ),
                        harness,
                        messages,
                    )
                if pol.decision == Decision.DENY:
                    policy_blocks += 1
                    continue

                result = execute_tool(
                    parsed.name,
                    parsed.arguments,
                    fixtures=fixtures,
                    rag_fn=None,
                )
                harness.log(
                    "tool_result",
                    tool=parsed.name,
                    arguments=parsed.arguments,
                    result_preview=result[:200],
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tc_raw],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": parsed.id,
                        "name": parsed.name,
                        "content": result,
                    }
                )

    # A timeout already entered FAILED. Preserve that terminal decision.
    if harness.state == SessionState.RUNNING:
        harness.transition(SessionState.FAILED if halted == "max_steps" else SessionState.COMPLETED)
    final = messages[-1]["content"] if messages else ""
    return (
        LoopResult(False, steps, str(final), halted, policy_blocks, retries),
        harness,
        messages,
    )