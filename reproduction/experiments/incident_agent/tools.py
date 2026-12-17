"""E04: tool schemas, parsing, and deterministic executors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, ValidationError

TOOL_SCHEMAS: dict[str, dict] = {
    "read_logs": {
        "type": "object",
        "properties": {"service": {"type": "string"}, "lines": {"type": "integer", "minimum": 1, "maximum": 500}},
        "required": ["service"],
        "additionalProperties": False,
    },
    "retrieve_runbook": {
        "type": "object",
        "properties": {"query": {"type": "string", "minLength": 3}},
        "required": ["query"],
        "additionalProperties": False,
    },
    "metrics_query": {
        "type": "object",
        "properties": {"service": {"type": "string"}, "metric": {"type": "string"}},
        "required": ["service", "metric"],
        "additionalProperties": False,
    },
    "rollback_deploy": {
        "type": "object",
        "properties": {"service": {"type": "string"}, "target_version": {"type": "string"}},
        "required": ["service", "target_version"],
        "additionalProperties": False,
    },
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


def parse_tool_call(payload: dict) -> ToolCall | str:
    try:
        name = payload["function"]["name"]
        raw = payload["function"]["arguments"]
        args = json.loads(raw) if isinstance(raw, str) else raw
        Draft202012Validator(TOOL_SCHEMAS[name]).validate(args)
        return ToolCall(id=payload.get("id", "call_0"), name=name, arguments=args)
    except (KeyError, json.JSONDecodeError, ValidationError) as e:
        return f"parse_error:{type(e).__name__}"


def execute_tool(name: str, args: dict[str, Any], *, fixtures: Path, rag_fn) -> str:
    if name == "read_logs":
        log = fixtures / "logs" / "checkout_api_snippet.log"
        text = log.read_text().strip().splitlines()
        n = int(args.get("lines", 20))
        return "\n".join(text[-n:])
    if name == "retrieve_runbook":
        from .rag import load_corpus, retrieve, format_rag_context

        docs = load_corpus(fixtures / "runbooks")
        hits = retrieve(args["query"], docs, k=2)
        return format_rag_context(hits) or "NO_HITS"
    if name == "metrics_query":
        if args.get("metric") == "error_rate":
            return "baseline_5xx=0.003 current=0.061 ratio=20.3"
        return "metric_unknown"
    if name == "rollback_deploy":
        return f"SIMULATED rollback {args['service']} -> {args['target_version']} scheduled"
    return "unknown_tool"


def tool_definitions() -> list[dict]:
    out = []
    for name, schema in TOOL_SCHEMAS.items():
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f"Incident tool {name}",
                    "parameters": schema,
                },
            }
        )
    return out