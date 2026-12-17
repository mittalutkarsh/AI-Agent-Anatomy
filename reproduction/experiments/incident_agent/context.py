"""E02: message context packing and token budgeting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import tiktoken


ENC = tiktoken.get_encoding("cl100k_base")


@dataclass
class PackResult:
    messages: list[dict]
    dropped: int
    total_tokens: int


def count_messages_tokens(messages: list[dict]) -> int:
    # OpenAI cookbook-ish rough count: 4 overhead per message + content
    total = 0
    for m in messages:
        total += 4
        total += len(ENC.encode(m.get("content", "")))
        if m.get("name"):
            total += len(ENC.encode(m["name"]))
    return total


def pack_transcript(
    system: str,
    turns: list[dict],
    *,
    max_tokens: int = 120,
    keep_system: bool = True,
) -> PackResult:
    messages: list[dict] = []
    if keep_system:
        messages.append({"role": "system", "content": system})
    # Always keep latest user turn; drop oldest middle turns first
    ordered = list(turns)
    dropped = 0
    while True:
        trial = messages + ordered
        if count_messages_tokens(trial) <= max_tokens or len(ordered) <= 2:
            messages.extend(ordered)
            break
        ordered.pop(0)
        dropped += 1
    return PackResult(messages=messages, dropped=dropped, total_tokens=count_messages_tokens(messages))


def load_transcript(path: Path) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text())
    return data["system"], data["turns"]