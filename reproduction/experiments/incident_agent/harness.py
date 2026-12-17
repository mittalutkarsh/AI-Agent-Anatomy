"""E06: agent harness — session lifecycle and trace emission."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class SessionState(Enum):
    CREATED = "created"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TraceEvent:
    ts: float
    event: str
    payload: dict[str, Any]

    def to_json(self) -> dict:
        return {"ts": self.ts, "event": self.event, **self.payload}


@dataclass
class Harness:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: SessionState = SessionState.CREATED
    trace: list[TraceEvent] = field(default_factory=list)
    max_steps: int = 12

    def log(self, event: str, **payload: Any) -> None:
        self.trace.append(TraceEvent(time.time(), event, payload))

    def transition(self, new: SessionState) -> None:
        self.log("state", from_state=self.state.value, to_state=new.value)
        self.state = new

    def write_trace(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for ev in self.trace:
                f.write(json.dumps(ev.to_json()) + "\n")