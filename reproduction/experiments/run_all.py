#!/usr/bin/env python3
"""Run E01–E09, write experiments/results/report.json and traces under experiments/out/."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from incident_agent.context import load_transcript, pack_transcript  # noqa: E402
from incident_agent.eval import run_scenarios, write_junit  # noqa: E402
from incident_agent.harness import Harness  # noqa: E402
from incident_agent.loop import LoopConfig, run_incident_loop  # noqa: E402
from incident_agent.memory import compact_tool_log, count_tokens  # noqa: E402
from incident_agent.paths import FIXTURES, OUT  # noqa: E402
from incident_agent.rag import load_corpus, load_queries, precision_at_k, retrieve  # noqa: E402
from incident_agent.token_sim import build_logits_fixture, load_logits, run_token_loop  # noqa: E402
from incident_agent.tools import parse_tool_call  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def e01() -> dict:
    logits_path = ROOT / "fixtures" / "logits_small.npz"
    build_logits_fixture(logits_path)
    logits = load_logits(logits_path)
    res = run_token_loop(logits, temperature=0.7, greedy=True)
    golden_ids = [0, 1, 2, 3, 4, 5, 6]
    assert res["token_ids"] == golden_ids, res
    (OUT / "e01_token_trace.json").write_text(json.dumps(res, indent=2))
    return {"experiment": "E01", "pass": True, **res}


def e02() -> dict:
    system, turns = load_transcript(FIXTURES / "transcript_30turns.json")
    packed = pack_transcript(system, turns, max_tokens=120)
    assert packed.total_tokens <= 120
    assert packed.dropped >= 0
    payload = {
        "experiment": "E02",
        "pass": True,
        "total_tokens": packed.total_tokens,
        "dropped_turns": packed.dropped,
        "message_count": len(packed.messages),
    }
    (OUT / "e02_context.json").write_text(json.dumps(packed.messages, indent=2))
    return payload


def e03() -> dict:
    docs = load_corpus(FIXTURES / "runbooks")
    queries = load_queries(FIXTURES / "queries.jsonl")
    p1s, p3s = [], []
    for q in queries:
        hits = retrieve(q["query"], docs, k=3)
        ids = [d.doc_id for d, _ in hits]
        p1s.append(precision_at_k(ids, q["relevant"], 1))
        p3s.append(precision_at_k(ids, q["relevant"], 3))
    p1, p3 = sum(p1s) / len(p1s), sum(p3s) / len(p3s)
    assert p1 >= 0.66, (p1, p3)
    rag_block = retrieve(queries[0]["query"], docs, k=2)
    prompt = "\n".join(d.doc_id for d, _ in rag_block)
    assert "deploy_rollback.md" in prompt
    payload = {"experiment": "E03", "pass": True, "precision_at_1": round(p1, 3), "precision_at_3": round(p3, 3)}
    (OUT / "e03_rag_hits.json").write_text(json.dumps(payload, indent=2))
    return payload


def e04() -> dict:
    valid = ROOT / "fixtures" / "tool_calls_valid.jsonl"
    invalid = ROOT / "fixtures" / "tool_calls_invalid.jsonl"
    ok = err = 0
    errs: dict[str, int] = {}
    for line in valid.read_text().splitlines():
        if parse_tool_call(json.loads(line)).__class__.__name__ == "ToolCall":
            ok += 1
        else:
            err += 1
    for line in invalid.read_text().splitlines():
        r = parse_tool_call(json.loads(line))
        if isinstance(r, str):
            err += 1
            key = r.split(":")[0]
            errs[key] = errs.get(key, 0) + 1
        else:
            ok += 1
    assert ok == 2 and err == 3
    payload = {"experiment": "E04", "pass": True, "valid_ok": ok, "invalid_caught": err, "error_taxonomy": errs}
    (OUT / "e04_parser.json").write_text(json.dumps(payload, indent=2))
    return payload


def e05() -> dict:
    result, harness, messages = run_incident_loop(FIXTURES, cfg=LoopConfig(approve_rollback=True))
    harness.write_trace(OUT / "e05_incident_trace.jsonl")
    events = [json.loads(ln) for ln in (OUT / "e05_incident_trace.jsonl").read_text().splitlines()]
    tool_names = [e.get("tool") for e in events if e.get("event") == "tool_result"]
    assert tool_names == ["read_logs", "retrieve_runbook", "metrics_query", "rollback_deploy"]
    assert result.success and result.halted_reason == "success"
    digest = hashlib.sha256((OUT / "e05_incident_trace.jsonl").read_bytes()).hexdigest()[:16]
    return {
        "experiment": "E05",
        "pass": True,
        "steps": result.steps,
        "trace_sha256_prefix": digest,
        "mode": "scripted_simulation_not_live_llm",
    }


def e06() -> dict:
    from incident_agent.harness import SessionState

    h = Harness()
    h.transition(SessionState.RUNNING)
    h.log("ping", ok=True)
    h.transition(SessionState.COMPLETED)
    h.write_trace(OUT / "e06_session.jsonl")
    return {"experiment": "E06", "pass": True, "events": len(h.trace)}


def e07() -> dict:
    raw = (ROOT / "fixtures" / "long_tool_log.txt").read_text()
    summary, saved = compact_tool_log(raw, max_tokens=40)
    assert "v42" in summary and "0.061" in summary
    assert saved > 0
    return {
        "experiment": "E07",
        "pass": True,
        "raw_tokens": count_tokens(raw),
        "summary_tokens": count_tokens(summary),
        "tokens_saved": saved,
        "summary": summary,
    }


def e08() -> dict:
    import yaml

    spec = yaml.safe_load((ROOT / "fixtures" / "failure_modes.yaml").read_text())
    cfg = LoopConfig(
        max_steps=spec["max_steps"],
        max_retries=spec["max_retries"],
        inject_timeout_on_step=spec["inject_timeout_on_step"],
        approve_rollback=spec["approve_rollback"],
    )
    result, harness, _ = run_incident_loop(FIXTURES, cfg=cfg)
    harness.write_trace(OUT / "e08_failure_trace.jsonl")
    assert result.halted_reason == spec["expect_halt"]
    assert result.retries == spec["max_retries"]
    return {
        "experiment": "E08",
        "pass": True,
        "halted_reason": result.halted_reason,
        "retries": result.retries,
        "steps": result.steps,
    }


def e09() -> dict:
    summary = run_scenarios(ROOT / "fixtures" / "scenarios")
    write_junit(summary, OUT / "e09_junit.xml")
    (OUT / "e09_eval.json").write_text(json.dumps(summary, indent=2))
    assert summary["passed"] == summary["total"], summary
    return {"experiment": "E09", "pass": True, **{k: summary[k] for k in ("pass_rate", "passed", "total")}}


def main() -> None:
    runners = [e01, e02, e03, e04, e05, e06, e07, e08, e09]
    report = {
        "suite": "incident_alpha",
        "llm_mode": "deterministic_scripted_simulation",
        "citations": {
            "RAG": "arXiv:2005.11401 (Lewis et al.)",
            "ReAct": "arXiv:2210.03629 (Yao et al.)",
            "tool_api": "OpenAI Chat Completions tool calling (docs)",
        },
        "experiments": [],
    }
    for fn in runners:
        print(f"Running {fn.__name__}...")
        report["experiments"].append(fn())
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()