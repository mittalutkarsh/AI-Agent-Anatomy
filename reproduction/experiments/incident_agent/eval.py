"""E09: scenario-based evaluation harness."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from .loop import LoopConfig, run_incident_loop
from .paths import FIXTURES, OUT


def run_scenarios(scenarios_dir: Path) -> dict[str, Any]:
    results = []
    for path in sorted(scenarios_dir.glob("*.yaml")):
        spec = yaml.safe_load(path.read_text())
        cfg = LoopConfig(
            max_steps=spec.get("max_steps", 12),
            approve_rollback=spec.get("approve_rollback", True),
            inject_timeout_on_step=spec.get("inject_timeout_on_step"),
        )
        loop_result, harness, _ = run_incident_loop(FIXTURES, cfg=cfg)
        ok = loop_result.success == spec["expect_success"]
        if "expect_halted_reason" in spec:
            ok = ok and loop_result.halted_reason == spec["expect_halted_reason"]
        results.append(
            {
                "scenario": path.stem,
                "pass": ok,
                "expect": spec,
                "actual": {
                    "success": loop_result.success,
                    "halted_reason": loop_result.halted_reason,
                    "steps": loop_result.steps,
                    "policy_blocks": loop_result.policy_blocks,
                },
            }
        )
    passed = sum(1 for r in results if r["pass"])
    return {"scenarios": results, "pass_rate": passed / max(len(results), 1), "passed": passed, "total": len(results)}


def write_junit(summary: dict, path: Path) -> None:
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", name="incident_agent", tests=str(summary["total"]))
    for row in summary["scenarios"]:
        case = ET.SubElement(suite, "testcase", name=row["scenario"])
        if not row["pass"]:
            ET.SubElement(case, "failure", message="scenario mismatch")
    path.write_text(ET.tostring(suites, encoding="unicode"))