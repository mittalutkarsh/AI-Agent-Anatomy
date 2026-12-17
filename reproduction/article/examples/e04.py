"""E04: a parsed call is eligible for policy, not authorized execution."""
from bootstrap import ROOT
import json
from incident_agent.tools import parse_tool_call, ToolCall

base = ROOT/'experiments/fixtures'
valid = [json.loads(s) for s in (base/'tool_calls_valid.jsonl').read_text().splitlines()]
invalid = [json.loads(s) for s in (base/'tool_calls_invalid.jsonl').read_text().splitlines()]
accepted = [parse_tool_call(c) for c in valid]
rejected = [parse_tool_call(c) for c in invalid]
assert all(isinstance(c, ToolCall) for c in accepted)
assert all(isinstance(c, str) for c in rejected)
assert isinstance(accepted[0].arguments, dict)
print(json.dumps({'accepted': len(accepted),
                  'rejected': len(rejected), 'errors': rejected}))
