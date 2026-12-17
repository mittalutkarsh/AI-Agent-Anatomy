"""Observation-sensitive simulated policy; actual Python tools, toy deployment."""
from bootstrap import FIXTURES
import json
from anatomy.runtime import run, Approval
from studies import environment, IncidentPolicy

state, tools = environment('high_error', 7)
result = run(IncidentPolicy(True), [dict(role='system', content='Investigate safely.'),
             dict(role='user', content='Assess checkout-api deploy v42.')], tools,
             approvals=[Approval('rollback_deploy', 'checkout-api', 'v41')])
assert result.status == 'completed' and result.calls == 5
assert result.tool_executions == 4 and state['version'] == 'v41'
print(json.dumps(dict(calls=result.calls, tools=result.tool_executions,
                     toy_version=state['version'], service_health='not measured')))
