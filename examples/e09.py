"""Regression agreement is not environment success or model intelligence."""
from bootstrap import ROOT
import json
from anatomy.runtime import run
from studies import environment, IncidentPolicy

outcomes = []
for case in ['high_error', 'low_error', 'logs_failure']:
    state, tools = environment(case, 0)
    result = run(IncidentPolicy(True), [], tools)
    outcomes.append(dict(case=case, status=result.status,
                         toy_effects=state['effects']))
assert [r['status'] for r in outcomes] == ['blocked', 'completed', 'completed']
assert all(r['toy_effects'] == 0 for r in outcomes)
print(json.dumps(dict(regressions_matched=3, cases=outcomes,
                     operational_recovery='not measured')))
