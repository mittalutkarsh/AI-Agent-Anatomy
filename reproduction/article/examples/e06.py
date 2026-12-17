"""E06: session state and append-only trace belong to the harness."""
from bootstrap import ROOT
import json
from incident_agent.harness import Harness, SessionState

harness = Harness()
harness.transition(SessionState.RUNNING)
harness.log('ping', ok=True)
harness.transition(SessionState.COMPLETED)
assert harness.state == SessionState.COMPLETED
assert [e.event for e in harness.trace] == ['state', 'ping', 'state']
assert harness.trace[0].payload['from_state'] == 'created'
print(json.dumps({'state': harness.state.value,
                  'events': len(harness.trace),
                  'model_calls': 0, 'tool_executions': 0}))
