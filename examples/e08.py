"""Termination, approval and limits have distinct outcomes."""
from bootstrap import FIXTURES
import json
from anatomy.runtime import run, SequenceModel, reply, call, Tool

schema = dict(type='object', properties={}, additionalProperties=False)
tool = Tool('read', schema, lambda: 'evidence')
model = SequenceModel([reply(calls=[call('read', {}, 'c1')])])
limited = run(model, [dict(role='user', content='Investigate')], [tool], max_calls=1)
assert limited.status == 'limited' and limited.calls == 1
assert limited.final_message is None
final = run(SequenceModel([reply('Evidence is insufficient.')]), [], [])
assert final.status == 'completed' and final.calls == 1
print(json.dumps(dict(status=limited.status, reason=limited.reason,
                     final_message=limited.final_message, calls=limited.calls)))
