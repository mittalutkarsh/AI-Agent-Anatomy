"""Extract observed facts and enforce even a zero-token summary cap."""
from bootstrap import FIXTURES
import json
from anatomy.memory import compact

raw = 'deploy version=v42\npayment_timeout ms=800\nerror_rate=0.061'
result = compact(raw, 64)
assert 'payment_timeout_ms=800' in result['summary']
assert compact(raw, 0)['summary'] == ''
assert all(compact(raw, cap)['tokens'] <= cap for cap in range(65))
print(json.dumps(result))
