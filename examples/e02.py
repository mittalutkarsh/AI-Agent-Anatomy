"""Keep the objective and valid call/result groups; refuse if required data cannot fit."""
from bootstrap import FIXTURES
import json
from anatomy.context import pack

messages = [dict(role='system', content='Investigate safely.'),
            dict(role='user', content='Investigate checkout-api v42; assess rollback to v41.')]
messages += [dict(role='assistant', content='Intermediate evidence. ' * 15)] * 8
messages += [dict(role='user', content='Continue.')]
packed = pack(messages, 96, policy='objective', reserve=16)
assert packed.status == 'ready' and packed.tokens <= 80
assert messages[1] in packed.messages and messages[-1] in packed.messages
assert pack(messages, 1).status == 'required_context_exceeds_budget'
print(json.dumps(dict(status=packed.status, estimated_tokens=packed.tokens,
                     retained=packed.retained_indices)))
