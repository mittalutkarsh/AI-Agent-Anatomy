"""Objective retention and atomic tool-exchange packing under an estimated budget."""
from copy import deepcopy
from dataclasses import dataclass
import json
import tiktoken

ENC = tiktoken.get_encoding('cl100k_base')

def count_messages(messages):
    """Experiment estimator, not provider billing: four overhead + serialized fields."""
    total = 0
    for message in messages:
        total += 4
        for key, value in message.items():
            if value is not None:
                text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(',', ':'))
                total += len(ENC.encode(text))
    return total

def groups(messages):
    """Call batches and every matching observation are indivisible and validated."""
    result = []; i = 0
    while i < len(messages):
        message = messages[i]
        if message.get('role') == 'tool':
            raise ValueError('orphan tool observation')
        batch = message.get('tool_calls') or []
        indices = [i]
        if batch:
            ids = [call['id'] for call in batch]
            if len(ids) != len(set(ids)):raise ValueError('duplicate call IDs')
            actual = []
            for j in range(i+1, i+1+len(batch)):
                if j >= len(messages) or messages[j].get('role') != 'tool':
                    raise ValueError('incomplete tool batch')
                actual.append(messages[j].get('tool_call_id')); indices.append(j)
            if sorted(actual) != sorted(ids):raise ValueError('observation IDs do not match batch')
        result.append(indices); i += len(indices)
    return result

@dataclass
class Packed:
    messages: list
    tokens: int
    status: str
    retained_indices: list
    required_tokens: int

def pack(messages, budget, *, policy='objective', reserve=0):
    if budget < 0 or reserve < 0:raise ValueError('budgets must be nonnegative')
    if policy not in {'fifo','objective'}:raise ValueError('unknown packing policy')
    available = budget-reserve
    units = groups(messages)
    system = {i for i,m in enumerate(messages) if m['role'] in {'system','developer'}}
    users = [i for i,m in enumerate(messages) if m['role'] == 'user']
    if not users:raise ValueError('an explicit user objective is required')
    mandatory = system | {users[-1]} | ({users[0]} if policy == 'objective' else set())
    pinned = {u for u,g in enumerate(units) if set(g) & mandatory}
    required_indices = sorted(i for u in pinned for i in units[u])
    required_tokens = count_messages([messages[i] for i in required_indices])
    if required_tokens > available:
        return Packed([],0,'required_context_exceeds_budget',[],required_tokens)
    retained = set(range(len(units)))
    def selected():return sorted(i for u in retained for i in units[u])
    for u in range(len(units)):
        indices = selected()
        if count_messages([messages[i] for i in indices]) <= available:break
        if u not in pinned:retained.remove(u)
    indices = selected(); values = deepcopy([messages[i] for i in indices])
    tokens = count_messages(values)
    if tokens > available:return Packed([],0,'required_context_exceeds_budget',[],required_tokens)
    return Packed(values,tokens,'ready',indices,required_tokens)
