"""E01: probabilities and greedy tokens from the saved synthetic logits."""
from bootstrap import ROOT
import json
import numpy as np
from incident_agent.token_sim import load_logits, run_token_loop

logits = load_logits(ROOT/'experiments/fixtures/logits_small.npz')
weights = np.exp((logits[0] - logits[0].max()) / 0.7)
probabilities = weights / weights.sum()
result = run_token_loop(logits, temperature=0.7, greedy=True)
assert np.isclose(probabilities.sum(), 1.0)
assert result['token_ids'] == list(range(7))
assert 7 not in result['token_ids']  # EOS was never emitted.
print(json.dumps({'ids': result['token_ids'],
                  'chosen_probability': float(probabilities[0]),
                  'stop': 'fixture_exhausted'}))
