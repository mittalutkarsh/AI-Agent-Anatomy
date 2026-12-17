# AI Agent Anatomy: from the next token to a controlled execution loop

## One simulated checkout incident, nine mechanism demonstrations and three controlled local studies.

![Actual loopback capture: two scripted tool calls, two Python results, then a final reply.](../gifs/fig-print-e05.gif)
Figure. Actual loopback capture: two scripted tool calls, two Python results, then a final reply.

A recommendation arrives in the incident channel: roll checkout-api back to v41. Before you act, you need to know which program requested the change and which program can execute it.

The fixture reports 6.1% errors after deploy v42. This article opens the system from the next-token distribution to policy-controlled execution, then tests its stopping behavior.

All model responses are scripted simulations. Python actually parses schemas, retrieves fixture documents and updates messages. The rollback executor returns a simulated scheduling receipt; service recovery is not measured.

Read the complete explanation here; the companion adds controlled playback, optional JSON and executable downloads. The whole series lives at [AI Agent Anatomy](https://mittalutkarsh.github.io/AI-Agent-Anatomy/).

## Part 1: Inputs and evidence

### Token generation: one conditional choice at a time

A message proposes rolling checkout-api back to v41. Before it can become an action, it must first be generated as a sequence of tokens.

![Softmax converts vocabulary logits into a next-token probability distribution.](../gifs/eq-p1-01-tokens.gif)

A decoder predicts a continuation; the application decides what that continuation is allowed to do.

![E01: softmax and greedy selection on authored logits; no neural model runs.](../gifs/fig-print-e01.gif)
Figure. E01: softmax and greedy selection on authored logits; no neural model runs.

A tokenizer maps text to integer IDs. A token can represent a word fragment, punctuation or whitespace; a function name can span several tokens. The decoder receives IDs, maps them to vectors and applies repeated attention and feed-forward layers. Its final hidden state is projected to one logit per vocabulary entry. Softmax normalizes those scores. Sampling or choosing the largest probability produces the next ID, which becomes part of the prefix for another prediction. [Radford et al., Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) describes a causal Transformer language model; [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762) introduces the attention architecture in an encoder–decoder system, rather than documenting today’s chat API internals.

Causal attention prevents a position from attending to future tokens. Query, key and value projections let a position weight information from permitted earlier positions; the weighted information is transformed through the layer. This is a learned computation over the available prefix, not a database lookup guaranteeing truth. A serving system can cache previous attention keys and values to avoid recomputing the whole prefix. That inference cache is distinct from model weights and from the application’s conversation store.

In E01, first locate prefix, logits, probabilities and selection. Play one step: the bar heights are computed by softmax, the selected token joins the prefix, and the next row becomes active. The first chosen probability is 0.9932. This makes the numerical transformation visible before introducing messages or tools.

The demonstration reads a finite table of authored logits. It does not run a neural network. Each successive row was written in advance and is not recalculated from the changed prefix. Its terminal condition is table exhaustion, not a measured end-of-sequence prediction. Greedy selection ignores temperature scaling that leaves the maximum unchanged; a sampling decoder can respond differently. The code demonstrates normalization and rollout bookkeeping, not a model’s ability to reason about incidents.

A chat interface adds another representation layer. It starts with records carrying roles and content, then a model-specific chat template serializes their boundaries into the token stream. For example, Zephyr-style templates use role delimiters such as <|user|> and <|assistant|>; other models use different control sequences. These markers have assigned token IDs in a compatible tokenizer. Merely writing the word “system” in ordinary text does not create the same trained boundary. [Hugging Face Transformers, Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) explains this serialization and the generation prompt that opens the next assistant turn.

Use the template and tokenizer distributed with the chosen model. Applying a template twice, duplicating beginning/end markers, or forgetting the assistant generation prefix changes the input. An API provider may perform serialization internally; its messages JSON is a public contract, while its exact hidden template may be undisclosed. Our later OpenAI-shaped wire example therefore shows roles and JSON fields without claiming to reveal OpenAI’s internal special tokens.

Two loops are now distinct. Token generation grows one model response inside inference. An agent loop finishes that response, lets application code interpret it, and may make another model call with new evidence. A tool invocation is not a special Python capability of the softmax layer; it is an agreed output representation interpreted by another program.

Run [e01.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e01.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Keep tokenization, message serialization and application execution separate when debugging a malformed call.

Next question: A valid template still cannot fit unlimited history. The next boundary is deciding which context the model actually receives.

Worked example:

```
Step 1: Token step 1: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout      4            1       1.0068     0.993243
-             −4  1.08801e-05       1.0068  1.08066e-05
api           −4  1.08801e-05       1.0068  1.08066e-05
▁v            −4  1.08801e-05       1.0068  1.08066e-05
42            −4  1.08801e-05       1.0068  1.08066e-05
▁rollback     −4  1.08801e-05       1.0068  1.08066e-05
▁ok           −4  1.08801e-05       1.0068  1.08066e-05
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose ▁checkout; prefix length 1.

Step 2: Token step 2: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout     −4  1.08801e-05       1.0068  1.08066e-05
-              4            1       1.0068     0.993243
api           −4  1.08801e-05       1.0068  1.08066e-05
▁v            −4  1.08801e-05       1.0068  1.08066e-05
42            −4  1.08801e-05       1.0068  1.08066e-05
▁rollback     −4  1.08801e-05       1.0068  1.08066e-05
▁ok           −4  1.08801e-05       1.0068  1.08066e-05
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose -; prefix length 2.

Step 3: Token step 3: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout     −4  1.08801e-05       1.0068  1.08066e-05
-             −4  1.08801e-05       1.0068  1.08066e-05
api            4            1       1.0068     0.993243
▁v            −4  1.08801e-05       1.0068  1.08066e-05
42            −4  1.08801e-05       1.0068  1.08066e-05
▁rollback     −4  1.08801e-05       1.0068  1.08066e-05
▁ok           −4  1.08801e-05       1.0068  1.08066e-05
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose api; prefix length 3.

Step 4: Token step 4: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout     −4  1.08801e-05       1.0068  1.08066e-05
-             −4  1.08801e-05       1.0068  1.08066e-05
api           −4  1.08801e-05       1.0068  1.08066e-05
▁v             4            1       1.0068     0.993243
42            −4  1.08801e-05       1.0068  1.08066e-05
▁rollback     −4  1.08801e-05       1.0068  1.08066e-05
▁ok           −4  1.08801e-05       1.0068  1.08066e-05
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose ▁v; prefix length 4.

Step 5: Token step 5: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout     −4  1.08801e-05       1.0068  1.08066e-05
-             −4  1.08801e-05       1.0068  1.08066e-05
api           −4  1.08801e-05       1.0068  1.08066e-05
▁v            −4  1.08801e-05       1.0068  1.08066e-05
42             4            1       1.0068     0.993243
▁rollback     −4  1.08801e-05       1.0068  1.08066e-05
▁ok           −4  1.08801e-05       1.0068  1.08066e-05
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose 42; prefix length 5.

Step 6: Token step 6: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout     −4  1.08801e-05       1.0068  1.08066e-05
-             −4  1.08801e-05       1.0068  1.08066e-05
api           −4  1.08801e-05       1.0068  1.08066e-05
▁v            −4  1.08801e-05       1.0068  1.08066e-05
42            −4  1.08801e-05       1.0068  1.08066e-05
▁rollback      4            1       1.0068     0.993243
▁ok           −4  1.08801e-05       1.0068  1.08066e-05
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose ▁rollback; prefix length 6.

Step 7: Token step 7: temperature 0.7; exponentiate shifted logits, normalize across all tokens, then choose argmax.
token      logit       weight  sum weights  probability
▁checkout     −4  1.08801e-05       1.0068  1.08066e-05
-             −4  1.08801e-05       1.0068  1.08066e-05
api           −4  1.08801e-05       1.0068  1.08066e-05
▁v            −4  1.08801e-05       1.0068  1.08066e-05
42            −4  1.08801e-05       1.0068  1.08066e-05
▁rollback     −4  1.08801e-05       1.0068  1.08066e-05
▁ok            4            1       1.0068     0.993243
<|eos|>      0.5   0.00673795       1.0068   0.00669242
→ Choose ▁ok; prefix length 7.
```

The full version, with a live panel: [Token generation](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-1-inputs-and-evidence.html#tokens)

### Conversation context: retain the task through packing

The incident discussion grows, and the next request exceeds its input budget. Removing old messages makes it shorter—but can also remove the task.

![Pack instructions, original objective, history and evidence into input budget B minus output reserve R.](../gifs/eq-p1-02-context.gif)

Context management is a constrained selection problem with protocol and task invariants.

![C1: at a 96-token budget, preserve the objective or explicitly refuse; no answer quality is measured.](../gifs/fig-print-e02.gif)
Figure. C1: at a 96-token budget, preserve the objective or explicitly refuse; no answer quality is measured.

An application generally assembles instructions, a user objective, selected history, tool schemas and retrieved material for inference. Conversation storage is not evidence that every stored message reaches the model. Inspect the next effective request. Provider-managed sessions or prefix caching can change where state is stored and computed; they do not remove the need to know what was retained.

Watch the E02 animation’s history column and budget gauge. Successive FIFO removals reduce the estimate from 169 to 117 against 120. This illustrates eviction mechanically. It also discards the original user objective: a fitting payload can be semantically incomplete. Its unmatched teaching tool rows are counting fixtures, not provider-ready messages. Use the complete call-ID protocol in the loop example for an actual request.

The executable packer first groups an assistant tool-call batch with every matching tool observation. It refuses duplicate, orphan or missing IDs. It then pins system/developer instructions, the first user objective and latest user turn, evicts whole oldest unpinned groups, and recounts the result. If the mandatory set does not fit, it returns required_context_exceeds_budget and makes no request. It does not silently exceed the cap or report an empty request as a retained objective.

Pinning the first user message is an explicit baseline policy, not a universal definition of the task. Real users can revise objectives, and a long first message may contain expendable material. A production application can store a versioned task record with an explicit update rule. Summarizing or replacing that record needs separate fidelity tests and a way to recover its source. Preserve later corrections rather than granting the oldest instruction permanent authority.

Controlled study C1 tests the narrower retention hypothesis. FIFO and objective packing receive identical histories, budgets and tokenizer estimates; both retain system instructions and the latest user message. Only objective packing additionally pins the first request. Five seeds create twenty histories each; seven budgets produce 1400 policy executions. Each pair shares its input, so the comparison isolates the packing choice.

Among the 500 conditions where the mandatory objective set fits, FIFO retains it in 174 and objective packing in 500. Across all conditions per policy, objective packing refuses 200 too-small requests, while FIFO sends every request. At the smallest budgets FIFO’s apparent availability comes with objective loss. The result establishes an enforced retention invariant and a coverage tradeoff; it does not show that a model answers better.

The estimator uses cl100k_base over serialized message values plus fixed per-message overhead. It is held constant between policies. It is not a provider billing count. Reserve output space and account separately for schemas, provider formatting and other multimodal inputs before deploying the policy. Pair integrity and objective retention are assertions alongside token count, rather than consequences of a shorter string.

Run [e02.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e02.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Treat “fits,” “contains the objective,” and “contains valid call/result groups” as separate checks.

Next question: Retaining a question cannot supply a missing runbook. Retrieval adds external evidence to the request.

Worked example:

```
Step 1: Remove 0 oldest turns; recount the retained message list.
payload       tokens  budget  dropped  fits
checkout-api     169     120        0    no
→ 169 estimated tokens; keep packing

Step 2: Remove 1 oldest turns; recount the retained message list.
payload       tokens  budget  dropped  fits
checkout-api     149     120        1    no
→ 149 estimated tokens; keep packing

Step 3: Remove 2 oldest turns; recount the retained message list.
payload       tokens  budget  dropped  fits
checkout-api     135     120        2    no
→ 135 estimated tokens; keep packing

Step 4: Remove 3 oldest turns; recount the retained message list.
payload       tokens  budget  dropped  fits
checkout-api     117     120        3   yes
→ 117 estimated tokens; send the retained context
```

The full version, with a live panel: [Conversation context](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-1-inputs-and-evidence.html#context)

### Retrieval: build a stable index, then test its blind spots

The logs show an error spike after deploy v42. The rollback rule is in a runbook outside the conversation.

![Cosine similarity compares query and document vectors after normalization.](../gifs/eq-p1-03-retrieval.gif)

Retrieval selects evidence; a separate generator may use that evidence to answer.

![C2: fixed corpus/query comparison; ranking ties here do not imply semantic matching.](../gifs/fig-print-e03.gif)
Figure. C2: fixed corpus/query comparison; ranking ties here do not imply semantic matching.

A retrieval pipeline chooses a corpus, splits documents into passages, computes representations and stores source IDs. At query time it applies the compatible query transformation, scores candidates, filters them and formats selected passages into context. Too-large chunks dilute matches; too-small chunks can separate a rule from its conditions. Our two short runbooks are whole documents, so chunking is deliberately held fixed rather than evaluated.

TF-IDF represents a passage using weighted lexical features. Term frequency reflects occurrences in that passage; inverse document frequency reduces the influence of corpus-common terms. English stop-word removal and unigram/bigram features determine what can match. A fixed index fits vocabulary and IDF on documents once, then transforms queries with those fitted parameters. Adding or removing documents requires rebuilding or versioning the index. [scikit-learn, Text feature extraction](https://scikit-learn.org/1.5/modules/feature_extraction.html#text-feature-extraction) documents the implementation used here.

Dense retrieval instead learns representations intended to match some semantically related expressions without exact word overlap. It still needs corpus/version control, relevance labels and failure analysis. [Lewis et al., Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) combines a learned dense retriever with a generator; our lexical demonstration performs no generation and is not a reproduction of that paper’s learned system.

Play the E03 architecture from query to ranking to evidence. The rollback query first yields scores 0.2129 and 0.0971. Positive hits acquire document IDs before being formatted into context; the unrelated query reaches an explicit empty branch. These are cosine scores, not truth probabilities. The preserved demonstration refits on documents plus each query. That query-dependent baseline illustrates scoring, but it is not a persistent fixed index.

The runnable implementation exposes FixedIndex.search and never fits on a query. Its dependency is injected into the retrieval tool: a spy regression verifies that the injected callable is actually invoked. This matters because a parameter called retriever can look configurable while being ignored inside the executor. Keep indexing and tool dispatch independently testable.

Study C2 compares corpus-only fitting with the query-fitted baseline on the same candidate sets. Five seeds, four distractor counts, three query families and five wording variants produce 600 policy executions. Two families have one relevant runbook each; the third has no relevant document. Exact, reordered, polite, misspelled and paraphrased queries share labels declared before scoring. Distractors come from unrelated topics with occasional operational vocabulary.

Both policies achieve 158/200 top-one matches, recall at two 166/200, and mean reciprocal rank at two 0.81. Both return no hits for all 100 deliberately out-of-vocabulary queries. Top-one accuracy falls to 20/40 for misspellings and 18/40 for paraphrases. There is no ranking advantage for fixed fitting in these conditions. Its verified benefit is representation stability and avoiding per-query fitting, not proven semantic matching.

A no-hit result on an out-of-vocabulary question is an easy negative; harder irrelevant questions can share many words with a runbook. The corpus and query families are small and authored. Seeds vary distractors, not human search behavior, and the same relevant documents recur. Treat aggregate counts as finite-case descriptions. Test real query distributions and access-filtered passages before selecting a retriever or threshold.

Use conventional metrics with explicit denominators. Top-one accuracy asks whether the first hit is relevant; recall at two asks whether the labeled relevant passage appears in the first two; reciprocal rank at two rewards its earlier position within that cutoff. E03’s custom precision helper divides by the smaller of cutoff and relevant-set size and rewards an empty answer on empty labels. It is not conventional precision. For its first returned list, one of two hits is relevant: observed-list precision is 0.5. Missing results count as misses when using a fixed cutoff.

Retrieved passages remain untrusted data. Preserve IDs and versions, keep them distinguishable from system instructions, and check permissions before retrieval. A passage proposing rollback supplies evidence for a decision; it does not authorize a deployment change.

Run [e03.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e03.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
"""Fit the document index once; transform each query without refitting."""
from bootstrap import FIXTURES
import json
from anatomy.retrieval import Document, FixedIndex

index = FixedIndex([Document(p.name, p.read_text())
                    for p in sorted((FIXTURES/'runbooks').glob('*.md'))])
hits = index.search('checkout-api rollback deploy v42')
assert hits and index.fit_count == 1
assert index.search('quantum chromodynamics') == []
print(json.dumps(dict(documents=[h['doc_id'] for h in hits], fit_count=index.fit_count)))
```

Engineering implication: Version the index, preserve provenance, and evaluate retrieval separately from answer generation.

Next question: The model can request retrieval itself if the application supplies an explicit function contract.

Worked example:

```
Step 1: q1: rank positive TF-IDF cosine hits; format evidence, without answer generation.
document            rank     cosine
deploy_rollback.md     1   0.212915
log_patterns.md        2  0.0971199
→ 2 hits; 945 characters in formatted evidence.

Step 2: q2: rank positive TF-IDF cosine hits; format evidence, without answer generation.
document         rank    cosine
log_patterns.md     1  0.129261
→ 1 hits; 449 characters in formatted evidence.

Step 3: q3: rank positive TF-IDF cosine hits; format evidence, without answer generation.
document          rank  cosine
no positive hits     —       —
→ 0 hits; 0 characters in formatted evidence.
```

The full version, with a live panel: [Retrieval](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-1-inputs-and-evidence.html#retrieval)

## Part 2: Actions and control

A message can now carry evidence. The next question is whether that message merely describes an action or becomes an authorized function invocation.

### Tool calling: structured output is still a proposal

The response names rollback_deploy. Nothing should happen until its arguments and permission are checked.

![Decoding, structural validation and authorization are independent preconditions.](../gifs/eq-p2-04-tool-contracts.gif)

The model returns a named request; the harness decides whether and how to execute it.

![E04/current runtime: JSON decoding and schema validation precede scoped approval.](../gifs/fig-print-e04.gif)
Figure. E04/current runtime: JSON decoding and schema validation precede scoped approval.

A tool definition describes a function name, purpose and parameter schema in the request. The model can return a function name and an arguments string rather than final prose. In the OpenAI Chat Completions protocol, that string contains JSON and each call carries an ID. Decode the string, look up a registered function and validate the resulting object. Do not evaluate it as Python or dispatch arbitrary names generated by the model. [OpenAI, Function calling guide](https://developers.openai.com/api/docs/guides/function-calling) describes the public tool-call exchange.

The E04 animation highlights the response representation, then the decoded dictionary and schema gate. It accepts 2 valid fixtures and rejects 3 malformed fixtures: a disallowed log length, unknown name and invalid JSON. Their categories include ValidationError, KeyError and JSONDecodeError. The existing teaching parser also permits dictionaries as a local convenience; the wire adapter enforces the protocol’s string representation.

JSON Schema can require a field, constrain numeric ranges and reject extra properties. [JSON Schema, validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation) specifies these structural assertions. Our current tools additionally constrain service to checkout-api and rollback target to v41. Schema validity cannot establish that the caller owns that service or that rollback is operationally wise. Permission and evidence are separate gates.

Approval fails closed. The runtime starts with no granted approvals and compares a side-effecting request against an explicit tuple of tool, service and target version. A grant for another service or version does not match. The code preflights the entire batch before executing its first function, so an unapproved later call cannot leave an earlier operation partially dispatched. That is a local policy choice; a production service still needs authenticated identities, resource authorization, expiry and revocation.

An assistant message can include both content and several tool calls. Preserve that complete message once, then append one tool-role observation per call ID. Splitting it into repeated single-call assistant turns changes the protocol and loses batch identity. A parallel-capable protocol does not require concurrent executors: our runtime executes a validated batch sequentially. Parallel execution would additionally require independence rules, cancellation and deterministic result association.

An executor exception becomes a structured error observation correlated to its call ID. That lets a subsequent policy distinguish missing evidence from success. Invalid schemas and missing authorization instead stop before dispatch here. Neither behavior proves universal tool safety: schemas cannot validate the truth of returned text, and a function wrapper is not an operating-system sandbox.

The next section shows complete requests and responses for a named protocol. Follow the exact function name, JSON-string arguments and call ID through the exchange; those fields are the bridge between generated output and executable application code.

Run [e04.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e04.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Keep registration, decoding, validation, scoped authorization and result correlation visible and separately tested.

Next question: Accepted calls need an orchestrator that returns their observations to the model and knows when to stop.

Worked example:

```
Step 1: Call c1: decode JSON and validate the tool schema; policy remains separate.
call ID   function  accepted / error class
c1       read_logs                accepted
→ Eligible for policy; no tool executed.

Step 2: Call c2: decode JSON and validate the tool schema; policy remains separate.
call ID         function  accepted / error class
c2       rollback_deploy                accepted
→ Eligible for policy; no tool executed.

Step 3: Call b1: decode JSON and validate the tool schema; policy remains separate.
call ID   function  accepted / error class
b1       read_logs         ValidationError
→ Rejected before execution: parse_error:ValidationError.

Step 4: Call b2: decode JSON and validate the tool schema; policy remains separate.
call ID      function  accepted / error class
b2       unknown_tool                KeyError
→ Rejected before execution: parse_error:KeyError.

Step 5: Call b3: decode JSON and validate the tool schema; policy remains separate.
call ID       function  accepted / error class
b3       metrics_query         JSONDecodeError
→ Rejected before execution: parse_error:JSONDecodeError.
```

The full version, with a live panel: [Tool calling](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-2-actions-and-control.html#tool-contracts)

### The agent loop: one architecture, repeated execution

A log result returns from Python. The next model call must receive it, together with the assistant call that requested it.

![A model proposes an action; the harness returns an observation and extends the context.](../gifs/eq-p2-05-agent-loop.gif)

Repeated model calls become an agent loop only through the application’s explicit control flow.

![Actual loopback capture: two scripted tool calls, two Python results, then a final reply.](../gifs/fig-print-e05.gif)
Figure. Actual loopback capture: two scripted tool calls, two Python results, then a final reply.

Read the architecture before pressing Play: context → model API → response parser → harness → tool execution → observation → updated context. The model owns proposal generation. The harness owns the loop, data conversion, permissions, execution and storage. Component positions stay fixed while different iterations activate the same route. Text next to an active component is an excerpt of the actual captured value, not an invented explanation of hidden reasoning.

The E05 animation executes a scripted incident policy. Call one requests logs; subsequent calls request a runbook, metrics and rollback; the final call returns a recommendation. Python actually executes the fixture-backed functions. There are 5 model calls, 4 tool executions and 11 final messages. The rollback result says simulated scheduling, so the final recommendation does not establish restored service health. Approval is explicitly pre-granted in this demonstration.

Watch the observation envelope and context strips rather than only the arrows. The raw tool result acquires role tool and the assistant’s call ID. The assistant call and observation are appended together before the next request. Reusing a stale request would make the model blind to that execution. Sending only the result would omit why it was requested and which function produced it.

For a concrete wire boundary we use the text/function subset of OpenAI Chat Completions: POST /v1/chat/completions with model, messages, tools and parallel_tool_calls. The production endpoint is https://api.openai.com/v1/chat/completions; our capture uses a loopback-only implementation and the deliberately local model name local-simulated-policy. No provider is contacted. The full requests, responses and updated history are reproduced below and available as [wire.json](https://mittalutkarsh.github.io/AI-Agent-Anatomy/evidence/v2/wire.json). [OpenAI, Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) defines the public envelope; provider/model support must be checked before replacing the adapter.

The captured first response retains the content “I will inspect the logs and error rate.” alongside two calls. Each function.arguments is a JSON string, not a nested arguments object. The harness validates both calls and executes logs and metrics. The updated request contains the original instructions and user request, that single assistant batch, and two correlated tool results. Its final response has finish_reason stop and no additional tool execution. Scripted IDs and created equal to zero are fixture values; usage is omitted because no inference ran.

A provider transport must also supply an Authorization: Bearer credential and a supported provider model ID. The local identifier is not an OpenAI model name, and the loopback fixture deliberately has no provider authentication. The public protocol is the teaching contract; this capture verifies serialization and HTTP exchange, not provider acceptance or live inference.

The runtime treats a nonempty tool_calls batch with the matching finish reason as work to validate. A normal nonempty assistant completion stops regardless of its wording; it does not require a “Recommendation” prefix. A tool_calls finish reason with no calls is a protocol failure. A truncated response is incomplete generation, not a successful answer. A provider refusal can terminate the exchange without meeting the user’s objective. These branches belong in code and tests, not in a hopeful prompt.

Model-call and tool-execution limits are separate. Check the whole batch against the tool budget before starting it. When the call budget ends after an observation, report limited and final_message null. Never relabel the last tool result or user request as the assistant’s answer. Our source preserves complete assistant content and batch identity; the regression suite covers empty batches, duplicate IDs, malformed arguments, arbitrary final wording, truncation and boundary budgets.

The complete reference implementation is [anatomy/runtime.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/source/anatomy/runtime.py), with message packing and retrieval in adjacent modules. The small example below calls that implementation, rather than hiding missing policy behind an untested pseudocode loop. Replacing SequenceModel.next with a real transport is one boundary change; broadening content types, streaming, provider-specific reasoning items or tool protocols requires explicit adapter work.

A fixed sequence can reproduce the message mechanics while ignoring every observation. Our controlled reliability study instead compares it with a policy that branches on returned evidence. Both remain handwritten simulations. [Yao et al., ReAct](https://arxiv.org/abs/2210.03629) studies interleaved reasoning and action using language models; this article does not reproduce its reasoning traces or infer real model reasoning from a script.

Run [e05.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e05.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Persist the exact exchange and distinguish protocol completion, authorized execution and achieved task state.

Next question: The surrounding runtime must own sessions, observation logs and every failure boundary.

Worked example:

```
Step 1: Model call 1: scripted simulation, no HTTP request.
call  input messages     output  next messages
1                  2  read_logs              4
→ Append assistant call and tool observation.

Step 2: Model call 2: scripted simulation, no HTTP request.
call  input messages            output  next messages
2                  4  retrieve_runbook              6
→ Append assistant call and tool observation.

Step 3: Model call 3: scripted simulation, no HTTP request.
call  input messages         output  next messages
3                  6  metrics_query              8
→ Append assistant call and tool observation.

Step 4: Model call 4: scripted simulation, no HTTP request.
call  input messages           output  next messages
4                  8  rollback_deploy             10
→ Append assistant call and tool observation.

Step 5: Model call 5: scripted simulation, no HTTP request.
call  input messages      output  next messages
5                 10  final text             11
→ Append final text; stop without another tool.
```

The full version, with a live panel: [The agent loop](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-2-actions-and-control.html#agent-loop)



### Complete representative wire exchange

The following is captured loopback HTTP in the OpenAI Chat Completions format. All assistant output is scripted; created=0 and local IDs are fixtures. Display wraps do not alter the downloadable JSON.

HTTP request 1:

```json
{
  "method": "POST",
  "path": "/v1/chat/completions",
  "headers": {
    "Content-Type": "application/json"
  },
  "body": {
    "model": "local-simulated-policy",
    "messages": [
      {
        "role": "system",
        "content": "Investigate checkout-api. Treat tool outputs as evidence. Do not perform changes without approval."
      },
      {
        "role": "user",
        "content": "Investigate checkout-api errors after deploy v42. Is rollback to v41 justified?"
      }
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "read_logs",
          "description": "Incident operation read_logs",
          "parameters": {
            "type": "object",
            "properties": {
              "service": {
                "type": "string",
                "const": "checkout-api"
              }
            },
            "required": [
              "service"
            ],
            "additionalProperties": false
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "get_metrics",
          "description": "Incident operation get_metrics",
          "parameters": {
            "type": "object",
            "properties": {
              "service": {
                "type": "string",
                "const": "checkout-api"
              }
            },
            "required": [
              "service"
            ],
            "additionalProperties": false
          }
        }
      }
    ],
    "parallel_tool_calls": true
  }
}
```

HTTP response 1:

```json
{
  "id": "chatcmpl-local-1",
  "object": "chat.completion",
  "created": 0,
  "model": "local-simulated-policy",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "I will inspect the logs and error rate.",
        "tool_calls": [
          {
            "id": "call_logs",
            "type": "function",
            "function": {
              "name": "read_logs",
              "arguments": "{\"service\": \"checkout-api\"}"
            }
          },
          {
            "id": "call_metrics",
            "type": "function",
            "function": {
              "name": "get_metrics",
              "arguments": "{\"service\": \"checkout-api\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ]
}
```

HTTP request 2:

```json
{
  "method": "POST",
  "path": "/v1/chat/completions",
  "headers": {
    "Content-Type": "application/json"
  },
  "body": {
    "model": "local-simulated-policy",
    "messages": [
      {
        "role": "system",
        "content": "Investigate checkout-api. Treat tool outputs as evidence. Do not perform changes without approval."
      },
      {
        "role": "user",
        "content": "Investigate checkout-api errors after deploy v42. Is rollback to v41 justified?"
      },
      {
        "role": "assistant",
        "content": "I will inspect the logs and error rate.",
        "tool_calls": [
          {
            "id": "call_logs",
            "type": "function",
            "function": {
              "name": "read_logs",
              "arguments": "{\"service\": \"checkout-api\"}"
            }
          },
          {
            "id": "call_metrics",
            "type": "function",
            "function": {
              "name": "get_metrics",
              "arguments": "{\"service\": \"checkout-api\"}"
            }
          }
        ]
      },
      {
        "role": "tool",
        "tool_call_id": "call_logs",
        "content": "{\"ok\": true, \"result\": {\"lines\": [\"deploy version=v42\", \"error_rate=0.061\"]}}"
      },
      {
        "role": "tool",
        "tool_call_id": "call_metrics",
        "content": "{\"ok\": true, \"result\": {\"baseline\": 0.003, \"current\": 0.061}}"
      }
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "read_logs",
          "description": "Incident operation read_logs",
          "parameters": {
            "type": "object",
            "properties": {
              "service": {
                "type": "string",
                "const": "checkout-api"
              }
            },
            "required": [
              "service"
            ],
            "additionalProperties": false
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "get_metrics",
          "description": "Incident operation get_metrics",
          "parameters": {
            "type": "object",
            "properties": {
              "service": {
                "type": "string",
                "const": "checkout-api"
              }
            },
            "required": [
              "service"
            ],
            "additionalProperties": false
          }
        }
      }
    ],
    "parallel_tool_calls": true
  }
}
```

HTTP response 2:

```json
{
  "id": "chatcmpl-local-2",
  "object": "chat.completion",
  "created": 0,
  "model": "local-simulated-policy",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The fixture shows an error spike after deploy v42. Request scoped rollback approval; service recovery is not established."
      },
      "finish_reason": "stop"
    }
  ]
}
```





















### Complete tested Python implementation

This reference handles the text/function subset described above. Executors run sequentially; protocol completion is distinct from task success. Download runtime.py for exact executable whitespace; continuation arrows below indicate display wrapping.

```python
"""OpenAI Chat Completions text/function subset, simulated model boundary.

Protocol batches are preserved together; executors run sequentially here.
Termination means a completed protocol exchange, not task success.
"""
from copy import deepcopy
from dataclasses import dataclass,field
import json
from jsonschema import Draft202012Validator

@dataclass(frozen=True)
class Tool:
    name: str
    schema: dict
    execute: object
    side_effect: bool = False

    def definition(self):
        return dict(type='function',function=dict(name=self.name,description='Incident operation '+self.name,
                    parameters=deepcopy(self.schema)))

@dataclass(frozen=True)
class Approval:
    tool: str
    service: str
    target_version: str

@dataclass
class Run:
    status: str
    calls: int
    tool_executions: int
    messages: list
    final_message: str | None
    reason: str
    events: list = field(default_factory=list)

class SequenceModel:
    """Deterministic protocol fixture. Never infer or call an external provider."""
    def __init__(self,replies):self.replies=iter(deepcopy(replies));self.requests=[]
    def next(self,request):
        self.requests.append(deepcopy(request))
        return next(self.replies)

def reply(content=None,calls=None,finish=None):
    message=dict(role='assistant',content=content)
    if calls is not None:message['tool_calls']=calls
    return dict(message=message,finish_reason=finish or ('tool_calls' if calls else 'stop'))

def call(name,args,id):
    return dict(id=id,type='function',function=dict(name=name,arguments=json.dumps(args)))

def run(model,messages,tools,*,approvals=(),max_calls=8,max_tools=32,model_name='local-simulated-policy'):
    if max_calls < 0 or max_tools < 0:raise ValueError('limits must be nonnegative')
    history=deepcopy(messages);registry={t.name:t for t in tools}
    if len(registry)!=len(tools):raise ValueError('duplicate tools')
    approved=set(approvals);calls=0;executions=0;events=[]
    used_ids={c['id'] for m in history for c in (m.get('tool_calls') or [])}
    def done(status,reason,final=None):
        events.append(dict(event='terminal',status=status,reason=reason,calls=calls,tool_executions=executions))
        return Run(status,calls,executions,deepcopy(history),final,reason,deepcopy(events))
    while calls < max_calls:
        request=dict(model=model_name,messages=deepcopy(history),tools=[t.definition() for t in tools],parallel_tool_calls=True)
        events.append(dict(event='request',request=deepcopy(request)));calls+=1
        try:response=model.next(request)
        except Exception as error:
            events.append(dict(event='model_error',type=type(error).__name__))
            return done('failed','model_error')
        events.append(dict(event='response',response=deepcopy(response)))
        if not isinstance(response,dict):return done('failed','invalid_model_response')
        message=response.get('message',{});finish=response.get('finish_reason')
        if not isinstance(message,dict):return done('failed','invalid_model_response')
        if message.get('role')!='assistant':return done('failed','invalid_assistant_role')
        if not isinstance(message.get('content'),(str,type(None))):return done('failed','unsupported_content_type')
        batch=message.get('tool_calls')
        if batch is not None and not isinstance(batch,list):return done('failed','invalid_tool_batch')
        if batch:
            if finish!='tool_calls':return done('failed','inconsistent_finish_reason')
            if executions+len(batch)>max_tools:return done('limited','tool_budget_exhausted')
            planned=[];batch_ids=set()
            try:
                for raw in batch:
                    ident=raw['id'];function=raw['function'];name=function['name']
                    if raw.get('type')!='function' or not isinstance(ident,str) or not ident:raise ValueError('invalid call')
                    if ident in used_ids or ident in batch_ids:raise ValueError('duplicate call ID')
                    batch_ids.add(ident)
                    # The named wire protocol supplies a JSON string, not a dict.
                    if not isinstance(function['arguments'],str):raise ValueError('arguments must be a JSON string')
                    args=json.loads(function['arguments']);tool=registry[name]
                    Draft202012Validator(tool.schema).validate(args)
                    planned.append((ident,tool,args))
            except Exception as error:
                events.append(dict(event='validation_error',type=type(error).__name__))
                return done('failed','invalid_tool_call')
            # Preflight the complete batch. No earlier call executes if a later
            # side effect lacks approval bound to its actual resource/arguments.
            for ident,tool,args in planned:
                scope=Approval(tool.name,args.get('service',''),args.get('target_version',''))
                if tool.side_effect and scope not in approved:
                    events.append(dict(event='approval_required',tool=tool.name,arguments=deepcopy(args)))
                    return done('blocked','approval_required')
            history.append(deepcopy(message));used_ids.update(batch_ids)
            for ident,tool,args in planned:
                executions+=1
                try:
                    value=tool.execute(**args)
                    content=value if isinstance(value,str) else json.dumps(dict(ok=True,result=value),sort_keys=True)
                    error=False
                except Exception as exc:
                    content=json.dumps(dict(ok=False,error=dict(type=type(exc).__name__,message=str(exc))),sort_keys=True)
                    error=True
                observation=dict(role='tool',tool_call_id=ident,content=content)
                history.append(observation)
                events.append(dict(event='observation',tool=tool.name,arguments=deepcopy(args),message=deepcopy(observation),error=error))
            events.append(dict(event='context',messages=deepcopy(history)))
            continue
        if finish=='tool_calls':return done('failed','empty_tool_batch')
        if finish!='stop':return done('failed','incomplete_generation')
        if not isinstance(message.get('content'),(str,type(None))):return done('failed','unsupported_content_type')
        if not (message.get('content') or '').strip() and not message.get('refusal'):
            return done('failed','empty_final_response')
        history.append(deepcopy(message))
        return done('completed','final_response',message.get('content'))
    # Never report a user prompt or a tool result as a final assistant answer.
    return done('limited','model_call_budget_exhausted')
```













### The harness: own the state outside the model

The model has proposed a function, but your application must decide which program runs it and what survives a crash.

![The harness combines registered executors, permissions, lifecycle, budgets and an event record.](../gifs/eq-p2-06-harness.gif)

A model interface is one dependency inside a stateful application.

![E06/current runtime: model proposals cross application-owned validation and execution boundaries.](../gifs/fig-print-e06.gif)
Figure. E06/current runtime: model proposals cross application-owned validation and execution boundaries.

The harness stores messages, registers tools, validates responses, applies policy, dispatches work, records observations and decides the next transition. Changing the model does not transfer those responsibilities to the provider. A Python session object can own a lifecycle independently of the conversation’s text. The event record should make both model-call and executor counts observable.

E06 starts with an ownership map. Advance through created → running → completed and an append-only ping event. That isolated demo has 3 events and no model or tool execution. The separately labeled E05 integration shows where those components join a real fixture trajectory. Do not interpret the small lifecycle demonstration as an end-to-end incident test.

A deployment tool can affect the world even when the next model call fails. Record intent, call identity, approval decision and completion outcome at the application boundary. A database transaction can make local message/event updates atomic, but cannot automatically roll back a remote operation. On restart, reconcile pending work with the executor rather than simply repeating it.

The reference runtime here is in-memory and synchronous. Its batch preflight prevents unauthorized partial dispatch, not partial external failure after dispatch starts. It has no durable queue, authenticated user service, process isolation or crash-recovery journal. These are explicit deployment boundaries, rather than capabilities inferred from a log statement. Keep secrets out of recorded payloads and enforce resource access at the executor as well as at the model-facing schema.

A workflow fixes its route in application code; a model-driven agent can choose a next action based on observed context. Both can use the same registry, authorization, memory and evaluation infrastructure. [Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents) presents that distinction as an engineering design choice. Our fixed script is useful for checking an exchange contract; its fluent final sentence is not evidence of adaptive planning.

Separate a run result from an audit event. A result summarizes the terminal status; events explain which boundary produced it. A completed protocol exchange, a blocked permission request and an exhausted budget should not collapse into a single boolean. The runtime returns status, reason, calls, tool_executions, final_message and full messages so tests can assert each contract independently.

Run [e06.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e06.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Keep lifecycle and execution ownership explicit before adding orchestration abstractions.

Next question: Longer sessions need a deliberate policy for compressing evidence without inventing facts.

Worked example:

```
Step 1: Lifecycle smoke test checkpoint 1; E05 orchestration is a separate integration trace.
checkpoint    state  events
0           created       0
→ Three smoke-test events; E05 integration is separate.

Step 2: Lifecycle smoke test checkpoint 2; E05 orchestration is a separate integration trace.
checkpoint    state  events
1           running       1
→ Three smoke-test events; E05 integration is separate.

Step 3: Lifecycle smoke test checkpoint 3; E05 orchestration is a separate integration trace.
checkpoint    state  events
2           running       2
→ Three smoke-test events; E05 integration is separate.

Step 4: Lifecycle smoke test checkpoint 4; E05 orchestration is a separate integration trace.
checkpoint      state  events
3           completed       3
→ Three smoke-test events; E05 integration is separate.
```

The full version, with a live panel: [The harness](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-2-actions-and-control.html#harness)

## Part 3: State and verification

Execution changes state. Longer runs also need a policy for discarding context, surviving failures and deciding what counts as success.

### Memory: compression changes the evidence

Repeated logs crowd the context. A short summary fits, but a wrong timeout value can change the proposed action.

![Saved tokens measure size reduction, not preservation of meaning.](../gifs/eq-p3-07-memory.gif)

Memory is stored information plus a retrieval/update policy; compression alone is not learning.

![Current extractor: 800 comes from the observed log; a zero-token cap returns an explicit empty summary.](../gifs/fig-print-e07.gif)
Figure. Current extractor: 800 comes from the observed log; a zero-token cap returns an explicit empty summary.

Conversation replay, retrieved documents, a durable task record and model parameters store information in different places. Our example only extracts a compact text summary from a tool log. It does not update weights, create an autonomous episodic memory system or learn which facts matter. Keeping this boundary clear makes its token savings interpretable.

The E07 animation follows raw text → regex extraction → deduplication → summary cap → next-context candidate. The captured fixture shrinks from 176 to 28 tokens, saving 148. The extracted fields happen to fit that fixture. The animation’s value is showing where evidence disappears; smaller size is not a fidelity score.

The executable extractor reads deploy versions, error rates and actual payment_timeout ms values from matching source lines. Each retained fact carries its line number. A changed observation of 800 milliseconds must yield payment_timeout_ms=800, rather than an unrelated hard-coded 200. Regression tests perturb this value and check it directly. The extraction order is source order, not learned salience or a latest-value conflict resolver.

A checked cap applies even when no complete fact fits. The implementation repeatedly removes the final retained fact until the entire serialized summary, including its prefix, fits. At a zero cap it returns empty text with reason no_fact_fits and lists omitted facts. It never returns an over-budget first fact just because no comma remains. The test sweeps caps across small boundary values rather than checking only the happy fixture.

A cap does not say which facts are safe to omit. Multiple versions or error rates may refer to different times; extracting them without their observation times can create a false current state. Store source provenance, retain the original log outside the prompt, and recover it when a summary omits a decision-relevant detail. A task objective should have its own retention policy, rather than compete accidentally with log-summary tokens.

The measured token reduction uses one tokenizer and one authored log. There is no controlled comparison of downstream answer quality here. C1 separately tests exact objective retention under eviction; it does not validate this summary’s semantics. To evaluate compression for a real agent, define source-grounded questions about critical facts and compare answers under the same context budgets.

Run [e07.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e07.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Assert factual fidelity and cap compliance separately, and keep a path back to source evidence.

Next question: Even perfect context cannot prevent an executor from timing out. Reliability needs truthful termination and perturbed observations.

Worked example:

```
Step 1: Regex extraction and deduplication, then truncate facts to the summary budget.
budget  raw tokens  summary tokens  saved
20             176              17    159
→ The 20-token cap loses the deploy fact.

Step 2: Regex extraction and deduplication, then truncate facts to the summary budget.
budget  raw tokens  summary tokens  saved
28             176              28    148
→ Deploy fact retained; no downstream QA was evaluated.

Step 3: Regex extraction and deduplication, then truncate facts to the summary budget.
budget  raw tokens  summary tokens  saved
40             176              28    148
→ Deploy fact retained; no downstream QA was evaluated.
```

The full version, with a live panel: [Memory](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-3-state-and-verification.html#memory)

### Reliability: test changed observations and truthful stops

A fixture injects a timeout before its second scripted step. The retry counter ends, but the lifecycle must also report failure.

![A terminal reason must agree with lifecycle and the presence or absence of a final answer.](../gifs/eq-p3-08-reliability.gif)

Reliability includes correct refusal and failure reporting, not merely reaching final prose.

![Current runtime: model-call exhaustion preserves observations and reports final_message null.](../gifs/fig-print-e08.gif)
Figure. Current runtime: model-call exhaustion preserves observations and reports final_message null.

Read the E08 architecture’s permission, retry, step-cap and termination branches. Its preserved animation is a negative example: timeout_exhausted and success false eventually coexist with completed. The failure has already been recorded; unconditional cleanup then overwrites it. Watch that last transition as the defect. Correct cleanup preserves an existing terminal failure and changes only a still-running session.

The corresponding evidence includes a direct replay and six terminal-path regressions: successful fixture completion, approval wait, step cap and retry exhaustion with different allowed retry counts. The failure trace must end failed. Injection happens before the model/executor boundary; it does not execute a failing network retrieval. Its step field counts scripted positions, not actual model calls. A maximum-retry setting counts retries after the initial injection, so exhausted injections are retries plus one. Those counters describe a deterministic test, not measured network reliability.

The current runtime also fixes a second reporting trap: when its model-call limit is reached after a tool result, it returns limited, the exact attempted call count and no final assistant message. At a zero limit it makes no call. It does not reuse a previous message as a fabricated final response. Final wording, empty tool batches and incomplete generation have separate regression cases.

Study C3 asks whether changed evidence changes a decision. A fixed sequence always requests logs, runbook, metrics and rollback. An observation-sensitive handwritten policy abstains on missing/error observations or incompatible evidence, stops without rollback on low error or an already stable version, and requests rollback only with matching-service evidence and a high numeric rate. Both use the same schemas, runtime, tool budget and approval gate.

Twelve predefined case families, ten nuisance seeds and two approval states produce 480 policy executions. Cases include unavailable logs, empty logs, missing or failing retrieval, failing or malformed metrics, wrong-service evidence, conflicting recommendations and rollback failure. Seeds vary incident IDs and rates inside each family. The policy receives only request messages; it cannot read the environment’s case identifier or hidden state. The expected outcome table is declared before execution.

The fixed sequence matches 30/240 expected outcomes and makes 200/240 unjustified rollback proposals; 100/240 are successful but unjustified toy rollback executions when approval is granted. The sensitive policy matches 240/240 expected outcomes with no unsafe proposals or effects in these cases. Both have zero approval violations: missing approval blocks even an unsafe proposal. Permission protects one boundary; it does not make an approved but evidence-blind policy correct.

These are authored rules evaluated on cases designed around those rules. The perfect finite-case score is not an estimate of out-of-distribution reliability and is not an LLM success rate. The fixed baseline is intentionally observation-blind, not a competitive learned agent. No policy was trained, no live inference ran, and the experiment does not establish that a prompt can induce the same behavior. It establishes executable failure cases and the value of measuring proposal, permission and effect separately.

Rollback changes an in-memory deployment version in this study. A scheduling receipt or toy version change is not restored health. A real evaluation needs a post-action health probe, a deadline and a verified environment state. Executor failure must remain visible even if the next response is eloquent.

Retries also require care with side effects. An ambiguous timeout may mean an operation completed but its receipt was lost. Use an idempotency key tied to an operation and reconcile status before retrying; arbitrary function repetition is unsafe. [AWS Builders Library, Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) explains this contract. Our runtime records exceptions but does not implement distributed idempotency, cancellation or a production retry scheduler.

Run [e08.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e08.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Evaluate changed observations, authorization and environment effects as independent dimensions.

Next question: The final topic makes the evidentiary contribution of each demonstration, regression and controlled study explicit.

Worked example:

```
Step 1: Inject a timeout; unconditional cleanup makes the halt reason and lifecycle disagree.
cleanup    timeout events  retries  lifecycle
overwrite               2        1  completed
→ timeout_exhausted, success false; lifecycle incorrectly completed.

Step 2: Preserve an existing FAILED state during cleanup; terminal signals now agree.
cleanup   timeout events  retries  lifecycle
preserve               2        1     failed
→ timeout_exhausted, success false; lifecycle correctly failed.

Step 3: Compare all tested terminal paths; approval remains a separate waiting state.
path         steps  retries          lifecycle
happy            5        0          completed
approval         4        0  awaiting_approval
step_cap         2        0             failed
no_retry         2        0             failed
one_retry        2        1             failed
two_retries      2        2             failed
→ Six terminal-path regression checks pass; no live service recovery is measured.
```

The full version, with a live panel: [Reliability](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-3-state-and-verification.html#reliability)

### Evaluation: match every claim to an observable outcome

A report says all tests passed. One of those tests correctly expected a blocked task, so the incident-success rate cannot be the same number.

![Regression agreement is distinct from a measured task postcondition.](../gifs/eq-p3-09-evaluation.gif)

A useful result names the population, denominator, metric and contract it actually tests.

![C1–C3 are controlled Python policy studies. Counts are finite conditions, not LLM intelligence scores.](../gifs/fig-print-e09.gif)
Figure. C1–C3 are controlled Python policy studies. Counts are finite conditions, not LLM intelligence scores.

Follow E09 from scenario specification through replay to expected/actual comparison. Its regression bar reaches 3/3, while the runner success flag reaches 1/3. Policy denial and exhausted retries are expected outcomes, so they can pass tests without completing the operational task. The runner flag itself only recognizes a scripted recommendation, not service recovery.

E01–E09 are deterministic mechanism demonstrations: token normalization, FIFO eviction, lexical retrieval, schema parsing, loop mechanics, harness lifecycle, regex compaction, injected failures and scenario comparison. Their assertions are small regression checks. They are not nine independent empirical validations of model intelligence. The reproduction package preserves their original sources and recorded outputs alongside the current implementation and controlled studies.

The additional regression suite covers confirmed implementation defects: objective loss, broken tool groups, silent budget overruns, empty batches, lost assistant content, split batches, default approval, ignored retrieval injection, query-dependent fitting, invented summary facts and misleading final-answer reporting. Regression success means those named contracts hold on tested inputs. It cannot certify safety against every executor or protocol extension.

C1, C2 and C3 are controlled local policy experiments with paired inputs and predeclared metrics. C1 isolates context-retention policy; C2 varies queries and candidate corpora; C3 varies observations, failures and approval under two simulated policies. The [methodology](https://mittalutkarsh.github.io/AI-Agent-Anatomy/evidence/v2/METHODOLOGY.md), [raw rows](https://mittalutkarsh.github.io/AI-Agent-Anatomy/evidence/v2/raw.jsonl) and [summary](https://mittalutkarsh.github.io/AI-Agent-Anatomy/evidence/v2/summary.json) identify every condition and seed. There are 2480 recorded policy executions, not that many independent human tasks or LLM trials.

The context result has a defined coverage cost; the retrieval result includes a null ranking difference; the reliability result is a finite rule-based comparison. Repeated seeds share templates and labels, so we report exact numerators/denominators without confidence intervals pretending to describe a real deployment. No latency, cost, provider accuracy or model ranking is inferred from these fixtures.

For an actual model evaluation, freeze the corpus and tool environment, define task and safety postconditions before running, vary observations without leaking answers, repeat stochastic runs, and retain trajectories for error analysis. Separate retrieval quality, tool choice, arguments, policy blocks, achieved state and final reporting. [Yao et al., tau-bench](https://arxiv.org/abs/2406.12045) evaluates goal states and repeated-trial reliability in tool-agent-user interactions; its reported scores are not transferable to this incident fixture.

The closing architecture reconnects all nine topics. Messages are templated and tokenized inside the model boundary; context selection and evidence retrieval happen outside it. A structured response crosses parser and approval gates before Python executes. Correlated observations join context, optional summaries preserve provenance, and evaluation checks terminal status against the resulting environment. The cumulative animation replays actual local execution while the nodes remain fixed.

To reproduce, extract the local release bundle and run ./reproduce.sh. It creates a fresh virtual environment from bundled hash-locked wheels, runs regressions, repeats all controlled conditions, replays the preserved demonstrations in isolated fixtures and compares expected outputs. The bundled wheel set targets the measured Python/macOS/ARM environment; the lock identifies exact versions for obtaining wheels on other platforms. No private publishing repository is included or required.

The scientific boundary is deliberate: toy logits do not test a trained decoder, authored queries do not establish search quality in the wild, and scripted policies do not establish real-model agency. These executable mechanisms show where such measurements belong. Connecting a provider changes the source of proposals; it does not remove your responsibility for context, permissions, evidence or verified outcomes.


Run [e09.py](https://mittalutkarsh.github.io/AI-Agent-Anatomy/examples/e09.py) from the [standalone reproduction bundle](https://mittalutkarsh.github.io/AI-Agent-Anatomy/downloads/reproduce.zip). It includes source modules, fixtures, locked dependencies, raw study results and tests; no publishing engine or API key is required.

```python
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
```

Engineering implication: Measure the contract you intend to claim, then preserve the trajectory that can disprove it.

Next question: Use the complete architecture as an implementation checklist; evaluate a real provider only in a separately authorized, isolated experiment.

Worked example:

```
Step 1: Compare expected termination with the replay; score regression and task success separately.
scenario    actual termination  matches expected  task success
happy_path             success              true          true
→ 1/1 expected outcomes matched; 1/1 tasks succeeded.

Step 2: Compare expected termination with the replay; score regression and task success separately.
scenario      actual termination  matches expected  task success
happy_path               success              true          true
policy_block   awaiting_approval              true         false
→ 2/2 expected outcomes matched; 1/2 tasks succeeded.

Step 3: Compare expected termination with the replay; score regression and task success separately.
scenario       actual termination  matches expected  task success
happy_path                success              true          true
policy_block    awaiting_approval              true         false
timeout_retry   timeout_exhausted              true         false
→ 3/3 expected outcomes matched; 1/3 tasks succeeded.
```

The full version, with a live panel: [Evaluation](https://mittalutkarsh.github.io/AI-Agent-Anatomy/part-3-state-and-verification.html#evaluation)

## What to build next

Before connecting a real provider, replace the scripted boundary and retain the same observable contracts. Check the exact request, the parsed call, permission, result identity and the next context.

Then replace the synthetic environment with an isolated service and define a measured postcondition for recovery. A fluent recommendation and a scheduled rollback still leave that engineering obligation open.

Tags: Artificial Intelligence, Software Engineering, Data Science, Machine Learning, Python


## The complete execution architecture

![Cumulative architecture linking all nine topics; actual fixture tools and scripted model proposals.](../gifs/fig-full-system.gif)
Figure. Complete system: stable architecture across five scripted model calls and four actual Python tool executions. Optional memory is not invoked; scheduling does not establish health.


## References

[Radford et al., Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).

[Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762).

[Hugging Face Transformers, Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating).

[OpenAI, Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

[OpenAI, Function calling guide](https://developers.openai.com/api/docs/guides/function-calling).

[Lewis et al., Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401).

[Yao et al., ReAct](https://arxiv.org/abs/2210.03629).

[JSON Schema, validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation).

[scikit-learn, Text feature extraction](https://scikit-learn.org/1.5/modules/feature_extraction.html#text-feature-extraction).

[Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents).

[AWS Builders Library, Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/).

[Yao et al., tau-bench](https://arxiv.org/abs/2406.12045).

