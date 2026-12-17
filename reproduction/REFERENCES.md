# Primary-source verification and claim boundaries

Verified 2026-12-15 by opening primary documents; no external model inference was run. These sources support conceptual/API claims, not our fixture measurements. Every study count comes from locally generated raw records.

| Source | Supported use | Claim explicitly avoided |
|---|---|---|
| [Radford et al., GPT-2 report](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | Autoregressive language modeling and causal Transformer decoder background. | Toy authored logits are not outputs from GPT-2 or another trained model. |
| [Vaswani et al.](https://arxiv.org/abs/1706.03762) | Attention / query-key-value architecture; original encoder–decoder context. | This paper is not a specification of a modern proprietary chat model. |
| [HF chat templating](https://huggingface.co/docs/transformers/main/en/chat_templating) | Role records serialize using model-specific control tokens; generation prompts and duplicate special-token risks. | Zephyr tokens are not claimed to be OpenAI’s internal serialization. |
| [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and [function calling](https://developers.openai.com/api/docs/guides/function-calling) | POST endpoint, messages/tools, function arguments string, call IDs, assistant batch + correlated tool returns, completion envelope/finish reason. | Local model identifier/fixture clock are not provider responses; no provider acceptance, usage, cost or inference is measured. Newer model compatibility must be checked; no unsupported model ID is recommended. |
| [JSON Schema 2020-12 validation](https://json-schema.org/draft/2020-12/json-schema-validation) | Required fields, type/range assertions, additionalProperties. | Structural validity is not authorization or truth. |
| [scikit-learn 1.5 text features](https://scikit-learn.org/1.5/modules/feature_extraction.html#text-feature-extraction) | Corpus fitting versus query transform, TF-IDF and n-grams. | Scores are not calibrated truth probabilities; corpus-only fitting did not improve aggregate ranking in C2. |
| [Lewis et al.](https://arxiv.org/abs/2005.11401) | Parametric generator + learned dense non-parametric retrieval. | TF-IDF-only fixture does not reproduce the paper’s system or quality claims. |
| [ReAct](https://arxiv.org/abs/2210.03629) | Model-driven interleaved reasoning/action as research context. | Scripted “decisions” are not extracted reasoning, and C3 is not a ReAct replication. |
| [Anthropic, Building effective agents](https://www.anthropic.com/research/building-effective-agents) | Workflow versus model-directed control distinction. | No current product behavior is inferred from this 2024 engineering essay. |
| [AWS idempotency essay](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) | Ambiguous timeout/side-effect duplication; operation identity and reconciliation. | Local exception handling does not implement distributed idempotency. |
| [tau-bench](https://arxiv.org/abs/2406.12045) | End-state evaluation and reliability over repeated trials. | Its model scores are not transferred to our fixtures. |

Shared editorial citation diagnostics are advisory; their fabricated-citation field is not an independent fact checker. The named API endpoint is an executable protocol value, verified against the official reference and recorded separately from literature sources.
