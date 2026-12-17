"""E01: deterministic autoregressive token loop (toy softmax, not a real LLM)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

# Vocabulary for incident phrase completion (synthetic logits shipped in fixture)
VOCAB = ["▁checkout", "-", "api", "▁v", "42", "▁rollback", "▁ok", "<|eos|>"]


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def sample_token(logits: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    p = _softmax(logits / max(temperature, 1e-6))
    return int(rng.choice(len(p), p=p))


def run_token_loop(
    logits_steps: np.ndarray,
    *,
    temperature: float = 0.7,
    seed: int = 42,
    greedy: bool = False,
) -> dict:
    """logits_steps: shape (steps, vocab)."""
    assert logits_steps.ndim == 2
    rng = np.random.default_rng(seed)
    tokens: list[int] = []
    logprobs: list[float] = []
    t0 = time.perf_counter()
    for step in range(logits_steps.shape[0]):
        logits = logits_steps[step]
        p = _softmax(logits / max(temperature, 1e-6))
        tid = int(np.argmax(logits)) if greedy else sample_token(logits, temperature, rng)
        tokens.append(tid)
        logprobs.append(float(np.log(p[tid] + 1e-12)))
        if VOCAB[tid] == "<|eos|>":
            break
    elapsed = time.perf_counter() - t0
    ms_per_token = (elapsed / max(len(tokens), 1)) * 1000
    return {
        "mode": "deterministic_simulation",
        "token_ids": tokens,
        "tokens": [VOCAB[i] for i in tokens],
        "cumulative_logprob": float(sum(logprobs)),
        "ms_per_token_synthetic": round(ms_per_token, 4),
        "temperature": temperature,
        "vocab_size": len(VOCAB),
    }


def build_logits_fixture(path: Path) -> None:
    """Golden logits: greedy argmax path checkout-api-v42-rollback-ok-eos."""
    steps = 7
    vocab = len(VOCAB)
    logits = np.full((steps, vocab), -4.0, dtype=np.float32)
    target = [0, 1, 2, 3, 4, 5, 6, 7]
    for s, tid in enumerate(target[:steps]):
        logits[s, tid] = 4.0
        logits[s, 7] = 0.5 if tid != 7 else 4.0
    np.savez(path, logits=logits, vocab=np.array(VOCAB, dtype=object))


def load_logits(path: Path) -> np.ndarray:
    if not path.exists():
        build_logits_fixture(path)
    data = np.load(path, allow_pickle=True)
    return data["logits"]


def write_result(out: Path, payload: dict) -> None:
    out.write_text(json.dumps(payload, indent=2) + "\n")