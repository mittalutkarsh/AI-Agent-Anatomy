"""Validated text/function loop. Full implementation: anatomy/runtime.py.

The model adapter implements next(request) -> {message, finish_reason}.
Assistant batches and content survive intact; each call gets one result.
Executors run sequentially. Approval defaults to none; limits are not success.
"""
from anatomy.runtime import run


def run_agent(model, messages, tools, *, approvals=(), limit=8):
    return run(model, messages, tools, approvals=approvals, max_calls=limit)
