"""Current validated runtime entry point.

The prefix-based V1 runner is preserved in article/archive/v1-runtime and in
versions/v1. New examples use anatomy.runtime: arbitrary final text terminates,
empty tool batches fail, complete assistant batches survive, approval defaults
closed, and exhausted budgets never fabricate a final assistant response.
"""
from anatomy.runtime import Approval, Run, SequenceModel, Tool, call, reply, run
__all__ = ['Approval', 'Run', 'SequenceModel', 'Tool', 'call', 'reply', 'run']
