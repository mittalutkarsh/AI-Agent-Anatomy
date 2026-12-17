"""Actual model attempts and preserved timeout counterexample/cleanup regression."""
import unittest,importlib.util
from pathlib import Path
from anatomy.runtime import run,reply,SequenceModel

class TerminalPaths(unittest.TestCase):
    def test_model_exception_counts_attempt_and_preserves_failure(self):
        result=run(SequenceModel([]),[],[],max_calls=3)
        self.assertEqual((result.status,result.reason,result.calls,result.final_message),('failed','model_error',1,None))

    def test_whitespace_and_unsupported_assistant_content_fail(self):
        self.assertEqual(run(SequenceModel([reply('  ')]),[],[]).reason,'empty_final_response')
        self.assertEqual(run(SequenceModel([reply({'unexpected':'object'})]),[],[]).reason,'unsupported_content_type')

    def test_timeout_cleanup_six_preserved_paths(self):
        root=Path(__file__).resolve().parents[2]
        path=root/'archive/v1-runtime/resolved_loop.py'
        import sys
        spec=importlib.util.spec_from_file_location('v1_cleanup_regression',path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        fixture=root.parent/'experiments/fixtures/incident_alpha'
        configs=[(dict(approve_rollback=True),'completed'),(dict(approve_rollback=False),'awaiting_approval'),
                 (dict(max_steps=2,approve_rollback=True),'failed')]+[(dict(inject_timeout_on_step=2,max_retries=n,approve_rollback=True),'failed') for n in range(3)]
        for values,state in configs:
            with self.subTest(values=values):
                result,harness,_=module.run_incident_loop(fixture,cfg=module.LoopConfig(**values))
                self.assertEqual(harness.state.value,state)
                if 'max_retries' in values:
                    self.assertEqual(sum(e.event=='tool_error' for e in harness.trace),values['max_retries']+1)
                    self.assertEqual(result.halted_reason,'timeout_exhausted')

if __name__=='__main__':unittest.main()
