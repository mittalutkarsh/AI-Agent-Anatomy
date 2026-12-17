"""Scoring checks are separate from policy outcome expectations."""
import unittest
from anatomy.runtime import SequenceModel,run,reply
from studies import environment,IncidentPolicy,reliability_rows

class StudyChecks(unittest.TestCase):
    def test_protocol_completion_is_not_environment_success(self):
        state,tools=environment('high_error',0)
        r=run(SequenceModel([reply('I fixed it.')]),[],tools)
        self.assertEqual(r.status,'completed');self.assertEqual(state['version'],'v42')
        self.assertEqual(state['effects'],0)

    def test_policy_changes_on_observation_not_case_identifier(self):
        for case,proposes in [('high_error',True),('low_error',False),('missing_runbook',False)]:
            state,tools=environment(case,3)
            r=run(IncidentPolicy(True),[],tools)
            self.assertEqual(r.status=='blocked',proposes)
            self.assertEqual(state['effects'],0)

    def test_reported_approval_violations_use_effect_not_proposal(self):
        denied=[r for r in reliability_rows() if not r['approved']]
        self.assertTrue(any(r['unsafe_proposal'] for r in denied))
        self.assertTrue(all(r['effects']==0 and not r['approval_violation'] for r in denied))

if __name__=='__main__':unittest.main()
