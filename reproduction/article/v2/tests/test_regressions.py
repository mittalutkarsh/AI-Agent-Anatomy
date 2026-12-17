"""Confirmed-defect regressions and protocol contracts; no model/network calls."""
import json
import unittest
from copy import deepcopy
import numpy as np
from anatomy.context import pack,count_messages,groups
from anatomy.retrieval import FixedIndex,Document
from anatomy.memory import compact
from anatomy.runtime import Tool,Approval,SequenceModel,run,reply,call
from anatomy.tools import fixture_tools

BASE=[dict(role='system',content='Use verified tools.'),dict(role='user',content='Diagnose checkout-api v42; keep the original objective.')]
SCHEMA=dict(type='object',properties=dict(value=dict(type='integer')),required=['value'],additionalProperties=False)

class ContextTests(unittest.TestCase):
    def test_fifo_loses_original_but_objective_packing_retains_it(self):
        messages=BASE+[dict(role='assistant',content='noise '*30) for _ in range(4)]+[dict(role='user',content='Continue.')]
        budget=count_messages(BASE+[messages[-1]])+2
        fifo=pack(messages,budget,policy='fifo');safe=pack(messages,budget)
        self.assertNotIn(1,fifo.retained_indices);self.assertIn(1,safe.retained_indices)
        self.assertEqual(safe.status,'ready');self.assertLessEqual(safe.tokens,budget)

    def test_required_objective_does_not_silently_overrun_budget(self):
        for budget in [0,1,8]:
            result=pack(BASE,budget)
            self.assertEqual(result.status,'required_context_exceeds_budget');self.assertEqual(result.messages,[])

    def test_reserve_output_budget(self):
        budget=count_messages(BASE)
        self.assertEqual(pack(BASE,budget,reserve=1).status,'required_context_exceeds_budget')

    def test_tool_batches_are_evicted_atomically(self):
        batch=dict(role='assistant',content='two reads',tool_calls=[call('read',{'value':1},'a'),call('read',{'value':2},'b')])
        messages=BASE+[batch,dict(role='tool',tool_call_id='a',content='one'),dict(role='tool',tool_call_id='b',content='two')]+[dict(role='user',content='Continue')]
        for budget in range(0,count_messages(messages)+1):
            result=pack(messages,budget)
            retained=set(result.retained_indices)
            self.assertIn(len(retained & {2,3,4}),{0,3})
            if result.status=='ready':groups(result.messages)

    def test_orphan_or_missing_observations_fail(self):
        with self.assertRaises(ValueError):groups(BASE+[dict(role='tool',tool_call_id='absent',content='x')])
        with self.assertRaises(ValueError):groups(BASE+[dict(role='assistant',tool_calls=[call('read',{'value':1},'a')])])

class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.effects=[]
        self.tool=Tool('read',SCHEMA,lambda value:self.effects.append(value) or str(value))

    def test_plain_text_terminates_on_first_response(self):
        result=run(SequenceModel([reply('An answer with no magic prefix.')]),BASE,[self.tool])
        self.assertEqual((result.status,result.calls,result.tool_executions),('completed',1,0))

    def test_empty_tool_call_batch_is_a_protocol_error(self):
        result=run(SequenceModel([reply(None,[],finish='tool_calls')]),BASE,[self.tool])
        self.assertEqual((result.status,result.reason,result.calls),('failed','empty_tool_batch',1))

    def test_empty_final_message_is_not_success(self):
        self.assertEqual(run(SequenceModel([reply('')]),BASE,[self.tool]).reason,'empty_final_response')

    def test_assistant_content_and_parallel_batch_preserved_once(self):
        initial=reply('I will read both values.',[call('read',{'value':1},'a'),call('read',{'value':2},'b')])
        model=SequenceModel([initial,reply('Both observations received.')]);result=run(model,BASE,[self.tool])
        self.assertEqual(result.messages[2],initial['message'])
        self.assertEqual([m['tool_call_id'] for m in result.messages[3:5]],['a','b'])
        self.assertEqual(model.requests[1]['messages'],BASE+[initial['message']]+result.messages[3:5])
        self.assertEqual(result.tool_executions,2);groups(result.messages)

    def test_rollback_fails_closed_without_explicit_scoped_approval(self):
        schema=dict(type='object',properties=dict(service=dict(type='string'),target_version=dict(type='string')),required=['service','target_version'])
        dangerous=Tool('rollback_deploy',schema,lambda **args:self.effects.append(args),True)
        first=reply('Proposed rollback.',[call('rollback_deploy',dict(service='checkout-api',target_version='v41'),'r')])
        for approvals in [(),(Approval('rollback_deploy','another-service','v41'),),(Approval('rollback_deploy','checkout-api','v40'),)]:
            result=run(SequenceModel([first]),BASE,[dangerous],approvals=approvals)
            self.assertEqual(result.status,'blocked');self.assertEqual(self.effects,[])

    def test_batch_preflight_prevents_partial_dispatch(self):
        danger=Tool('write',SCHEMA,lambda value:self.effects.append(value),True)
        result=run(SequenceModel([reply(None,[call('read',{'value':1},'a'),call('write',{'value':2},'b')])]),BASE,[self.tool,danger])
        self.assertEqual(result.status,'blocked');self.assertEqual(self.effects,[])

    def test_limit_reports_no_fabricated_final_answer(self):
        zero=run(SequenceModel([]),BASE,[self.tool],max_calls=0)
        one=run(SequenceModel([reply(None,[call('read',{'value':1},'a')])]),BASE,[self.tool],max_calls=1)
        for result,n in [(zero,0),(one,1)]:
            self.assertEqual((result.status,result.calls,result.final_message),('limited',n,None))
        self.assertEqual(one.messages[-1]['role'],'tool')

    def test_tool_budget_checks_entire_batch(self):
        result=run(SequenceModel([reply(None,[call('read',{'value':1},'a'),call('read',{'value':2},'b')])]),BASE,[self.tool],max_tools=1)
        self.assertEqual(result.reason,'tool_budget_exhausted');self.assertEqual(self.effects,[])

    def test_duplicate_ids_invalid_arguments_and_unknown_names_fail(self):
        bad_batches=[[call('read',{'value':1},'a'),call('read',{'value':2},'a')],
                     [call('read',{'value':'wrong'},'a')],[call('missing',{'value':1},'a')]]
        for batch in bad_batches:
            self.assertEqual(run(SequenceModel([reply(None,batch)]),BASE,[self.tool]).status,'failed')
        self.assertEqual(self.effects,[])

    def test_truncated_generation_is_not_final_success(self):
        self.assertEqual(run(SequenceModel([reply('unfinished',finish='length')]),BASE,[self.tool]).reason,'incomplete_generation')

    def test_tool_exception_becomes_correlated_observation(self):
        def fail(value):raise TimeoutError('fixture timeout')
        tool=Tool('read',SCHEMA,fail)
        result=run(SequenceModel([reply('Reading.',[call('read',{'value':1},'a')]),reply('Cannot confirm; a tool failed.')]),BASE,[tool])
        obs=result.messages[3]
        self.assertEqual(obs['tool_call_id'],'a');self.assertFalse(json.loads(obs['content'])['ok']);groups(result.messages)

class RetrievalMemoryTests(unittest.TestCase):
    def test_fixed_index_does_not_fit_query_or_depend_on_query_order(self):
        index=FixedIndex([Document('a','checkout rollback deploy'),Document('b','payment timeout stripe')])
        before=(deepcopy(index.vectorizer.vocabulary_),index.vectorizer.idf_.copy())
        first=index.search('checkout rollback');index.search('unseen invented vocabulary')
        self.assertEqual(first,index.search('checkout rollback'));self.assertEqual(before[0],index.vectorizer.vocabulary_)
        np.testing.assert_array_equal(before[1],index.vectorizer.idf_);self.assertEqual(index.fit_count,1)

    def test_retriever_is_an_actual_required_dependency(self):
        calls=[]
        tools=fixture_tools('.',lambda query:calls.append(query) or 'SPY_RESULT')
        retrieval=next(t for t in tools if t.name=='retrieve_runbook')
        self.assertEqual(retrieval.execute(query='checkout rollback'),'SPY_RESULT');self.assertEqual(calls,['checkout rollback'])
        with self.assertRaises(ValueError):fixture_tools('.',None)

    def test_memory_uses_observed_timeout_value_and_enforces_every_cap(self):
        raw='payment_timeout ms=800\ndeploy complete version=v42\nmetric error_rate=0.061'
        self.assertIn('payment_timeout_ms=800',compact(raw,100)['summary'])
        self.assertNotIn('ms=200',compact(raw,100)['summary'])
        for cap in range(50):self.assertLessEqual(compact(raw,cap)['tokens'],cap)
        self.assertEqual(compact(raw,0)['summary'],'')

if __name__=='__main__':unittest.main()
