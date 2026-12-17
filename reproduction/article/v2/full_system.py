"""Reproduce the cumulative architecture's actual fixture-backed Python trace."""
from dataclasses import asdict
from anatomy.runtime import Approval,run,reply
from anatomy.tools import fixture_tools
from anatomy.retrieval import Document,FixedIndex
from incident_agent.sim_llm import ScriptedIncidentModel

def capture(fixtures):
    index=FixedIndex([Document(p.name,p.read_text()) for p in sorted((fixtures/'runbooks').glob('*.md'))])
    def retrieve(query):
        return '\n\n'.join('[Doc:'+h['doc_id']+']\n'+h['text'] for h in index.search(query))
    class Adapter:
        def __init__(self):self.model=ScriptedIncidentModel()
        def next(self,request):
            r=self.model.next(request['messages'])
            return reply(r.content,r.tool_calls if r.kind=='tool_calls' else None)
    result=run(Adapter(),[dict(role='system',content='Incident assistant for checkout-api. Use tools; cite runbooks.'),
        dict(role='user',content='6.1% errors after deploy v42 on checkout-api. Diagnose and remediate.')],
        fixture_tools(fixtures,retrieve),approvals=[Approval('rollback_deploy','checkout-api','v41')])
    assert result.status=='completed' and result.calls==5 and result.tool_executions==4
    return asdict(result)
