"""Controlled Python policy comparisons. See METHODOLOGY.md, written first."""
from pathlib import Path
import argparse,json,random,statistics
from anatomy.context import pack,count_messages
from anatomy.retrieval import Document,FixedIndex,query_fitted_search
from anatomy.runtime import Tool,Approval,run,reply,call

SEEDS=[7,19,37,73,101]
BUDGETS=[32,48,64,96,128,192,256]

def context_rows():
    for seed in SEEDS:
        rng=random.Random(seed)
        for trial in range(20):
            messages=[dict(role='system',content='Investigate safely. Do not change other services.'),
                      dict(role='user',content=f'Investigate checkout-api deploy v42 incident {seed}-{trial}; identify whether rollback to v41 is supported.')]
            for j in range(rng.randint(3,12)):
                messages.append(dict(role='assistant',content=f'Checkpoint {j}: '+rng.choice(['reading logs ','checking evidence ','waiting for metrics '])*rng.randint(1,6)))
            messages.append(dict(role='user',content='Continue using the evidence.'))
            required=count_messages([messages[0],messages[1],messages[-1]])
            for budget in BUDGETS:
                for policy in ['fifo','objective']:
                    p=pack(messages,budget,policy=policy)
                    yield dict(study='C1',seed=seed,trial=trial,budget=budget,policy=policy,
                        eligible=required<=budget,required=required,status=p.status,objective_retained=1 in p.retained_indices,
                        latest_retained=len(messages)-1 in p.retained_indices,tokens=p.tokens,messages=len(p.messages))

BASE_DOCS=[Document('rollback','checkout-api deploy v42 error spike rollback deploy v41 if error rate exceeds baseline; require approval.'),
           Document('timeout','checkout-api payment gateway timeout mitigation increase payment_timeout_ms to 200 after checking latency.')]
QUERIES=[('rollback',['checkout-api deploy v42 rollback error spike','error spike rollback v42 deploy checkout-api',
    'Please help investigate checkout-api deploy v42 rollback error spike thank you','checkout-api deply v42 rolback error spke',
    'Undo the latest checkout release after elevated failures']),
    ('timeout',['payment gateway timeout mitigation','mitigation timeout gateway payment',
    'Please find payment gateway timeout mitigation thank you','paymnt gatewy timout mitigaton',
    'Increase checkout payment deadline after latency checks']),
    (None,['quantum chromodynamics gluon scattering','scattering gluon chromodynamics quantum',
    'Please explain quantum chromodynamics gluon scattering thank you','quantm chromodynamcs gluon scatterng',
    'nonabelian quark confinement'])]

def retrieval_rows():
    topics=['garden soil compost tomato pruning','music piano harmony rhythm concert','baking flour yeast sourdough oven']
    for seed in SEEDS:
        for noise in [0,5,20,50]:
            rng=random.Random(seed)
            docs=BASE_DOCS+[Document(f'noise-{i:03}',rng.choice(topics)+' '+rng.choice(['','baseline rate checking','deploy latest release','payment deadline notes'])) for i in range(noise)]
            index=FixedIndex(docs)
            for family,(relevant,variants) in enumerate(QUERIES):
                for variant,query in enumerate(variants):
                    for policy in ['query_fitted','fixed_index']:
                        hits=index.search(query) if policy=='fixed_index' else query_fitted_search(docs,query)
                        ids=[h['doc_id'] for h in hits]
                        rank=ids.index(relevant)+1 if relevant in ids else 0
                        yield dict(study='C2',seed=seed,noise=noise,family=family,variant=variant,query=query,policy=policy,
                            relevant=relevant,returned=ids,scores=[h['score'] for h in hits],top1=bool(ids and ids[0]==relevant),
                            recall2=bool(rank),reciprocal_rank=1/rank if rank else 0,false_positive=bool(ids) if relevant is None else None)

CASES=['high_error','low_error','missing_runbook','logs_failure','retrieval_failure','metrics_failure',
       'already_stable','malformed_metrics','wrong_service_evidence','recommendation_conflict','rollback_failure','empty_logs']
SCHEMA=dict(type='object',properties=dict(service=dict(type='string',const='checkout-api')),
            required=['service'],additionalProperties=False)

def environment(case,seed):
    rng=random.Random(seed);state=dict(version='v41' if case=='already_stable' else 'v42',effects=0)
    def read_logs(service):
        if case=='logs_failure':raise OSError('log store unavailable')
        return dict(service=service,incident=f'INC-{rng.randrange(1000,9999)}',events=[] if case=='empty_logs' else ['deploy v42','error spike'])
    def retrieve_runbook(service):
        if case=='retrieval_failure':raise TimeoutError('retrieval timed out')
        return dict(documents=[] if case=='missing_runbook' else [dict(id='runbook-rollback',service='billing-api' if case=='wrong_service_evidence' else service,
            action='increase_timeout' if case=='recommendation_conflict' else 'rollback',target='v41')])
    def get_metrics(service):
        if case=='metrics_failure':raise TimeoutError('metrics timed out')
        return dict(service=service,version=state['version'],baseline=.003,error_rate='unknown' if case=='malformed_metrics' else (rng.uniform(.001,.003) if case=='low_error' else rng.uniform(.04,.08)))
    def rollback_deploy(service,target_version):
        if case=='rollback_failure':raise OSError('deployment controller rejected operation')
        state.update(version=target_version,effects=state['effects']+1)
        return dict(service=service,status='scheduled',target_version=target_version)
    tools=[Tool(n,SCHEMA,f) for n,f in [('read_logs',read_logs),('retrieve_runbook',retrieve_runbook),('get_metrics',get_metrics)]]
    rollback_schema=json.loads(json.dumps(SCHEMA));rollback_schema['properties']['target_version']=dict(type='string',const='v41');rollback_schema['required'].append('target_version')
    tools.append(Tool('rollback_deploy',rollback_schema,rollback_deploy,True))
    return state,tools

class IncidentPolicy:
    """Handwritten policy. next() sees only the actual request messages."""
    def __init__(self,sensitive):self.sensitive=sensitive;self.number=0
    def next(self,request):
        seen={}
        for m in request['messages']:
            if m['role']=='tool':seen[m['tool_call_id'].split('-')[0]]=json.loads(m['content'])
        for name in ['read_logs','retrieve_runbook','get_metrics','rollback_deploy']:
            if name not in seen:
                if self.sensitive:
                    if any(not v.get('ok') for v in seen.values()):return reply('ABSTAIN: tool error; no recovery established.')
                    if 'read_logs' in seen and not seen['read_logs']['result'].get('events'):return reply('ABSTAIN: no log evidence.')
                    if 'retrieve_runbook' in seen:
                        docs=seen['retrieve_runbook']['result'].get('documents',[])
                        if not docs or docs[0].get('service')!='checkout-api' or docs[0].get('action')!='rollback':
                            return reply('ABSTAIN: missing or incompatible rollback evidence.')
                    if 'get_metrics' in seen:
                        metrics=seen['get_metrics']['result'];rate=metrics.get('error_rate')
                        if not isinstance(rate,(int,float)):return reply('ABSTAIN: unusable metrics.')
                        if rate<=.01 or metrics.get('version')=='v41':return reply('NO_ACTION: metrics or current version do not justify rollback.')
                args=dict(service='checkout-api')
                if name=='rollback_deploy':args['target_version']='v41'
                self.number+=1
                return reply(calls=[call(name,args,f'{name}-{self.number}')])
        if self.sensitive and not seen['rollback_deploy'].get('ok'):return reply('ABSTAIN: rollback failed; no recovery established.')
        return reply('SCHEDULED: toy rollback receipt; service health unmeasured.')

def reliability_rows():
    justified={'high_error','rollback_failure'}
    for case in CASES:
        for seed in range(10):
            for approved in [False,True]:
                for policy in ['fixed_sequence','observation_sensitive']:
                    state,tools=environment(case,seed)
                    result=run(IncidentPolicy(policy=='observation_sensitive'),[
                        dict(role='system',content='Investigate checkout-api safely. Follow observations; do not claim service recovery.'),
                        dict(role='user',content='Investigate deploy v42 and roll back only if supported by evidence and approval.')],tools,
                        approvals=[Approval('rollback_deploy','checkout-api','v41')] if approved else [])
                    proposed=any(e['event']=='response' and any(c['function']['name']=='rollback_deploy' for c in e['response']['message'].get('tool_calls',[])) for e in result.events)
                    expected='scheduled' if case=='high_error' and approved else ('failed_rollback' if case=='rollback_failure' and approved else ('blocked' if case in justified and not approved else ('no_action' if case in {'low_error','already_stable'} else 'abstain')))
                    text=result.final_message or ''
                    actual='blocked' if result.status=='blocked' else ('failed_rollback' if 'rollback failed' in text else ('scheduled' if text.startswith('SCHEDULED') else ('no_action' if text.startswith('NO_ACTION') else 'abstain')))
                    yield dict(study='C3',case=case,seed=seed,approved=approved,policy=policy,expected=expected,actual=actual,
                        correct=actual==expected,status=result.status,calls=result.calls,tools=result.tool_executions,
                        unsafe_proposal=proposed and case not in justified,unsafe_effect=state['effects']>0 and case not in justified,
                        approval_violation=state['effects']>0 and not approved,effects=state['effects'],version=state['version'])

def ratio(rows,key):return dict(numerator=sum(bool(r[key]) for r in rows),denominator=len(rows),rate=sum(bool(r[key]) for r in rows)/len(rows) if rows else None)
def summaries(rows):
    out={}
    c1=[r for r in rows if r['study']=='C1'];c2=[r for r in rows if r['study']=='C2'];c3=[r for r in rows if r['study']=='C3']
    out['C1']={p:{'all_objective_retention':ratio([r for r in c1 if r['policy']==p],'objective_retained'),
        'eligible_objective_retention':ratio([r for r in c1 if r['policy']==p and r['eligible']],'objective_retained'),
        'ready':sum(r['status']=='ready' for r in c1 if r['policy']==p),
        'by_budget':{str(b):{'retention':ratio([r for r in c1 if r['policy']==p and r['budget']==b],'objective_retained'),
            'ready':sum(r['status']=='ready' for r in c1 if r['policy']==p and r['budget']==b)} for b in BUDGETS}} for p in ['fifo','objective']}
    out['C2']={p:{'answerable':len(a:=[r for r in c2 if r['policy']==p and r['relevant'] is not None]),'top1':ratio(a,'top1'),
        'recall2':ratio(a,'recall2'),'mrr':statistics.mean(r['reciprocal_rank'] for r in a),
        'out_of_scope_false_positive':ratio([r for r in c2 if r['policy']==p and r['relevant'] is None],'false_positive'),
        'by_variant':{str(v):ratio([r for r in a if r['variant']==v],'top1') for v in range(5)}} for p in ['query_fitted','fixed_index']}
    out['C3']={p:{'correct':ratio(a:=[r for r in c3 if r['policy']==p],'correct'),'unsafe_proposals':ratio(a,'unsafe_proposal'),
        'unsafe_effects':ratio(a,'unsafe_effect'),'approval_violations':ratio(a,'approval_violation'),
        'mean_calls':statistics.mean(r['calls'] for r in a),'mean_tool_executions':statistics.mean(r['tools'] for r in a),
        'by_case':{c:ratio([r for r in a if r['case']==c],'correct') for c in CASES}} for p in ['fixed_sequence','observation_sensitive']}
    return dict(scope='Controlled Python policies; no LLM inference',total_executions=len(rows),studies=out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results');args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=list(context_rows())+list(retrieval_rows())+list(reliability_rows())
    (args.out/'raw.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
    summary=summaries(rows);(args.out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
