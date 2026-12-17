"""Fixture tools with explicit retrieval injection and scoped side effects."""
from pathlib import Path
from .runtime import Tool

OBJECT=lambda props,required:dict(type='object',properties=props,required=required,additionalProperties=False)
SERVICE=dict(type='string',const='checkout-api')
SCHEMAS={
 'read_logs':OBJECT(dict(service=SERVICE,lines=dict(type='integer',minimum=1,maximum=500)),['service']),
 'retrieve_runbook':OBJECT(dict(query=dict(type='string',minLength=3)),['query']),
 'metrics_query':OBJECT(dict(service=SERVICE,metric=dict(type='string')),['service','metric']),
 'rollback_deploy':OBJECT(dict(service=SERVICE,target_version=dict(type='string',const='v41')),['service','target_version'])}

def fixture_tools(fixtures,retriever):
    if retriever is None or not callable(retriever):raise ValueError('retriever dependency is required')
    root=Path(fixtures)
    def read_logs(service,lines=10):return '\n'.join((root/'logs/checkout_api_snippet.log').read_text().strip().splitlines()[-lines:])
    def retrieve_runbook(query):return retriever(query)
    def metrics_query(service,metric):
        if metric!='error_rate':raise ValueError('unsupported metric')
        return dict(baseline=0.003,current=0.061)
    def rollback_deploy(service,target_version):return 'SIMULATED rollback '+service+' -> '+target_version+' scheduled'
    functions=locals()
    return [Tool(name,schema,functions[name],name=='rollback_deploy') for name,schema in SCHEMAS.items()]
