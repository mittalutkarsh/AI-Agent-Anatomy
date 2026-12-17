"""OpenAI Chat Completions text/function subset, simulated model boundary.

Protocol batches are preserved together; executors run sequentially here.
Termination means a completed protocol exchange, not task success.
"""
from copy import deepcopy
from dataclasses import dataclass,field
import json
from jsonschema import Draft202012Validator

@dataclass(frozen=True)
class Tool:
    name: str
    schema: dict
    execute: object
    side_effect: bool = False

    def definition(self):
        return dict(type='function',function=dict(name=self.name,description='Incident operation '+self.name,
                    parameters=deepcopy(self.schema)))

@dataclass(frozen=True)
class Approval:
    tool: str
    service: str
    target_version: str

@dataclass
class Run:
    status: str
    calls: int
    tool_executions: int
    messages: list
    final_message: str | None
    reason: str
    events: list = field(default_factory=list)

class SequenceModel:
    """Deterministic protocol fixture. Never infer or call an external provider."""
    def __init__(self,replies):self.replies=iter(deepcopy(replies));self.requests=[]
    def next(self,request):
        self.requests.append(deepcopy(request))
        return next(self.replies)

def reply(content=None,calls=None,finish=None):
    message=dict(role='assistant',content=content)
    if calls is not None:message['tool_calls']=calls
    return dict(message=message,finish_reason=finish or ('tool_calls' if calls else 'stop'))

def call(name,args,id):
    return dict(id=id,type='function',function=dict(name=name,arguments=json.dumps(args)))

def run(model,messages,tools,*,approvals=(),max_calls=8,max_tools=32,model_name='local-simulated-policy'):
    if max_calls < 0 or max_tools < 0:raise ValueError('limits must be nonnegative')
    history=deepcopy(messages);registry={t.name:t for t in tools}
    if len(registry)!=len(tools):raise ValueError('duplicate tools')
    approved=set(approvals);calls=0;executions=0;events=[]
    used_ids={c['id'] for m in history for c in (m.get('tool_calls') or [])}
    def done(status,reason,final=None):
        events.append(dict(event='terminal',status=status,reason=reason,calls=calls,tool_executions=executions))
        return Run(status,calls,executions,deepcopy(history),final,reason,deepcopy(events))
    while calls < max_calls:
        request=dict(model=model_name,messages=deepcopy(history),tools=[t.definition() for t in tools],parallel_tool_calls=True)
        events.append(dict(event='request',request=deepcopy(request)));calls+=1
        try:response=model.next(request)
        except Exception as error:
            events.append(dict(event='model_error',type=type(error).__name__))
            return done('failed','model_error')
        events.append(dict(event='response',response=deepcopy(response)))
        if not isinstance(response,dict):return done('failed','invalid_model_response')
        message=response.get('message',{});finish=response.get('finish_reason')
        if not isinstance(message,dict):return done('failed','invalid_model_response')
        if message.get('role')!='assistant':return done('failed','invalid_assistant_role')
        if not isinstance(message.get('content'),(str,type(None))):return done('failed','unsupported_content_type')
        batch=message.get('tool_calls')
        if batch is not None and not isinstance(batch,list):return done('failed','invalid_tool_batch')
        if batch:
            if finish!='tool_calls':return done('failed','inconsistent_finish_reason')
            if executions+len(batch)>max_tools:return done('limited','tool_budget_exhausted')
            planned=[];batch_ids=set()
            try:
                for raw in batch:
                    ident=raw['id'];function=raw['function'];name=function['name']
                    if raw.get('type')!='function' or not isinstance(ident,str) or not ident:raise ValueError('invalid call')
                    if ident in used_ids or ident in batch_ids:raise ValueError('duplicate call ID')
                    batch_ids.add(ident)
                    # The named wire protocol supplies a JSON string, not a dict.
                    if not isinstance(function['arguments'],str):raise ValueError('arguments must be a JSON string')
                    args=json.loads(function['arguments']);tool=registry[name]
                    Draft202012Validator(tool.schema).validate(args)
                    planned.append((ident,tool,args))
            except Exception as error:
                events.append(dict(event='validation_error',type=type(error).__name__))
                return done('failed','invalid_tool_call')
            # Preflight the complete batch. No earlier call executes if a later
            # side effect lacks approval bound to its actual resource/arguments.
            for ident,tool,args in planned:
                scope=Approval(tool.name,args.get('service',''),args.get('target_version',''))
                if tool.side_effect and scope not in approved:
                    events.append(dict(event='approval_required',tool=tool.name,arguments=deepcopy(args)))
                    return done('blocked','approval_required')
            history.append(deepcopy(message));used_ids.update(batch_ids)
            for ident,tool,args in planned:
                executions+=1
                try:
                    value=tool.execute(**args)
                    content=value if isinstance(value,str) else json.dumps(dict(ok=True,result=value),sort_keys=True)
                    error=False
                except Exception as exc:
                    content=json.dumps(dict(ok=False,error=dict(type=type(exc).__name__,message=str(exc))),sort_keys=True)
                    error=True
                observation=dict(role='tool',tool_call_id=ident,content=content)
                history.append(observation)
                events.append(dict(event='observation',tool=tool.name,arguments=deepcopy(args),message=deepcopy(observation),error=error))
            events.append(dict(event='context',messages=deepcopy(history)))
            continue
        if finish=='tool_calls':return done('failed','empty_tool_batch')
        if finish!='stop':return done('failed','incomplete_generation')
        if not isinstance(message.get('content'),(str,type(None))):return done('failed','unsupported_content_type')
        if not (message.get('content') or '').strip() and not message.get('refusal'):
            return done('failed','empty_final_response')
        history.append(deepcopy(message))
        return done('completed','final_response',message.get('content'))
    # Never report a user prompt or a tool result as a final assistant answer.
    return done('limited','model_call_budget_exhausted')
