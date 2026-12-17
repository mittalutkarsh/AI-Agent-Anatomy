"""Actual loopback HTTP capture; scripted responses, no provider inference.

Implements the text/function subset of the OpenAI Chat Completions protocol.
The model identifier is local, response IDs/created are explicit fixture values,
and usage is omitted because no provider tokenizer or model ran.
"""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.request import Request,urlopen
from threading import Thread
from dataclasses import asdict
from pathlib import Path
import json,argparse
from anatomy.runtime import SequenceModel,Tool,run,reply,call

def scenario():
    return SequenceModel([
        reply('I will inspect the logs and error rate.',[
            call('read_logs',dict(service='checkout-api'),'call_logs'),
            call('get_metrics',dict(service='checkout-api'),'call_metrics')]),
        reply('The fixture shows an error spike after deploy v42. Request scoped rollback approval; service recovery is not established.')])

def capture():
    scripted=scenario();exchanges=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            if self.path!='/v1/chat/completions':self.send_error(404);return
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            r=scripted.next(body)
            envelope=dict(id=f'chatcmpl-local-{len(exchanges)+1}',object='chat.completion',created=0,
                          model='local-simulated-policy',choices=[dict(index=0,message=r['message'],finish_reason=r['finish_reason'])])
            exchanges.append(dict(method='POST',path=self.path,content_type=self.headers['Content-Type'],request=body,response=envelope))
            encoded=json.dumps(envelope).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(encoded)));self.end_headers();self.wfile.write(encoded)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    class HTTPModel:
        def next(self,request):
            req=Request(f'http://127.0.0.1:{server.server_port}/v1/chat/completions',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
            with urlopen(req,timeout=5) as response:envelope=json.load(response)
            return envelope['choices'][0]
    schema=dict(type='object',properties=dict(service=dict(type='string',const='checkout-api')),required=['service'],additionalProperties=False)
    tools=[Tool('read_logs',schema,lambda service:dict(lines=['deploy version=v42','error_rate=0.061'])),
           Tool('get_metrics',schema,lambda service:dict(baseline=.003,current=.061))]
    try:
        result=run(HTTPModel(),[dict(role='system',content='Investigate checkout-api. Treat tool outputs as evidence. Do not perform changes without approval.'),
                              dict(role='user',content='Investigate checkout-api errors after deploy v42. Is rollback to v41 justified?')],tools)
    finally:server.shutdown();server.server_close();thread.join()
    assert result.status=='completed' and result.calls==2 and result.tool_executions==2
    assert exchanges[1]['request']['messages']==result.messages[:-1]
    return dict(protocol='OpenAI Chat Completions text/function subset',transport='Actual loopback HTTP; not api.openai.com',
        simulation='All assistant messages, IDs and created=0 are scripted fixture values; no model inference, billing usage or service recovery.',
        exchanges=exchanges,run=asdict(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path(__file__).parent/'results/wire.json');a=parser.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(capture(),indent=2)+'\n');print(a.out)
