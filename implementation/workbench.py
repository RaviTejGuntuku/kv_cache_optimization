"""Loopback-only interactive compiler/generator workbench. No scripted model answers."""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import uuid

from implementation.model_prompt import render_prefix, render_concise, render_compact, render_conformance

RENDERERS = dict(prefix=render_prefix, concise=render_concise, compact=render_compact, conformance=render_conformance)
from implementation.run_semantic_tasks import exact_json,parse_final,parse_json,prompt_packet,compile_schema
from implementation.runtime_session import RuntimeSession
from implementation.tests.check_contract_tasks import MANIFEST


def pretty_schema(value,depth=0):
    if not isinstance(value,(dict,list)) or not value:return exact_json(value)
    if isinstance(value,dict):
        opening,closing='{','}'
        entries=[exact_json(key)+': '+pretty_schema(item,depth+1) for key,item in value.items()]
    else:
        opening,closing='[',']'
        entries=[pretty_schema(item,depth+1) for item in value]
    return opening+'\n'+',\n'.join('  '*(depth+1)+entry for entry in entries)+'\n'+'  '*depth+closing


def task_catalog():
    paths=[MANIFEST,Path(__file__).resolve().parents[1]/'docs/v26_corpus_smoke/tasks.json']
    rows=[]
    for path in paths:
        for task in parse_json(path.read_text())['tasks']:
            origin=task.get('schema_origin','original')
            provenance=('Extracted subschema · authored request' if origin=='extracted_subschema'
                        else 'Original schema · authored request' if task.get('task_origin')=='authored_prompt'
                        else 'Original benchmark schema and request')
            rows.append(dict(id=task['id'],name=task['upstream_id'],
                             tier=task.get('tier','supplemental'),provenance=provenance,
                             schema=task['schema'],schema_text=pretty_schema(task['schema']),
                             task=task['input']['prompt_or_description']))
    return rows


class Workbench:
    def __init__(self,model_url=None):
        self.model_url=model_url
        self.sessions=OrderedDict();self.lock=threading.Lock()

    @staticmethod
    def close_session(session):
        native=session.pop('native',None)
        if native is not None:native.close()

    def close(self):
        with self.lock:
            for session in self.sessions.values():self.close_session(session)
            self.sessions.clear()

    def model_info(self):
        if not self.model_url:return dict(model_available=False)
        import requests
        try:
            response=requests.get(self.model_url.rstrip('/')+'/',timeout=1)
            response.raise_for_status();info=response.json()
            return dict(model_available=info.get('ready') is True,model=info.get('model'))
        except (requests.RequestException,ValueError):return dict(model_available=False)

    def evaluate(self,session):
        result=session['native'].receive()
        if result['status']!='need_input':self.close_session(session)
        session['result']=result
        response=dict(session_id=session['id'],revision=len(session['answers']),result=result,
                      result_text=pretty_schema(result),remaining_model_tokens=session['remaining_model_tokens'],
                      completion_policy='conformance_only' if session['prompt_style']=='conformance' else 'source_grounded')
        if result['status']=='need_input':
            packet=prompt_packet(session['case'],result,len(session['answers']))
            response.update(packet=packet,prompt=RENDERERS[session['prompt_style']](packet))
        return response

    def compile(self,data):
        schema=parse_json(data['schema_text']) if 'schema_text' in data else data['schema']
        budget=data.get('max_output_bytes',8192)
        prompt_style=data.get('prompt_style','prefix')
        if prompt_style not in RENDERERS:raise ValueError('INVALID_PROMPT_STYLE')
        if type(budget) is not int or not 0<=budget<=100000: raise ValueError('INVALID_BYTE_BUDGET')
        model_budget=data.get('max_model_tokens',2048)
        if type(model_budget) is not int or not 1<=model_budget<=32768:raise ValueError('INVALID_MODEL_TOKEN_BUDGET')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'schema';path.write_text(exact_json(schema))
            compiled=compile_schema(path,budget,data.get('numeric_profile'),data.get('generation_limits'))
        if compiled['status']!='compiled': return dict(result=compiled)
        session_id=uuid.uuid4().hex
        session=dict(id=session_id,prompt_style=prompt_style,artifact=compiled['artifact'],answers=[],remaining_model_tokens=model_budget,model_calls=0,pending=False,case=dict(id=session_id,
            schema=schema,numeric_profile=data.get('numeric_profile'),task=data.get('task',''),source=data.get('source',''),max_output_bytes=budget))
        with self.lock:
            with tempfile.TemporaryDirectory() as directory:
                artifact=Path(directory)/'artifact'
                artifact.write_text(exact_json(session['artifact']))
                session['native']=RuntimeSession(artifact)
                try:result=self.evaluate(session)
                except Exception:
                    self.close_session(session)
                    raise
            self.sessions[session_id]=session
            while len(self.sessions)>128:
                _,evicted=self.sessions.popitem(last=False)
                self.close_session(evicted)
            return result

    def answer(self,data):
        with self.lock:
            session=self.sessions[data['session_id']]
            if data['revision']!=len(session['answers']):raise ValueError('STALE_RESPONSE')
            decision=session['result']
            if decision['status']!='need_input':raise ValueError('SESSION_FINISHED')
            if session['pending']:raise ValueError('MODEL_REQUEST_IN_FLIGHT')
            wire=data['wire']
            try:parsed=parse_final(wire)
            except (ValueError,TypeError):
                session['answers'].append(None)
                session['result']=dict(status='error',code='MODEL_OUTPUT_INVALID')
                self.close_session(session)
                return dict(session_id=session['id'],revision=len(session['answers']),result=session['result'])
            is_failure=isinstance(parsed,dict) and ('\n!FAIL ' in wire or wire.startswith('!FAIL '))
            if decision.get('response_codec') in ['json_number_text','json_object_text','json_value_text'] and not is_failure:
                parsed=wire
            session['answers'].append(parsed)
            session['native'].send(parsed)
            return self.evaluate(session)

    def ask_model(self,data):
        import requests
        if not self.model_url:raise ValueError('MODEL_BACKEND_NOT_CONFIGURED')
        with self.lock:
            session=self.sessions[data['session_id']]
            if data['revision']!=len(session['answers']):raise ValueError('STALE_RESPONSE')
            decision=session['result']
            if decision['status']!='need_input':raise ValueError('SESSION_FINISHED')
            if session['pending']:raise ValueError('MODEL_REQUEST_IN_FLIGHT')
            if session['remaining_model_tokens']<1 or session['model_calls']>=128:
                code='TOKEN_LIMIT_EXCEEDED' if session['remaining_model_tokens']<1 else 'HOLE_LIMIT_EXCEEDED'
                session['result']=dict(status='error',code=code)
                self.close_session(session)
                return dict(session_id=session['id'],revision=len(session['answers']),result=session['result'],remaining_model_tokens=session['remaining_model_tokens'])
            packet=prompt_packet(session['case'],decision,data['revision'])
            tokens=min(2048 if data.get('reasoning',False) else 256,session['remaining_model_tokens'])
            session['pending']=True;session['model_calls']+=1
        try:
            response=requests.post(self.model_url.rstrip('/')+'/answer',json=dict(prompt=RENDERERS[session['prompt_style']](packet),
                decision=decision,masked=data.get('masked',True),reasoning=data.get('reasoning',False),
                conformance_only=session['prompt_style']=='conformance',max_tokens=tokens),timeout=180)
            response.raise_for_status();answer=response.json()
        except (requests.RequestException,ValueError) as exc:
            answer=dict(error='MODEL_BACKEND_ERROR',detail=str(exc))
        with self.lock:
            session['pending']=False
            used=answer.get('metadata',{}).get('output_tokens',tokens)
            if type(used) is not int or not 0<=used<=tokens:
                used=tokens;answer=dict(error='MODEL_BACKEND_ERROR',detail='Invalid token accounting')
            session['remaining_model_tokens']-=used
        if 'error' in answer:
            with self.lock:
                if data['revision']!=len(session['answers']):raise ValueError('STALE_RESPONSE')
                session['answers'].append(None)
                session['result']=dict(status='error',code=answer['error'])
                self.close_session(session)
                return dict(session_id=session['id'],revision=len(session['answers']),
                            result=session['result'],model_answer=answer,remaining_model_tokens=session['remaining_model_tokens'])
        result=self.answer(dict(session_id=data['session_id'],revision=data['revision'],wire=answer['wire']))
        result['model_answer']=answer
        return result


def make_handler(workbench):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self,value,status=200):
            body=exact_json(value).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            if self.path=='/api/config':return self.send_json(workbench.model_info())
            if self.path=='/api/tasks':
                return self.send_json(task_catalog())
            if self.path not in ['/','/index.html']:return self.send_json({'error':'NOT_FOUND'},404)
            body=Path(__file__).with_name('workbench.html').read_bytes()
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_POST(self):
            # No cross-site browser calls to a local engine.
            origin=self.headers.get('Origin')
            if origin and origin!=f'http://{self.headers.get("Host")}':return self.send_json({'error':'ORIGIN_REJECTED'},403)
            if self.headers.get('Content-Type','').split(';')[0]!='application/json':return self.send_json({'error':'JSON_REQUIRED'},415)
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=1024*1024:raise ValueError('REQUEST_SIZE_LIMIT')
                data=parse_json(self.rfile.read(length))
                if self.path=='/api/compile': result=workbench.compile(data)
                elif self.path=='/api/answer': result=workbench.answer(data)
                elif self.path=='/api/model': result=workbench.ask_model(data)
                else:return self.send_json({'error':'NOT_FOUND'},404)
                self.send_json(result)
            except (ValueError,KeyError,TypeError) as exc:self.send_json({'error':str(exc)},400)
            except Exception as exc:self.send_json({'error':'ENGINE_ERROR','detail':str(exc)},500)
    return Handler


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8772)
    parser.add_argument('--model-url',help='Fixed diagnostic backend, normally an SSH-tunneled loopback URL')
    args=parser.parse_args()
    print(f'Engine workbench: http://127.0.0.1:{args.port}',flush=True)
    workbench=Workbench(args.model_url)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(workbench))
    try:server.serve_forever()
    finally:
        server.server_close()
        workbench.close()
