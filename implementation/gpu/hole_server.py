"""Serial diagnostic hole backend. Bind loopback and access through an SSH tunnel."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import time
import threading
from implementation.live_comparison import Decoder,HoleMasks,DeferredHoleMask,GenerationFailure,MODEL,REVISION
from implementation.run_semantic_tasks import exact_json


def main():
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    parser=argparse.ArgumentParser();parser.add_argument('--vocabulary',type=Path,required=True)
    parser.add_argument('--port',type=int,default=8780)
    parser.add_argument('--model',default=MODEL);parser.add_argument('--revision',default=REVISION);args=parser.parse_args()
    tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,revision=args.revision,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
    decoder=Decoder(model,tokenizer);masks=HoleMasks(args.vocabulary,tokenizer,model.config.vocab_size)
    aot=masks.prewarm();print(f'MASK_AOT_SECONDS {aot:.3f}',flush=True)
    generation_lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def respond(self,body,status=200):
            raw=exact_json(body).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)))
            self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            self.respond(dict(ready=True,model=args.model,revision=args.revision,supported_completion_policies=['source_grounded','conformance_only']))
        def do_POST(self):
            with generation_lock:self.generate_answer()
        def generate_answer(self):
            if self.path!='/answer':return self.respond({'error':'NOT_FOUND'},404)
            mask=None
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1024*1024:raise ValueError('REQUEST_SIZE_LIMIT')
                data=json.loads(self.rfile.read(size));reasoning=data.get('reasoning',False);tokens=data.get('max_tokens',2048 if reasoning else 256)
                if type(tokens) is not int or not 1<=tokens<=4096:raise ValueError('INVALID_TOKEN_LIMIT')
                conformance_only=data.get('conformance_only',False)
                if type(conformance_only) is not bool:raise ValueError('INVALID_COMPLETION_POLICY')
                before=masks.prepare_seconds
                if data.get('masked',True):mask=DeferredHoleMask(masks,data['decision'],allow_semantic_failure=not conformance_only);kind='native_local'
                else:kind='unmasked'
                result=decoder.generate(data['prompt'],tokens,mask,reasoning=reasoning)
                result['metadata'].update(completion_policy='conformance_only' if conformance_only else 'source_grounded',mask_kind=mask.kind if mask is not None else kind,mask_prepare_seconds=masks.prepare_seconds-before,model=args.model)
                self.respond(result)
            except GenerationFailure as exc:self.respond(dict(error=str(exc),partial_wire=exc.wire,metadata=exc.metadata))
            except Exception as exc:self.respond({'error':str(exc)},400)
            finally:
                if mask is not None and hasattr(mask,'cancel'):mask.cancel()
    print(f'READY serial hole server 127.0.0.1:{args.port}',flush=True)
    try:ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
    finally:masks.close()

if __name__=='__main__':main()
