"""CPU-only compilation acceptance on the complete active dialect partition.

No compilation timeout. Rejections and warnings are retained; acceptance is not
constraint enforcement. Prior completed native measurements may be reused with
explicit provenance; unfinished measurements are always retried.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import tempfile
import time

from benchmarking.grammar_headroom.audit_conservative_conditionals import schemas

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--system', choices=['ours', 'xgrammar', 'xgrammar-translation', 'llguidance'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compiler', type=Path)
    parser.add_argument('--reuse', type=Path)
    parser.add_argument('--tokenizer', type=Path, default=ROOT/'implementation/build/tokenizers/qwen3-4b')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output/(args.system+'.jsonl')
    if result_path.exists():
        parser.error('Choose a fresh output directory; preserve prior measurements')
    inventory_path = ROOT/'docs/draft202012_support_profile.json'
    inventory = json.loads(inventory_path.read_text())
    key = lambda r: (r['benchmark'], r['id'], r['schema_sha256'])
    wanted = {key(r): r for r in inventory['rows']}
    loaded = {}
    for meta, schema in schemas():
        identity = key(meta)
        if identity in wanted:
            assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == identity[2]
            loaded[identity] = schema
    assert set(loaded) == set(wanted)
    previous = {}
    if args.reuse:
        previous = {key(r): r for r in map(json.loads, args.reuse.read_text().splitlines())}
    metadata = dict(system=args.system, total=len(wanted), compiler_timeout=None,
                    scope='All active dialect rows, including screen exclusions; no generation or enforcement test',
                    inventory_sha256=hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
                    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    reuse=str(args.reuse) if args.reuse else None)
    if args.system == 'ours':
        if not args.compiler: parser.error('--compiler required for ours')
        metadata.update(compiler_sha256=hashlib.sha256(args.compiler.read_bytes()).hexdigest(),
                        max_output_bytes=8192, numeric_profile=dict(significant_digits=16,min_order=-12,max_order=12))
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        metadata.update(version=version(args.system.split('-')[0]),tokenizer=str(args.tokenizer),
                        tokenizer_sha256=hashlib.sha256((args.tokenizer/'tokenizer.json').read_bytes()).hexdigest())
        if args.system.startswith('xgrammar'):
            import xgrammar as xg
            info=xg.TokenizerInfo.from_huggingface(tokenizer,vocab_size=len(tokenizer),stop_token_ids=[tokenizer.eos_token_id])
            compiler=xg.GrammarCompiler(info,max_threads=1,cache_enabled=False)
            metadata['settings']=dict(strict_mode=False,any_order=False)
            metadata['stage']='schema_to_grammar' if args.system=='xgrammar-translation' else 'tokenizer_specific_compilation'
        else:
            import llguidance as llg
            import llguidance.hf
            info=llguidance.hf.from_tokenizer(tokenizer,n_vocab=len(tokenizer),eos_token=tokenizer.eos_token_id)
            metadata['settings']=dict(lenient=False,coerce_one_of=False)
    (args.output/(args.system+'_metadata.json')).write_text(json.dumps(metadata,indent=2)+'\n')
    # Previously slow cases go last, with no imposed deadline.
    ordered=sorted(wanted,key=lambda k:(previous.get(k,{}).get('compiler_result',{}).get('status')=='not_completed',k))
    counts=Counter()
    with result_path.open('w') as output, tempfile.TemporaryDirectory() as tmp:
        for index,identity in enumerate(ordered,1):
            schema=loaded[identity]; benchmark,name,sha=identity
            print(f'START {index}/{len(ordered)} {benchmark} {name}',flush=True)
            start=time.perf_counter(); provenance='fresh'
            old=previous.get(identity)
            if args.system=='ours' and old and old['compiler_result']['status']=='compiled':
                result=old['compiler_result']; elapsed=old['elapsed_seconds']; provenance='prior_frozen_v34_compilation'
            else:
                try:
                    if args.system=='ours':
                        source=Path(tmp)/'schema.json'; source.write_text(json.dumps(schema))
                        out=Path(tmp)/'stdout';err=Path(tmp)/'stderr'
                        with out.open('w') as stdout,err.open('w') as stderr:
                            process=subprocess.run([str(args.compiler),str(source),'8192',json.dumps(metadata['numeric_profile'])],stdout=stdout,stderr=stderr)
                        response=json.loads(out.read_bytes())
                        result={k:v for k,v in response.items() if k!='artifact'}
                        if process.returncode not in [0,1]:raise RuntimeError(err.read_text()[:4000])
                    elif args.system.startswith('xgrammar'):
                        compiled=(xg.Grammar.from_json_schema(json.dumps(schema),strict_mode=False,any_order=False)
                                  if args.system=='xgrammar-translation' else
                                  compiler.compile_json_schema(json.dumps(schema),strict_mode=False,any_order=False))
                        result=dict(status='compiled')
                        del compiled
                    else:
                        grammar=llg.LLMatcher.grammar_from_json_schema(json.dumps(schema),defaults='{"lenient":false,"coerce_one_of":false}')
                        matcher=llg.LLMatcher(info,grammar)
                        result=dict(status='error' if matcher.is_error() else 'compiled',warnings=matcher.get_grammar_warnings())
                        if matcher.is_error():result['message']=matcher.get_error()
                        del matcher
                except Exception as exc:
                    result=dict(status='error',code='BACKEND_ERROR',message=str(exc))
                elapsed=time.perf_counter()-start
            counts[result['status']]+=1
            row=dict(benchmark=benchmark,id=name,schema_sha256=sha,screen_status=wanted[identity]['status'],
                     result=result,elapsed_seconds=elapsed,provenance=provenance)
            output.write(json.dumps(row)+'\n');output.flush()
            print(f'DONE {index}/{len(ordered)} {result["status"]} {elapsed:.3f}s {provenance}',flush=True)
    (args.output/(args.system+'_summary.json')).write_text(json.dumps(dict(counts=counts,total=len(ordered)),indent=2)+'\n')


if __name__=='__main__':main()
