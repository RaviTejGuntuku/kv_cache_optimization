"""Replay frozen valid/invalid probes through XGrammar's real-token matcher."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from transformers import AutoTokenizer
from implementation.live_comparison import BaselineMask
from implementation.task_manifest import load_manifest
from implementation.schema_validation import validator_for


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--tokenizer',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    manifest=load_manifest(args.manifest)
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
    rows=[]
    for task in manifest['tasks']:
        try:
            mask=BaselineMask('xgrammar_any_order',task['schema'],tokenizer,len(tokenizer))
        except Exception as error:
            rows.append(dict(id=task['id'],compile_error=str(error)))
            continue
        for index,probe in enumerate(task['probes']):
            mask.matcher.reset()
            wire=json.dumps(probe['instance'],ensure_ascii=False,separators=(',',':'))
            tokens=tokenizer.encode(wire,add_special_tokens=False)+[tokenizer.eos_token_id]
            accepted=True
            for token in tokens:
                mask.matcher.fill_next_token_bitmask(mask.bits)
                allowed=(int(mask.bits[0,token//32]) >> (token%32)) & 1
                if not allowed or not mask.matcher.accept_token(token):
                    accepted=False
                    break
            accepted=accepted and mask.matcher.is_terminated()
            errors=list(validator_for(task['schema']).iter_errors(probe['instance']))
            assert (not errors)==probe['expected_valid']
            rows.append(dict(validation_errors=[dict(keyword=e.validator,path=list(e.absolute_path),message=e.message) for e in errors],id=task['id'],probe_index=index,expected_valid=probe['expected_valid'],
                admitted_complete_token_sequence=accepted,instance=probe['instance'],tokens=len(tokens)))
        print('DONE',task['id'],flush=True)
    report=dict(scope='CPU token-sequence admission, not model generation. Rejection of one valid serialization does not prove the instance is ungeneratable.',
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        tokenizer_sha256=hashlib.sha256((args.tokenizer/'tokenizer.json').read_bytes()).hexdigest(),
        xgrammar_version=version('xgrammar'),strict_mode=False,any_order=True,rows=rows)
    report['counts']=dict(probes=sum('expected_valid' in r for r in rows),
        invalid_probes=sum(r.get('expected_valid') is False for r in rows),
        invalid_admitted=sum(r.get('expected_valid') is False and r['admitted_complete_token_sequence'] for r in rows),
        valid_probes=sum(r.get('expected_valid') is True for r in rows),
        valid_admitted=sum(r.get('expected_valid') is True and r['admitted_complete_token_sequence'] for r in rows),
        compile_errors=sum('compile_error' in r for r in rows))
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(report['counts'])


if __name__=='__main__':
    main()
