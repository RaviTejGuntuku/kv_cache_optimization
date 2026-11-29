"""CPU compatibility check against supplied real tokenizer files (no weights)."""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from tokenizers import Tokenizer
from implementation.tokenizer_bytes import byte_vocabulary
from implementation.run_semantic_tasks import RUNTIME


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    raw=(args.directory/'tokenizer.json').read_bytes()
    cfg=(args.directory/'tokenizer_config.json').read_bytes()
    data=json.loads(raw)
    vocab,eos=byte_vocabulary(data,json.loads(cfg))
    tokenizer=Tokenizer.from_file(str(args.directory/'tokenizer.json'))
    special={t['id'] for t in data['added_tokens'] if t['special']}
    for i,wire in enumerate(vocab):
        if i not in special:
            assert tokenizer.decode([i],skip_special_tokens=False)==wire.decode('utf-8',errors='replace'), i
    samples=['0','10','100000000','"Boston"','"é / 中文 / 😀"','\n!FAIL EVIDENCE_MISSING']
    for text in samples:
        tokens=tokenizer.encode(text,add_special_tokens=False).ids
        assert b''.join(vocab[i] for i in tokens)==text.encode('utf-8')
    reports=[]
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'request.json'
        cases=[dict(kind='finite',values=['0','1','2']),
               dict(kind='count',min_count=0,max_count=9),
               dict(kind='count',min_count=90,max_count=110),
               dict(kind='number',max_value_bytes=8)]
        for case in cases:
            request=dict(case,vocabulary=[list(v) for v in vocab],eos_id=eos,max_tokens=2,tokens=[])
            path.write_text(json.dumps(request))
            p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True,check=True)
            result=json.loads(p.stdout)
            # With two tokens including EOS, only complete one-token answers fit.
            def valid(wire):
                if case['kind']=='finite': return wire in [s.encode() for s in case['values']]
                if case['kind']=='number':
                    return len(wire)<=case['max_value_bytes'] and re.fullmatch(rb'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?',wire) is not None
                return wire.isdigit() and str(int(wire)).encode()==wire and case['min_count']<=int(wire)<=case['max_count']
            expected=[i for i,v in enumerate(vocab) if i not in special and valid(v)]
            assert result['allowed']==expected,(case,result['allowed'],expected)
            reports.append(dict(domain=case,allowed_token_ids=expected,checks_passed=True,
                                automaton_states=result.get('automaton_states')))
        sequence=tokenizer.encode('90',add_special_tokens=False).ids+[eos]
        request=dict(kind='count',min_count=90,max_count=110,
                     vocabulary=[list(v) for v in vocab],eos_id=eos,max_tokens=len(sequence),tokens=sequence)
        path.write_text(json.dumps(request))
        p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True,check=True)
        final=json.loads(p.stdout)
        assert final['status']=='complete' and final['wire']=='90'
        reports.append(dict(domain={'min_count':90,'max_count':110},token_sequence=sequence,
                            exact_token_budget=len(sequence),checks_passed=True))
        wire='-1.2e3'
        sequence=tokenizer.encode(wire,add_special_tokens=False).ids+[eos]
        request=dict(kind='number',max_value_bytes=len(wire),compiled_max_bytes=32,
                     vocabulary=[list(v) for v in vocab],eos_id=eos,max_tokens=len(sequence),tokens=sequence)
        path.write_text(json.dumps(request))
        p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True,check=True)
        final=json.loads(p.stdout)
        assert final['status']=='complete' and final['wire']==wire
        reports.append(dict(domain={'type':'number','max_value_bytes':len(wire)},token_sequence=sequence,
                            exact_token_budget=len(sequence),checks_passed=True))
        for value in ['Boston','é / 中文 / 😀','quote: " and newline: \n']:
            wire=json.dumps(value,ensure_ascii=False)
            sequence=tokenizer.encode(wire,add_special_tokens=False).ids
            request=dict(min_chars=len(value),max_chars=len(value),max_value_bytes=len(wire.encode()),
                         chunks=[list(vocab[t]) for t in sequence])
            path.write_text(json.dumps(request))
            p=subprocess.run([str(RUNTIME.with_name('string-prefix')),str(path)],capture_output=True,text=True,check=True)
            final=json.loads(p.stdout)
            assert all(s['accepted'] for s in final['steps']) and final['steps'][-1]['complete']
            assert final['steps'][-1]['characters']==len(value)
            assert final['steps'][-1]['serialized_bytes']==len(wire.encode())
            reports.append(dict(domain={'type':'string-prefix-parser'},token_sequence=sequence,
                                characters=len(value),serialized_bytes=len(wire.encode()),checks_passed=True))
            masked=dict(kind='string',max_value_bytes=len(wire.encode()),compiled_max_bytes=128,
                        vocabulary=[list(v) for v in vocab],eos_id=eos,
                        max_tokens=len(sequence)+1,tokens=sequence+[eos])
            path.write_text(json.dumps(masked))
            p=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(path)],capture_output=True,text=True,check=True)
            completed=json.loads(p.stdout)
            assert completed['status']=='complete' and completed['wire']==wire
            reports.append(dict(domain={'type':'string-mask'},token_sequence=sequence+[eos],
                                serialized_bytes=len(wire.encode()),checks_passed=True))

    report=dict(execution='CPU tokenizer checks only; no model weights, inference, or GPU',
        revision=(args.directory/'revision.txt').read_text().strip(),
        tokenizer_sha256=hashlib.sha256(raw).hexdigest(), config_sha256=hashlib.sha256(cfg).hexdigest(),
        vocabulary_size=len(vocab),eos_id=eos,individual_token_decodes_checked=len(vocab)-len(special),
        sequence_roundtrips_checked=len(samples),cases=reports)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(vocab)} token IDs checked; finite/count/number oracle and real string-mask trajectories pass.')


if __name__=='__main__': main()
