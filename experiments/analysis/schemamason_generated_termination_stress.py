"""Seeded generated development stress; not a semantic accuracy benchmark."""
import argparse,hashlib,json,random,signal,tempfile,time
from pathlib import Path
import torch
from implementation.context_admission import ByteChatTokenizer,ContextAdmissionError
from implementation.prepared_schema import PreparedSchema
from implementation.headroom_replay import write_immutable
from implementation.prompt_template_bundle import load_template_bundle
from experiments.analysis.schemamason_termination_stress import Selector,timed_out


def schema(r,depth=0):
    leaves=[{'type':'string','minLength':r.randrange(3),'maxLength':4},
            {'type':'integer','minimum':-3,'maximum':5}, {'enum':['a','雪','0']},
            {'type':'number','minimum':-1,'maximum':2,'multipleOf':0.25},
            {'type':['boolean','null']}]
    if depth==2:return r.choice(leaves)
    kind=r.randrange(5)
    if kind==0:return r.choice(leaves)
    if kind==1:
        fields={k:schema(r,depth+1) for k in ['a','雪/~'][:r.randint(1,2)]}
        return dict(type='object',properties=fields,required=[k for k in fields if r.choice([True,False])],additionalProperties=False)
    if kind==2:return dict(type='array',items=schema(r,depth+1),minItems=r.randrange(2),maxItems=2)
    if kind==3:return dict(type='array',items={'enum':['a','b','c']},minItems=r.randrange(2),maxItems=3,uniqueItems=True)
    return {'anyOf':[{'type':'string','maxLength':3},{'type':'integer','minimum':0,'maximum':3}]}


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=False)
    torch.set_num_threads(1);signal.signal(signal.SIGALRM,timed_out)
    cases=[schema(random.Random(i)) for i in range(64)]
    policy=dict(max_value_bytes=64,max_items=3,max_properties=3,max_key_bytes=8)
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    write_immutable(a.output/'manifest.json',dict(schemas=cases,seeds=list(range(64)),policy=policy,
        context_limit=1_000_000,tokenizer='reference byte tokenizer, not an LLM',
        scope='generated development stress; not benchmark accuracy, deployment admission coverage or proof',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    rows=[];tok=ByteChatTokenizer();tok.eos_token_id=256;vocabulary=[[i] for i in range(256)]+[[]]
    with tempfile.TemporaryDirectory() as td:
        v=Path(td)/'v.json';v.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=256)))
        for seed,s in enumerate(cases):
            h=None
            try:
                signal.alarm(90)
                h=PreparedSchema.prepare(s,v,tok,257,completion_policy=policy,measure_mass=False)
            except Exception as e:
                row=dict(seed=seed,status='preparation_failed',error=repr(e));rows.append(row)
                write_immutable(a.output/f'{len(rows):04}.json',row)
            finally:signal.alarm(0)
            if h is None:continue
            try:
                for strategy in ('extension','whitespace','random-rank'):
                    session=Selector(tok,vocabulary,1_000_000,'',strategy)
                    if strategy=='random-rank':
                        session.logits=torch.rand(257,generator=torch.Generator().manual_seed(seed))
                        session.logits[256]=-1e9
                    row=dict(seed=seed,strategy=strategy);started=time.monotonic()
                    try:
                        signal.alarm(90)
                        result=h.generate_semantic(session,'Return a schema-conformant value.',schema_context='omit',template_bundle=bundle,context_mode='preserve')
                        assert result['schema_valid']
                        row.update(status='valid_termination',output=result['output'],certificate=result['context_certificate'],trace=result['trace'])
                    except ContextAdmissionError as e:row.update(status='aot_rejection',certificate=e.certificate)
                    except Exception as e:row.update(status='execution_failure',error=repr(e))
                    finally:signal.alarm(0)
                    row.update(seconds=time.monotonic()-started,calls=session.calls,selected_tokens=sum(len(c['output_ids']) for c in session.calls))
                    rows.append(row);write_immutable(a.output/f'{len(rows):04}.json',row)
                    print(seed,strategy,row['status'],flush=True)
            finally:h.close()
    from collections import Counter
    write_immutable(a.output/'summary.json',dict(counts=dict(Counter(r['status'] for r in rows)),rows=len(rows),universal_proof=False))

if __name__=='__main__':main()
