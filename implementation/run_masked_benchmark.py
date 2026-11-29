"""Original T03, scripted answers, persistent native masks and real token IDs."""
import argparse
import json
from pathlib import Path
import tempfile
from tokenizers import Tokenizer
from implementation.mask_client import MaskClient
from implementation.run_benchmark_tasks import scores_case
from implementation.run_semantic_tasks import run, invoke, COMPILER, RUNTIME, exact_json
from implementation.tokenizer_bytes import byte_vocabulary


def run_scores(tokenizer,vocabulary,eos,max_tokens=64):
    case=scores_case(); token_trace=[]
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory); schema=root/'schema'; artifact=root/'artifact'; answers=root/'answers'; vocab=root/'vocab'
        schema.write_text(exact_json(case['schema']))
        compiled=invoke(COMPILER,schema,case['max_output_bytes'])
        artifact.write_text(exact_json(compiled['artifact'])); answers.write_text('[]')
        initial=invoke(RUNTIME,artifact,answers)
        assert initial['kind']=='COUNT' and initial['path']==''
        vocab.write_text(json.dumps(dict(vocabulary=[list(b) for b in vocabulary],eos_id=eos)))
        with MaskClient(vocab) as backend:
            # Compile all profiles before consuming the first answer token.
            profiles={
                'count':dict(kind='count',min_count=initial['min_count'],max_count=initial['max_count']),
                'presence':dict(kind='finite',values=['0','1']),
                'number':dict(kind='number',max_value_bytes=case['max_output_bytes']),
                'string':dict(kind='string',max_value_bytes=case['max_output_bytes']),
            }
            for name,spec in profiles.items():
                result=backend.command(op='compile',id=name,spec=spec)
                assert result['status']=='compiled',result

            def filter_wire(decision,wire):
                kind=decision['kind']; extra={}
                if kind=='COUNT':
                    assert (decision['min_count'],decision['max_count'])==(initial['min_count'],initial['max_count'])
                    profile='count'
                elif kind=='PRESENCE':
                    assert decision['options']==['omit','include']
                    profile='presence'
                else:
                    assert kind=='VALUE' and decision.get('role')!='additional_properties'
                    domain=decision['schema_constraints']; profile=domain['type']
                    assert profile in ['string','number']
                    assert domain.get('minLength',0)==0 and 'maxLength' not in domain
                    extra['max_value_bytes']=decision['max_value_bytes']
                session=f"hole-{len(token_trace)}"
                state=backend.command(op='start',id=session,domain=profile,max_tokens=max_tokens,**extra)
                tokens=tokenizer.encode(wire,add_special_tokens=False).ids+[eos]
                for token in tokens:
                    assert state['status']=='pending' and token in state['allowed'],(decision['path'],token,state['status'])
                    state=backend.command(op='accept',id=session,token=token,position=state['position'],generation=state['generation'])
                assert state['status']=='complete' and state['wire']==wire,state
                token_trace.append(dict(path=decision['path'],kind=kind,profile=profile,tokens=tokens,
                                        max_tokens=max_tokens,remaining_tokens=state['remaining_tokens'],checks_passed=True))
                backend.command(op='cancel',id=session,generation=state['generation'])
                return state['wire']
            result=run(case,wire_filter=filter_wire)
    return dict(note='Scripted CPU integration, not model inference. Mask profiles compiled before first answer. Generator still uses replay harness.',
                task=result,native_mask_sessions=token_trace,compiled_profile_count=len(profiles))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('tokenizer_directory',type=Path); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); root=args.tokenizer_directory
    data=json.loads((root/'tokenizer.json').read_text()); config=json.loads((root/'tokenizer_config.json').read_text())
    vocabulary,eos=byte_vocabulary(data,config)
    result=run_scores(Tokenizer.from_file(str(root/'tokenizer.json')),vocabulary,eos)
    result['tokenizer_revision']=(root/'revision.txt').read_text().strip()
    args.output.write_text(exact_json(result)+'\n')
    print(f"T03: {len(result['native_mask_sessions'])} persistent masked holes; schema and fixture checks passed.")


if __name__=='__main__': main()
