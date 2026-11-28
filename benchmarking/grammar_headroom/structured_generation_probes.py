"""CPU oracle probes of the frozen schemas and actual backend token masks."""
import argparse
import json
from pathlib import Path
import time

from transformers import AutoConfig, AutoTokenizer

from .audit_xgrammar_schema_stress import order_instance
from .compare_schema_masks import xgrammar_replay, llguidance_replay
from .structured_generation_protocol import MODEL_REGISTRY, MODELS, normalize, tasks
from .structured_generation_session import XGrammarEngine, LLGuidanceEngine, SchemaRejected


def run(output, task_ids=None, model_ids=None):
    output.mkdir(parents=True,exist_ok=True)
    selected_models = [m for m in MODEL_REGISTRY if m[0] in model_ids] if model_ids else MODELS
    for model,revision in selected_models:
        tokenizer = AutoTokenizer.from_pretrained(model,revision=revision)
        config = AutoConfig.from_pretrained(model,revision=revision)
        eos = {151645,151643} if model.startswith('Qwen/') else {2}
        for task in tasks():
            if task_ids and task['task_id'] not in task_ids:
                continue
            original = json.loads(Path(task['schema_path']).read_text())
            schema,edits = normalize(original)
            examples = json.loads(Path(task['examples_path']).read_text())
            cases = [('valid-'+str(i),v,True) for i,v in enumerate(examples['valid'])]
            cases += [('invalid-'+str(i),v['instance'],False) for i,v in enumerate(examples['invalid'])]
            cases += [('trivial-'+str(i),v,False) for i,v in enumerate([{},[],None,'',0,False])]
            for system in ['xgrammar','llguidance','llguidance_strict']:
                row = dict(model=model,revision=revision,task_id=task['task_id'],system=system,
                           normalization_edits=edits,probes=[],can_execute=False,kind='CPU mask probes; not generated accuracy')
                started = time.monotonic()
                try:
                    engine = (XGrammarEngine(schema,tokenizer,config.vocab_size,eos) if system=='xgrammar'
                              else LLGuidanceEngine(schema,tokenizer,config.vocab_size,eos,relaxed=system=='llguidance'))
                    row.update(can_execute=True,warnings=engine.warnings)
                    for label,value,expected in cases:
                        ordered = order_instance(value,[schema],schema)
                        texts = list(dict.fromkeys(json.dumps(v,separators=(',',':'),ensure_ascii=True) for v in [value,ordered]))
                        outcomes=[]
                        for text in texts:
                            for stop in sorted(eos):
                                ids = tokenizer.encode(text,add_special_tokens=False)+[stop]
                                if system=='xgrammar':
                                    result=xgrammar_replay(engine.compiled,ids,config.vocab_size)
                                else:
                                    # Native llguidance uses canonical EOS; the
                                    # generation adapter maps equivalent publisher stops.
                                    ids[-1]=engine.primary_eos
                                    result=llguidance_replay(engine.info,engine.grammar,ids)
                                outcomes.append(dict(text=text,publisher_eos=stop,**result))
                        row['probes'].append(dict(label=label,oracle_valid=expected,
                                                  accepted=any(r['accepted'] for r in outcomes),outcomes=outcomes))
                except SchemaRejected as error:
                    row['rejection']=str(error)
                row['seconds']=time.monotonic()-started
                name=model.split('/')[-1]+'__'+task['task_id']+'__'+system+'.json'
                (output/name).write_text(json.dumps(row,indent=2)+'\n')
                print(json.dumps(dict(model=model,task=task['task_id'],system=system,can_execute=row['can_execute'],
                                      seconds=round(row['seconds'],2))),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task-ids')
    parser.add_argument('--model-ids')
    args=parser.parse_args()
    run(args.output,set(args.task_ids.split(',')) if args.task_ids else None,
        set(args.model_ids.split(',')) if args.model_ids else None)


if __name__=='__main__':
    main()
