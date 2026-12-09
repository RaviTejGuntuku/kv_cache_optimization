"""CPU-only admission/termination checks using the real pinned Mistral vocabulary."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import torch
from transformers import AutoTokenizer
import xgrammar as xgr

from implementation.completion_certificate import policy_values
from implementation.context_admission import ContextAdmissionError
from implementation.headroom_replay import export_vocabulary, write_immutable
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_template_bundle import load_template_bundle
from implementation.resident_experiment import instruction

MODEL = 'mistralai/Mistral-7B-Instruct-v0.3'
REVISION = 'c170c708c41dac9275d15a8fff4eca08d52bab71'
OVERFLOWS = ['B-kb_899_Normalized','B-kb_831_Normalized','T11','T19',
             'B-kb_97_Normalized','B-kb_95_Normalized','B-kb_1028_Normalized','B-kb_47_Normalized']
TIMEOUT = 'B-kb_859_Normalized'


class AdversarialSelector:
    """Deterministic legal-token selector: resist EOS, prefer bytewise extension.

    This is a concrete adversary, not exhaustive enumeration of model choices.
    It uses production masks; never forces EOS into a nonaccepting state.
    """
    def __init__(self, tokenizer, vocabulary, context=32768):
        self.tokenizer, self.model_id = tokenizer, MODEL
        self.eos = {tokenizer.eos_token_id}
        self.context, self.ids, self.calls, self.cache = context, [], [], None
        self.config = {'do_sample':False}
        self.logits = torch.zeros(len(vocabulary))
        for i, piece in enumerate(vocabulary):
            if len(piece) == 1:
                self.logits[i] = 10
            if bytes(piece) in (b'a', b' ', b'\n', b'1', b'0'):
                self.logits[i] = {b'a':100,b' ':90,b'\n':80,b'1':70,b'0':60}[bytes(piece)]
        for eos in self.eos:self.logits[eos] = -1000

    def generate(self, ids, budget, *, phase, engine):
        if len(ids)+budget >= self.context:
            raise AssertionError('Entire hole does not fit reserved context')
        call = dict(input_ids=list(ids),output_ids=[],finish_reason=None,phase=phase)
        self.calls.append(call)
        for _ in range(budget):
            logits = self.logits.clone()
            engine.mask(logits)
            if not torch.isfinite(logits).any():raise AssertionError('No feasible legal continuation')
            token = int(logits.argmax())
            if token in self.eos and any(torch.isfinite(logits[i]) for i in range(len(logits)) if i not in self.eos):
                raise AssertionError('Adversary selected EOS while extension was permitted')
            engine.accept(token)
            call['output_ids'].append(token)
            if len(ids)+len(call['output_ids']) >= self.context:raise AssertionError('Context exhausted')
            if token in self.eos:
                call['finish_reason']='eos'
                self.ids=list(ids)+call['output_ids'][:-1]
                return call
        raise AssertionError('Hole allowance exhausted without valid termination')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    info=xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=len(tokenizer),stop_token_ids=[tokenizer.eos_token_id])
    bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    tasks=json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']
    policy=policy_values({'max_value_bytes':4096})
    cases=[(t['id'],t['schema'],instruction(t),'timeout' if t['id']==TIMEOUT else 'context_exhaustion')
           for t in tasks if t['id'] in OVERFLOWS+[TIMEOUT]]
    cases.insert(0,('positive-control',{'type':'string','minLength':1,'maxLength':12},'Return a string.','control'))
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        vocab=Path(td)/'vocabulary.json'
        vocab_hash=export_vocabulary(info,tokenizer,{tokenizer.eos_token_id},vocab)
        vocabulary=json.loads(vocab.read_text())['vocabulary']
        write_immutable(args.output/'manifest.json',dict(model=MODEL,revision=REVISION,context_limit=32768,
            completion_policy=policy,template_sha256=bundle.sha256,vocabulary_sha256=vocab_hash,
            vocabulary_size=len(vocabulary),scope='CPU production generation path; no LLM/GPU',
            selector='prefer extension bytes and whitespace; EOS only when all non-EOS tokens blocked',
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        for task_id,schema,prompt,kind in cases:
            print('START',task_id,flush=True);started=time.monotonic()
            session=AdversarialSelector(tokenizer,vocabulary)
            with PreparedSchema.prepare(schema,vocab,tokenizer,len(vocabulary),completion_policy=policy,measure_mass=False) as handle:
                try:
                    result=handle.generate_semantic(session,prompt,task_id=task_id,schema_context='omit',
                        template_bundle=bundle,context_mode='preserve')
                    if not result['schema_valid']:raise AssertionError('Accepted request did not produce schema-valid JSON')
                    row=dict(task_id=task_id,kind=kind,status='valid_termination',output=result['output'],
                        certificate=result['context_certificate'])
                except ContextAdmissionError as error:
                    if session.calls:raise AssertionError('Admission refusal happened after selector started')
                    row=dict(task_id=task_id,kind=kind,status='aot_rejection',certificate=error.certificate)
            row.update(selector_calls=len(session.calls),selected_tokens=sum(len(c['output_ids']) for c in session.calls),
                calls=[dict(input_tokens=len(c['input_ids']),output_ids=c['output_ids'],finish_reason=c['finish_reason']) for c in session.calls],
                seconds=time.monotonic()-started)
            write_immutable(args.output/(task_id+'.json'),row);rows.append(row)
            print('DONE',task_id,row['status'],row['selector_calls'],row['selected_tokens'],flush=True)
    assert len(rows)==10
    assert rows[0]['status']=='valid_termination' and rows[0]['selected_tokens']>0
    write_immutable(args.output/'summary.json',dict(rows=rows,all_rejected_or_terminated=True,
        universal_proof=False,original_gpu_results_modified=False))


if __name__=='__main__':main()
