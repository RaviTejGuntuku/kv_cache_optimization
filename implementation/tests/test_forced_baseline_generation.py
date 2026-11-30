"""Native matchers + CPU Session execution: forced KV input, sampling, limits."""
import unittest
import json
from types import SimpleNamespace, MethodType
import torch
import xgrammar as xgr
import llguidance
from benchmarking.grammar_headroom.structured_generation_session import (
    Session, XGrammarEngine, LLGuidanceEngine, StopRequest)
from implementation.resident_experiment import MeasuredMask
from implementation.forced_baseline_generation import generate_forced_baseline
from implementation.tests.test_forced_tokens import ByteTokenizer


class Tokenizer(ByteTokenizer):
    def encode(self,text,add_special_tokens=False):return self(text)
    def decode(self,ids,skip_special_tokens=False):
        return b''.join(self.tokens[i] for i in ids if not(skip_special_tokens and i==256)).decode('utf-8',errors='replace')


class CPUSession(Session):
    """Execute the real Session.prefix logic; substitute only the model forward."""
    def __init__(self,tokenizer,context=10000):
        self.tokenizer=tokenizer;self.ids=[];self.calls=[];self.cache=None;self.logits=None
        self.eos={256};self.context=context;self.deadline=float('inf');self.instrument=True
        self.config={'do_sample':False};self.progress=lambda *a,**k:None
        self.counters={'prefill_input_tokens':0,'decode_input_tokens':0,'model_forward_calls':0}
        self.component_times={'mask_host_seconds':0.,'accept_host_seconds':0.}
        self.forward_batches=[];self.snapshots=[];self.checkpoint=self.snapshots.append

    def forward(self,ids,kind='decode'):
        self.check(len(self.ids)+len(ids))
        self.forward_batches.append((list(ids),kind))
        self.ids.extend(ids)
        self.counters[kind+'_input_tokens']+=len(ids);self.counters['model_forward_calls']+=1
        self.logits=torch.zeros(len(self.tokenizer.tokens))
        self.logits[ord('x')]=10;self.logits[256]=20

    def sync(self):pass


class SampleOnlyMeasuredMask(MeasuredMask):
    def accept(self,token):
        # Forced accept must never label the last sampled step with another token.
        assert len(self.steps)>getattr(self,'accepted_samples',0)
        self.accepted_samples=getattr(self,'accepted_samples',0)+1
        super().accept(token)


class ForcedBaselineGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer=Tokenizer()
        self.info=xgr.TokenizerInfo(self.tokenizer.tokens,stop_token_ids=[256])
        self.compiler=xgr.GrammarCompiler(self.info,max_threads=1)
        self.llinfo=llguidance.LLTokenizer(llguidance.TokenizerWrapper(self.tokenizer))

    def engine(self,system,regex):
        if system=='xgrammar_ordered':
            engine=XGrammarEngine.__new__(XGrammarEngine)
            engine.matcher=xgr.GrammarMatcher(self.compiler.compile_regex(regex))
            engine.bits=xgr.allocate_token_bitmask(1,len(self.tokenizer.tokens))
        else:
            engine=LLGuidanceEngine.__new__(LLGuidanceEngine)
            engine.info=self.llinfo;engine.eos={256};engine.primary_eos=256
            engine.matcher=llguidance.LLMatcher(self.llinfo,llguidance.LLMatcher.grammar_from_regex(regex))
        return SampleOnlyMeasuredMask(engine,{256},0.)

    def run_case(self,system,regex,**kwargs):
        session=CPUSession(self.tokenizer);engine=self.engine(system,regex)
        call=generate_forced_baseline(session,[42],engine=engine,system=system,
            token_bytes=self.tokenizer.tokens,**kwargs)
        return session,engine,call

    def test_choice_and_forced_chunks_enter_same_kv(self):
        for system in ('xgrammar_ordered','llguidance'):
            with self.subTest(system=system):
                session,engine,call=self.run_case(system,'abc[xy]end')
                self.assertEqual(call['text'],'abcxend<eos>')
                self.assertEqual(call['sampled_ids'],[120,256])
                self.assertEqual(call['inserted_tokens'],2)
                self.assertEqual(len(engine.steps),2)
                self.assertEqual(session.ids,[42,257,120,258])
                self.assertEqual(session.forward_batches,[([42],'prefill'),([257],'prefill'),([120],'decode'),([258],'prefill')])
                self.assertEqual(call['finish_reason'],'eos')
                self.assertEqual(session.snapshots[-1]['checkpoint_kind'],'end')

    def test_real_session_forward_receives_same_cache(self):
        class CPUModel:
            device=torch.device('cpu')
            def __init__(self):self.cache=SimpleNamespace(ids=[]);self.inputs=[]
            def __call__(self,input_ids,past_key_values,**kwargs):
                if self.inputs:
                    assert past_key_values is self.cache
                else:
                    assert past_key_values is None
                ids=input_ids[0].tolist();self.inputs.append(ids);self.cache.ids.extend(ids)
                logits=torch.zeros((1,1,259));logits[0,0,120]=10;logits[0,0,256]=20
                return SimpleNamespace(past_key_values=self.cache,logits=logits)
        for system in ('xgrammar_ordered','llguidance'):
            session=CPUSession(self.tokenizer);session.model=CPUModel()
            session.forward=MethodType(Session.forward,session)
            engine=self.engine(system,'abc[xy]end')
            call=generate_forced_baseline(session,[42],engine=engine,system=system,
                token_bytes=self.tokenizer.tokens)
            self.assertEqual(session.model.inputs,[[42],[257],[120],[258]])
            self.assertEqual(session.cache.ids,session.ids)
            self.assertEqual(session.counters['model_forward_calls'],4)
            self.assertEqual(call['sampled_ids'],[120,256])

    def test_literal_requires_only_sampled_eos(self):
        for system in ('xgrammar_ordered','llguidance'):
            session,engine,call=self.run_case(system,'abcend')
            self.assertEqual(call['sampled_ids'],[256])
            self.assertEqual(call['inserted_tokens'],2)
            self.assertEqual(session.forward_batches[-1],([257,258],'prefill'))
            self.assertEqual(len(engine.steps),1)

    def test_actual_json_schema_and_ordered_compilation(self):
        schema={'type':'object','properties':{'id':{'const':3}},
                'required':['id'],'additionalProperties':False}
        class JsonSession(CPUSession):
            def forward(self,ids,kind='decode'):
                super().forward(ids,kind)
                output=b''.join(self.tokenizer.tokens[t] for t in self.ids[1:])
                target=b'{"id":3}'
                assert target.startswith(output),output
                self.logits.zero_()
                self.logits[target[len(output)] if len(output)<len(target) else 256]=20
        for system in ('xgrammar_ordered','llguidance'):
            session=JsonSession(self.tokenizer);engine=self.engine(system,'abc')
            if system=='xgrammar_ordered':
                engine.engine.matcher=xgr.GrammarMatcher(self.compiler.compile_json_schema(
                    schema,any_order=False,strict_mode=False))
            else:
                engine.engine.matcher=llguidance.LLMatcher(self.llinfo,
                    llguidance.LLMatcher.grammar_from_json_schema(json.dumps(schema)))
            call=generate_forced_baseline(session,[42],engine=engine,system=system,
                token_bytes=self.tokenizer.tokens)
            self.assertEqual(call['text'],'{"id":3}<eos>')
            self.assertGreater(call['inserted_tokens'],0)
            self.assertEqual(len(engine.steps),call['sampled_tokens'])

    def test_budget_counts_forced_tokens(self):
        for system in ('xgrammar_ordered','llguidance'):
            session,engine,call=self.run_case(system,'abcend',budget=1)
            self.assertEqual(call['output_ids'],[257])
            self.assertEqual(call['finish_reason'],'token_limit')
            self.assertEqual(len(engine.steps),0)

    def test_unicode_forward_exact_bytes(self):
        for system in ('xgrammar_ordered','llguidance'):
            session,engine,call=self.run_case(system,'é[xy]')
            self.assertEqual(call['text'],'éx<eos>')
            self.assertEqual(session.ids,[42,195,169,120])

    def test_failure_preserves_partial_trace_and_checkpoint(self):
        for system in ('xgrammar_ordered','llguidance'):
            session=CPUSession(self.tokenizer,context=2)
            engine=self.engine(system,'abc[xy]end')
            with self.assertRaises(StopRequest):
                generate_forced_baseline(session,[42],engine=engine,system=system,token_bytes=self.tokenizer.tokens)
            call=session.calls[-1]
            self.assertEqual(call['output_ids'],[257])
            self.assertEqual(call['finish_reason'],'context_limit')
            self.assertEqual(session.snapshots[-1]['output_ids'],[257])

    def test_fresh_session_required(self):
        session=CPUSession(self.tokenizer);session.ids=[42]
        with self.assertRaisesRegex(ValueError,'FRESH_SESSION'):
            generate_forced_baseline(session,[42],engine=self.engine('xgrammar_ordered','abc'),
                system='xgrammar_ordered',token_bytes=self.tokenizer.tokens)

    def test_llguidance_vocabulary_mismatch_cannot_commit(self):
        session=CPUSession(self.tokenizer);engine=self.engine('llguidance','abc')
        vocabulary=list(self.tokenizer.tokens);vocabulary[257]=b'wrong'
        with self.assertRaisesRegex(ValueError,'VOCABULARY_MISMATCH'):
            generate_forced_baseline(session,[42],engine=engine,system='llguidance',token_bytes=vocabulary)
        self.assertEqual(session.calls[-1]['output_ids'],[])
        self.assertEqual(engine.engine.matcher.compute_ff_tokens(),[257])


if __name__=='__main__':unittest.main()
