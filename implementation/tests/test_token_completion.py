"""Token policy must distinguish vocabularies and reserve valid EOS completion."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from implementation.context_admission import ByteChatTokenizer, ContextAdmissionError
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_literal_choice_prompt import BUNDLE
from experiments.analysis.schemamason_adversarial_termination import AdversarialSelector


class TokenCompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)

    def profile(self, extra=()):
        vocabulary=[bytes([i]) for i in range(256)]+[b'']+list(extra)
        tok=ByteChatTokenizer();tok.eos_token_id=256
        tok.decode=lambda ids,**kwargs:b''.join(vocabulary[i] for i in ids).decode('utf-8')
        path=Path(self.tmp.name)/f'vocab-{len(extra)}.json'
        path.write_text(json.dumps(dict(vocabulary=[list(v) for v in vocabulary],eos_id=256)))
        return tok,vocabulary,path

    def prepare(self,schema,tokens,extra=(),headroom=0):
        tok,vocab,path=self.profile(extra)
        h=PreparedSchema.prepare(schema,path,tok,len(vocab),max_hole_tokens=tokens,
            context_headroom_tokens=headroom,measure_mass=False)
        self.addCleanup(h.close)
        return h,tok,vocab,path

    def generate(self,h,tok,vocab):
        session=AdversarialSelector(tok,[list(v) for v in vocab],1000000);session.model_id=''
        for i in range(257,len(vocab)):session.logits[i]=1000
        result=h.generate_semantic(session,'Extract the source value.',template_bundle=BUNDLE)
        self.assertTrue(result['schema_valid'])
        cap=h.manifest['token_completion']['max_hole_tokens']
        for call in session.calls:
            self.assertEqual(call['output_ids'][-1],256)
            self.assertLessEqual(len(call['output_ids']),cap)
        self.assertEqual(result['context_certificate']['hole_budget_unit'],'tokens')
        return result,session

    def test_same_wire_fits_one_tokenizer_but_not_another(self):
        schema=dict(type='string',pattern='^(abcdefghij|klmnopqrst)$')
        with self.assertRaises(ValueError):self.prepare(schema,2)
        h,t,v,_=self.prepare(schema,2,[b'"abcdefghij"'])
        result,session=self.generate(h,t,v)
        self.assertEqual(result['output'],'"abcdefghij"')
        self.assertEqual(len(session.calls[0]['output_ids']),2)

    def test_per_hole_limits_are_certified_enforced_and_persisted(self):
        tok,vocab,path=self.profile()
        schema=dict(type='object',properties={k:dict(type='string') for k in ('short','long')},
                    required=['short','long'],additionalProperties=False)
        limits={'/short':5,'/long':9}
        with PreparedSchema.prepare(schema,path,tok,len(vocab),max_hole_tokens=12,
                hole_token_limits=limits,measure_mass=False) as h:
            result,session=self.generate(h,tok,vocab)
            self.assertEqual([len(c['output_ids']) for c in session.calls],[5,9])
            self.assertEqual({r['path']:r['answer_tokens'] for r in result['context_certificate']['per_hole_bounds']},limits)
            stored=Path(self.tmp.name)/'per-hole.json';h.save(stored)
        with PreparedSchema.load(stored,path,tok,len(vocab)) as h:
            self.assertEqual(h.manifest['token_completion']['hole_token_limits'],limits)
            self.generate(h,tok,vocab)

    def test_static_alias_limits_use_minimum_for_proof_and_maximum_for_reservation(self):
        from implementation.token_completion import hole_token_limit
        policy={'max_hole_tokens':64,'hole_token_limits':{'/0/x':5,'/1/x':9}}
        args=dict(path_is_static=False,static_paths=('/0/x','/1/x'))
        self.assertEqual(hole_token_limit(policy,'/*/x',**args),9)
        self.assertEqual(hole_token_limit(policy,'/*/x',proof=True,**args),5)
        args['static_paths']=('/0/x','/2/x')
        self.assertEqual(hole_token_limit(policy,'/*/x',**args),64)

    def test_array_indices_enforce_distinct_token_budgets(self):
        tok,vocab,path=self.profile()
        item=dict(type='object',properties={'x':dict(type='string')},required=['x'],additionalProperties=False)
        schema=dict(type='array',items=item,minItems=2,maxItems=2)
        with PreparedSchema.prepare(schema,path,tok,len(vocab),max_hole_tokens=64,
                hole_token_limits={'/0/x':5,'/1/x':9},measure_mass=False) as h:
            result,session=self.generate(h,tok,vocab)
            self.assertEqual([len(c['output_ids']) for c in session.calls],[5,9])
            self.assertEqual(result['context_certificate']['per_hole_bounds'][0]['answer_tokens'],9)

    def test_impossible_per_hole_budget_rejects_at_preparation(self):
        tok,vocab,path=self.profile()
        schema=dict(type='object',properties={'long':dict(type='string',pattern='^abcdefghij$')},
                    required=['long'],additionalProperties=False)
        with self.assertRaises(ValueError):
            PreparedSchema.prepare(schema,path,tok,len(vocab),max_hole_tokens=20,
                                   hole_token_limits={'/long':3},measure_mass=False)

    def test_optional_frontier_whitespace_respects_smaller_path_budget(self):
        tok,vocab,path=self.profile()
        schema=dict(type='object',properties={'value':dict(type='string')},additionalProperties=False)
        with PreparedSchema.prepare(schema,path,tok,len(vocab),max_hole_tokens=64,
                hole_token_limits={'/value':20},measure_mass=False) as h:
            result,session=self.generate(h,tok,vocab)
            self.assertEqual(len(session.calls),1)
            self.assertEqual(len(session.calls[0]['output_ids']),20)
            self.assertEqual(result['trace'][0]['hole_token_allowance'],20)

    def test_scalar_completion_uses_multiple_merged_token_edges(self):
        h,t,v,_=self.prepare(dict(type='string',pattern='^abcdefghij$'),3,[b'"abcde',b'fghij"'])
        result,session=self.generate(h,t,v)
        self.assertEqual(result['output'],'"abcdefghij"')
        self.assertEqual(len(session.calls[0]['output_ids']),3)

    def test_scalar_adversary_can_emit_more_bytes_than_token_limit(self):
        h,t,v,_=self.prepare(dict(type='string'),5,[b'a'*20])
        result,session=self.generate(h,t,v)
        self.assertGreater(len(result['output'].encode()),5)
        self.assertEqual(len(session.calls[0]['output_ids']),5)

    def test_local_collection_uses_token_feasibility_and_eos(self):
        schema=dict(type='array',items=dict(type='string',pattern='^abcdefghij$'),minItems=1,maxItems=1)
        h,t,v,_=self.prepare(schema,2,[b'["abcdefghij"]'])
        result,session=self.generate(h,t,v)
        self.assertEqual(result['output'],'["abcdefghij"]')
        self.assertEqual(len(session.calls[0]['output_ids']),2)

    def test_local_extension_stops_within_token_cap(self):
        schema=dict(type='array',items=dict(type='string'),minItems=1,maxItems=2)
        h,t,v,_=self.prepare(schema,9,[b'a'*20])
        result,session=self.generate(h,t,v)
        self.assertEqual(len(session.calls[0]['output_ids']),9)
        self.assertEqual(result['context_certificate']['prompt_accounting'],'pretokenized-framed-prompts')

    def test_headroom_boundary_rejects_before_any_model_call(self):
        h,t,v,_=self.prepare(dict(type='string'),5,headroom=7)
        cert=h.preflight_context('Extract the source value.',context_limit=1000000,mode='preserve',template_bundle=BUNDLE)
        limit=cert['required_context_tokens']+7
        session=AdversarialSelector(t,[list(x) for x in v],limit);session.model_id=''
        with patch('implementation.semantic_question_generation.RuntimeSession') as runtime:
            with self.assertRaises(ContextAdmissionError):h.generate_semantic(session,'Extract the source value.',template_bundle=BUNDLE)
            runtime.assert_not_called()
        self.assertFalse(session.calls)

    def test_persisted_policy_and_no_unguarded_execution(self):
        h,t,v,path=self.prepare(dict(type='string'),5,[b'a'*20])
        stored=Path(self.tmp.name)/'prepared.json';h.save(stored)
        loaded=PreparedSchema.load(stored,path,t,len(v));self.addCleanup(loaded.close)
        self.assertEqual(h.manifest['token_completion'],loaded.manifest['token_completion'])
        self.generate(loaded,t,v)
        with self.assertRaises(ValueError):loaded.generate(AdversarialSelector(t,[list(x) for x in v]),'Extract.')
        with self.assertRaises(ValueError):loaded.generate_stream(None,'Extract.')
        with self.assertRaises(ValueError):loaded.preflight_context('Extract.',context_limit=10000)

    def test_longest_sequence_reserves_prior_answers_and_next_hole(self):
        schema=dict(type='object',properties={k:dict(type='string') for k in ('first','second')},
                    required=['first','second'],additionalProperties=False)
        h,t,v,_=self.prepare(schema,5,headroom=8)
        result,session=self.generate(h,t,v)
        cert=result['context_certificate']
        self.assertEqual(len(session.calls),2)
        self.assertEqual(cert['maximum_holes'],2)
        self.assertGreater(len(session.calls[1]['input_ids']),len(session.calls[0]['input_ids']))
        for call in session.calls:
            self.assertLessEqual(len(call['input_ids'])+5,cert['required_context_tokens'])
        # One token above the strict boundary admits the full same request.
        boundary=cert['required_context_tokens']+8
        self.assertEqual(h.preflight_context('Extract the source value.',context_limit=boundary+1,
            mode='preserve',template_bundle=BUNDLE)['status'],'admitted')

    def test_token_policy_rejects_independent_byte_budget(self):
        t,v,path=self.profile()
        with self.assertRaisesRegex(ValueError,'independent'):
            PreparedSchema.prepare(dict(type='string'),path,t,len(v),max_hole_tokens=5,
                                   completion_policy={'max_value_bytes':4})


if __name__=='__main__':unittest.main()
