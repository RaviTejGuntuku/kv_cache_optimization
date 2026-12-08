"""Native compiler/constructor/mask integration: unique records use scalar holes."""
import json
from pathlib import Path
import tempfile
import unittest
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.tests.test_sequential_holes import Tokenizer
from implementation.prompt_template_bundle import load_template_bundle

class FieldwiseUniqueTests(unittest.TestCase):
    def run_case(self, schema, answers, expected):
        with tempfile.TemporaryDirectory() as tmp:
            vocab=Path(tmp)/'vocab.json';vocab.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tok=Tokenizer()
            with PreparedSchema.prepare(schema,vocab,tok,257,completion_policy={'max_value_bytes':128,'max_items':3},measure_mass=False) as handle:
                r=handle.generate_semantic(ScriptedAnswers(tok,answers),'Extract the supplied records.',template_bundle=load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json'))
        self.assertTrue(r['schema_valid'],r)
        self.assertEqual(r['result']['value'],expected)
        self.assertTrue(all(t['decision']['kind']!='VALUE' or t['decision']['path'] not in ['/0','/1'] for t in r['trace']))
        return r

    def test_scalar_fields_and_duplicate_exclusion(self):
        schema={'type':'array','uniqueItems':True,'minItems':2,'maxItems':2,'items':{'type':'object','additionalProperties':False,'properties':{'id':{'type':'string','pattern':'^[AB]$'}},'required':['id']}}
        self.run_case(schema,['"A"','"B"'],[{'id':'A'},{'id':'B'}])
        with self.assertRaisesRegex(AssertionError,'blocked'):
            self.run_case(schema,['"A"','"A"'],[])

    def test_optional_field_inclusion_and_nested_fields(self):
        schema={'type':'array','uniqueItems':True,'minItems':1,'maxItems':1,'items':{'type':'object','additionalProperties':False,'properties':{'z':{'type':'string','pattern':'^[AB]$'},'a':{'type':'object','additionalProperties':False,'properties':{'n':{'type':'integer','minimum':1,'maximum':2}},'required':['n']}},'required':['z']}}
        r=self.run_case(schema,['1','1','"A"'],[{'a':{'n':1},'z':'A'}])
        self.assertIn('/0/a/n',[t['decision']['path'] for t in r['trace']])
        self.run_case(schema,['0','"A"'],[{'z':'A'}])

    def test_uniqueness_and_contains_share_scalar_frontier(self):
        schema={'type':'array','uniqueItems':True,'minItems':2,'maxItems':2,'contains':{'type':'object','properties':{'id':{'const':'B'}},'required':['id']},'minContains':1,'maxContains':1,
                'items':{'type':'object','additionalProperties':False,'properties':{'id':{'type':'string','pattern':'^[AB]$'}},'required':['id']}}
        self.run_case(schema,['"A"','"B"'],[{'id':'A'},{'id':'B'}])

    def test_tokens_cannot_escape_into_other_fields(self):
        schema={'type':'array','uniqueItems':True,'minItems':1,'maxItems':1,'items':{'type':'object','additionalProperties':False,'properties':{'id':{'type':'string','pattern':'^[AB]$'}},'required':['id']}}
        with self.assertRaisesRegex(AssertionError,'blocked'):
            self.run_case(schema,['{}'],[])

    def test_resists_completion_on_actual_t09(self):
        import torch
        class Resistant(ScriptedAnswers):
            def generate(self,ids,budget,*,phase,engine):
                call=dict(input_ids=list(ids),output_ids=[],finish_reason=None,phase=phase);self.calls.append(call)
                for _ in range(budget):
                    logits=torch.zeros(257);engine.mask(logits)
                    legal=torch.where(torch.isfinite(logits))[0].tolist()
                    extending=[t for t in legal if t not in self.eos]
                    token=extending[-1] if extending else next(t for t in legal if t in self.eos)
                    engine.accept(token);call['output_ids'].append(token)
                    if token in self.eos:call['finish_reason']='eos';break
                self.ids=list(ids)+call['output_ids'][:-1]
                if call['finish_reason']!='eos':raise AssertionError('Adversary exhausted hole budget')
                return call
        tasks=json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
        schema=next(t['schema'] for t in tasks if t['id']=='T09')
        with tempfile.TemporaryDirectory() as tmp:
            vocab=Path(tmp)/'vocab.json';vocab.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tok=Tokenizer()
            with PreparedSchema.prepare(schema,vocab,tok,257,completion_policy={'max_value_bytes':128,'max_items':3},measure_mass=False) as handle:
                r=handle.generate_semantic(Resistant(tok,[]),'Extract the supplied records.')
        self.assertTrue(r['schema_valid'],r)
        decisions=[t['decision'] for t in r['trace'] if t['decision']['path'].startswith('/cut_units/')]
        self.assertTrue(decisions)
        self.assertFalse(any(d['kind']=='VALUE' and d['path'].count('/')==2 for d in decisions))

    def test_same_identifier_distinct_optional_fields_and_nested_array(self):
        schema={'type':'array','minItems':2,'maxItems':2,'uniqueItems':True,'items':{'type':'object','additionalProperties':False,
            'properties':{'id':{'const':'same'},'flag':{'type':'boolean'}},'required':['id']}}
        self.run_case(schema,['0','"same"','true','"same"'],[{'id':'same'},{'flag':True,'id':'same'}])
        nested={'type':'array','minItems':1,'maxItems':1,'uniqueItems':True,'items':{'type':'object','additionalProperties':False,
            'properties':{'xs':{'type':'array','minItems':1,'maxItems':2,'items':{'type':'boolean'}}},'required':['xs']}}
        with self.assertRaisesRegex(ValueError,'Unique item domains containing arrays'):
            self.run_case(nested,['true','0'],[{'xs':[True]}])
