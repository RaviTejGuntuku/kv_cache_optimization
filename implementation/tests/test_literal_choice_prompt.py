import json
from pathlib import Path
import tempfile
import unittest
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_template_bundle import load_template_bundle
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.tests.test_sequential_holes import Tokenizer
from implementation.semantic_question_prompt import Question, Field, Kind, render_question

BUNDLE = load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')

class LiteralChoiceTests(unittest.TestCase):
    def generate(self, schema, answers, expected):
        with tempfile.TemporaryDirectory() as tmp:
            vocab=Path(tmp)/'vocab.json'
            vocab.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tok=Tokenizer()
            with PreparedSchema.prepare(schema,vocab,tok,257,completion_policy={'max_value_bytes':128},measure_mass=False) as handle:
                result=handle.generate_semantic(ScriptedAnswers(tok,answers),'Extract the supplied facts.',template_bundle=BUNDLE)
        self.assertTrue(result['schema_valid'])
        self.assertEqual(result['result']['value'],expected)
        return result

    def test_literal_enum_unicode_and_shared_prefix(self):
        r=self.generate({'enum':['a','ab','é']},['"ab"'],'ab')
        self.assertEqual(r['trace'][0]['mask_metrics']['mask_kind'],'semantic_literal_choices')
        self.assertNotIn('0:',r['trace'][0]['question'])
        self.generate({'enum':['a','ab','é']},['"é"'],'é')
        with self.assertRaisesRegex(AssertionError,'blocked'):
            self.generate({'enum':['a','ab']},['"z"'],'z')

    def test_conditional_choice_preserves_runtime_branch(self):
        schema={'type':'object','additionalProperties':False,'properties':{'kind':{'enum':['x','y']},'n':{'type':'integer'}},'required':['kind'],
                'if':{'properties':{'kind':{'const':'x'}},'required':['kind']},'then':{'required':['n']}}
        r=self.generate(schema,['"x"','3'],{'kind':'x','n':3})
        self.assertEqual(r['trace'][0]['wire'],'"x"')
        self.assertIn('semantic_literal_choices',[t['mask_metrics']['mask_kind'] for t in r['trace']])

    def test_global_inventory_does_not_allow_other_fields_values(self):
        schema={'type':'object','additionalProperties':False,'properties':{'a':{'enum':['x','y']},'b':{'enum':['red','blue']}},'required':['a','b']}
        self.generate(schema,['"x"','"red"'],{'a':'x','b':'red'})
        with self.assertRaisesRegex(AssertionError,'blocked'):
            self.generate(schema,['"red"'],{})

    def test_minimum_length_rule_is_schema_derived(self):
        q=Question(Kind.VALUE,Field('/arbitrary',restrictions={'schema':{'type':'string','minLength':17}}))
        text=render_question(q,template_bundle=BUNDLE)['content']
        self.assertIn('at least 17 characters',text)
        self.assertIn('Do not invent details or add filler',text)
        self.assertNotIn('C12',text)
        self.assertEqual(text,render_question(q,template_bundle=BUNDLE)['content'])
