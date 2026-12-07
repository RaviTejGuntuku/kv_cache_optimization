import json
from pathlib import Path
import unittest

from implementation.prompt_template_bundle import load_template_bundle, default_template_bundle, TemplateBundle
from implementation.semantic_question_prompt import Question, Field, Option, Kind, render_question, build_context
from implementation.semantic_question_lowering import lower_decision, OptionRegistry

BUNDLE = Path('experiments/specs/prompt_optimization_tacc/deterministic_local_v1.json')

class LocalPromptTests(unittest.TestCase):
    def setUp(self):
        self.bundle = load_template_bundle(BUNDLE)

    def render(self, packet):
        return render_question(packet, schema_context='omit', template_bundle=self.bundle)['content']

    def test_context_and_legacy_identity_unchanged(self):
        old = default_template_bundle()
        self.assertEqual(old.sha256, '5d7839d99f8a77970e2170d9f2a9fc8ffe78d097479d1f948343abc9a94b5030')
        self.assertEqual(build_context('task','source',{},template_bundle=old),
                         build_context('task','source',{},template_bundle=self.bundle))
        self.assertEqual(self.bundle, TemplateBundle.from_dict(self.bundle.to_dict()))
        self.assertNotEqual(old.sha256, self.bundle.sha256)

    def test_actual_m364_optional_number_and_mask_unchanged(self):
        tasks=json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
        case=next(t for t in tasks if t['id']=='M-eval-364')
        decision=dict(kind='OPTIONAL_VALUE',path='/collection_gps/accuracy_m',schema_constraints={'type':'number'},committed={})
        lowered=lower_decision(case,decision,OptionRegistry())
        text=self.render(lowered.question)
        self.assertEqual(text.count('value type: number'),1)
        self.assertIn('at least: 0',text)
        self.assertIn('{"missing":true}',text)
        self.assertNotIn('scalar or simple array',text)
        self.assertEqual(lowered.mask_decision,decision)
        self.assertEqual(text,self.render(lowered.question))

    def test_actual_m296_controller_and_stable_indices(self):
        tasks=json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']
        schema=next(t for t in tasks if t['id']=='M-eval-296')['schema']
        opts=[]
        for i,value in zip([7,2,9,1],['brisket','chicken','pulled_pork','ribs']):
            arm={'allOf':[schema,{'type':'object','properties':{'turn_in_category':{'const':value}},'required':['turn_in_category']}]}
            opts.append(Option(str(i),i,{'schema_json':json.dumps(arm)}))
        text=self.render(Question(Kind.CATEGORY,Field(''),tuple(opts)))
        self.assertIn('Select /turn_in_category',text)
        self.assertIn('7: "brisket"',text)
        self.assertNotIn('pit_batch',text)

    def test_conditional_const_is_not_a_label_proof(self):
        opts=tuple(Option(str(i),i,{'schema_json':json.dumps({'if':{'properties':{'x':{'const':v}}}})}) for i,v in enumerate(['a','b']))
        text=self.render(Question(Kind.CATEGORY,Field('/record'),opts))
        self.assertIn('Select /record',text)
        self.assertIn('when',text)

    def test_duplicate_controller_values_do_not_collapse_alternatives(self):
        opts=tuple(Option(str(i),i,{'schema_json':json.dumps({'required':['x'],'properties':{'x':{'const':'a'},'y':{'const':i}}})}) for i in range(2))
        text=self.render(Question(Kind.CATEGORY,Field('/record'),opts))
        self.assertIn('Select /record',text)
        self.assertIn('field "y"',text)

    def test_numeric_conjunction_and_list_constraints_survive(self):
        q=Question(Kind.OPTIONAL_VALUE,Field('/n',restrictions={'schema':{'type':'number','minimum':0},'source_schema':{'type':'number','minimum':2,'maximum':5}}))
        text=self.render(q)
        for s in ['at least: 2','at most: 5']: self.assertIn(s,text)
        self.assertNotIn('at least: 0', text)
        q=Question(Kind.OPTIONAL_VALUE,Field('/xs',restrictions={'schema':{'type':'array','maxItems':16},'source_schema':{'type':'array','items':{'type':'string'},'uniqueItems':True}}))
        text=self.render(q)
        self.assertIn('Extract all /xs',text)
        self.assertIn('distinct',text)
        self.assertIn('value type: string',text)

    def test_count_and_presence_have_distinct_stems(self):
        q=Question(Kind.VALUE,Field('',restrictions={'schema':{'type':'integer','minimum':0,'maximum':16}}),native_kind='COUNT')
        self.assertIn('How many records belong in /',self.render(q))
        q=Question(Kind.CATEGORY,Field('/x'),(Option('omit',0,'omit'),Option('include',1,'include')),native_kind='PRESENCE')
        self.assertTrue(self.render(q).startswith('Does the source supply /x?'))

    def test_generation_uses_new_prompt_and_still_blocks_invalid_answer(self):
        import tempfile
        from implementation.prepared_schema import PreparedSchema
        from implementation.tests.test_semantic_question_generation import ScriptedAnswers
        from implementation.tests.test_sequential_holes import Tokenizer
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'vocab.json'
            path.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tokenizer=Tokenizer()
            with PreparedSchema.prepare({'type':'string','pattern':'^[AB]$'},path,tokenizer,257,
                                        completion_policy={'max_value_bytes':64},measure_mass=False) as handle:
                result=handle.generate_semantic(ScriptedAnswers(tokenizer,['"A"']), 'Extract A.', template_bundle=self.bundle)
                self.assertTrue(result['schema_valid'])
                self.assertTrue(result['trace'][0]['question'].startswith('Extract /'))
                with self.assertRaisesRegex(AssertionError,'blocked'):
                    handle.generate_semantic(ScriptedAnswers(tokenizer,['"Z"']), 'Extract Z.', template_bundle=self.bundle)

    def test_isolated_v2_variants_preserve_context_and_target_one_change(self):
        from dataclasses import replace
        from implementation.semantic_question_prompt import build_context
        scalar=Question(Kind.VALUE,Field('/id',restrictions={'schema':{'type':'string'}}))
        presence=Question(Kind.CATEGORY,Field('/habitat',restrictions={'schema':{'type':'object','properties':{'substrate_type':{},'canopy_cover_pct':{}}}}),
                          (Option('omit',0,'omit'),Option('include',1,'include')),native_kind='PRESENCE')
        record=Question(Kind.VALUE,Field('/row',restrictions={'schema':{'type':'object','properties':{'z':{'type':'string'},'a':{'type':'number'}}}}))
        for name in ['scalar','presence','order','combined']:
            bundle=replace(self.bundle,renderer='deterministic-local-v2-'+name)
            self.assertEqual(build_context('task','source',{},template_bundle=bundle),build_context('task','source',{},template_bundle=self.bundle))
            render=lambda q:render_question(q,template_bundle=bundle)['content']
            self.assertEqual('not the field name or a key-value object' in render(scalar),name in ['scalar','combined'])
            self.assertEqual('Fields: substrate_type, canopy_cover_pct.' in render(presence),name in ['presence','combined'])
            text=render(record)
            self.assertEqual(text.index('- "a"')<text.index('- "z"'),name in ['order','combined'])

if __name__=='__main__': unittest.main()
