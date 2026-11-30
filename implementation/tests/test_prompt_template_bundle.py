import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from implementation.prompt_template_bundle import TemplateBundle, validate_candidate, load_template_bundle
from implementation.semantic_question_prompt import Kind, Field, Option, Question, build_context, render_question, PROTOCOL


class TemplateBundleTests(unittest.TestCase):
    def test_roundtrip_hash_order_and_immutable_snapshot(self):
        candidate={'value':'Extract the supported value.','initial_instruction':'Read the source carefully.'}
        bundle=TemplateBundle.from_candidate(candidate)
        candidate['value']='changed'
        self.assertEqual(bundle.instruction('value','fallback'),'Extract the supported value.')
        self.assertEqual(bundle.sha256,TemplateBundle.from_dict(bundle.to_dict()).sha256)
        with self.assertRaises(FrozenInstanceError):bundle.initial_instruction='changed'
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bundle.json';path.write_text(json.dumps(bundle.to_dict()))
            self.assertEqual(load_template_bundle(path),bundle)
            path.write_text('{"version":"a","version":"b"}')
            with self.assertRaisesRegex(ValueError,'DUPLICATE_TEMPLATE_KEY'):load_template_bundle(path)

    def test_prompt_guard_and_unknown_components(self):
        for candidate in ({'task_id':'answer'}, {'value':{'template':'x'}}, {'value':'x'*2049},
                          {kind.value:'x'*2048 for kind in Kind}):
            with self.assertRaises(ValueError):validate_candidate(candidate)
        with self.assertRaises(ValueError):TemplateBundle.from_dict({'version':'unknown'})

    def test_default_context_and_source_unchanged(self):
        task='Extract exactly {source}; no interpolation.';source='Original SOURCE 0 false null'
        schema={'type':'string'}
        for mode in ('include','omit'):
            baseline=build_context(task,source,schema,schema_context=mode)
            empty=build_context(task,source,schema,schema_context=mode,template_bundle=TemplateBundle())
            self.assertEqual(baseline,empty)
            audit={};bundle=TemplateBundle.from_candidate({'initial_instruction':'Use source evidence.'})
            augmented=build_context(task,source,schema,schema_context=mode,template_bundle=bundle,context_metadata=audit)
            self.assertEqual(augmented[1],baseline[1])
            self.assertTrue(augmented[0]['content'].endswith(baseline[0]['content']))
            self.assertEqual(audit['template_bundle_sha256'],bundle.sha256)

    def test_real_generation_records_bundle_without_weakening_mask(self):
        from implementation.prepared_schema import PreparedSchema
        from implementation.tests.test_semantic_question_generation import ScriptedAnswers
        from implementation.tests.test_sequential_holes import Tokenizer
        schema={'type':'string','pattern':'^[AB]$'}
        bundle=TemplateBundle.from_candidate({'value':'Read the requested letter carefully.',
                                             'initial_instruction':'Prefer explicit source evidence.'})
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'vocabulary.json'
            path.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tokenizer=Tokenizer()
            with PreparedSchema.prepare(schema,path,tokenizer,257,
                    completion_policy={'max_value_bytes':64},measure_mass=False) as handle:
                result=handle.generate_semantic(ScriptedAnswers(tokenizer,['"A"']),
                    'Source requested A',template_bundle=bundle)
                self.assertTrue(result['schema_valid'])
                self.assertEqual(result['context_metadata']['template_bundle_sha256'],bundle.sha256)
                self.assertEqual(result['trace'][0]['context_metadata']['template_bundle_sha256'],bundle.sha256)
                self.assertTrue(result['trace'][0]['question'].startswith('Read the requested letter carefully.'))
                self.assertIn('Source requested A',result['messages'][1]['content'])
                with self.assertRaisesRegex(AssertionError,'blocked'):
                    handle.generate_semantic(ScriptedAnswers(tokenizer,['"Z"']),
                        'Source requested A',template_bundle=bundle)

    def test_every_kind_preserves_metadata_options_and_answer_contract(self):
        bundle=TemplateBundle.from_candidate({kind.value:'Generic instruction {literal}, not a placeholder.' for kind in Kind})
        for kind in Kind:
            packet=Question(kind,Field('/source_field','Source meaning',{'schema':{'type':'string'}}),
                options=(Option('stable-A',4,'A'),Option('stable-B',9,'B')) if kind==Kind.CATEGORY else (),
                group_fields=(Field('/first'),Field('/second',optional=True)) if kind==Kind.GROUP else ())
            for mode in ('include','omit'):
                original=render_question(packet,schema_context=mode)['content']
                rendered=render_question(packet,schema_context=mode,template_bundle=bundle)['content']
                self.assertEqual(rendered.split('\n',1)[1],original.split('\n',1)[1])
                self.assertEqual(rendered,render_question(packet,schema_context=mode,template_bundle=bundle)['content'])
                self.assertIn('/source_field',rendered)
                if kind==Kind.CATEGORY:
                    self.assertIn('4',rendered);self.assertIn('9',rendered)
                self.assertTrue(rendered.startswith('Generic instruction {literal}'))


if __name__=='__main__':unittest.main()
