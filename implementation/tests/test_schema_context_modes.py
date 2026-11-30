import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from implementation.semantic_question_prompt import build_context, PROTOCOL
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.tests.test_sequential_holes import Tokenizer


class SchemaContextTests(unittest.TestCase):
    def test_include_default_is_identical(self):
        schema={'type':'string','description':'Unicode café'}
        for task in ('Extract a value.', 'Schema: '+json.dumps(schema,indent=2)):
            self.assertEqual(build_context(task,'source',schema),
                             build_context(task,'source',schema,schema_context='include'))
            self.assertEqual(build_context(task,'source',schema)[0]['content'],PROTOCOL)

    def test_omit_exact_embedded_objects_preserves_other_text(self):
        schema={'type':'object','properties':{'café':{'type':'string'}}}
        for indent in (None,2,4):
            wire=json.dumps(schema,indent=indent,ensure_ascii=False)
            task='Please output JSON. Schema: '+wire+'\nPreserve this instruction.'
            other='{"type":"number"}'
            audit={}
            messages=build_context(task, 'other '+other, schema, schema_context='omit',context_metadata=audit)
            data=json.loads(messages[1]['content'])['request_data']
            self.assertEqual(data,{'task':'Please output JSON. Schema: \nPreserve this instruction.', 'source':'other '+other})
            self.assertNotIn('and schema as data',messages[0]['content'])
            span=audit['removed_schema_spans'][0]
            self.assertEqual(task[span['start']:span['end']],wire)
            self.assertEqual(span['sha256'],hashlib.sha256(wire.encode()).hexdigest())
            self.assertNotIn('sha256',messages[1]['content'])

    def test_omit_multiple_reordered_and_bool_number_not_equal(self):
        schema={'type':'object','additionalProperties':False}
        reordered='{"additionalProperties": false, "type": "object"}'
        unrelated='{"type":"object","additionalProperties":0}'
        audit={}
        messages=build_context(reordered+' AND '+reordered,unrelated,schema,schema_context='omit',context_metadata=audit)
        data=json.loads(messages[1]['content'])['request_data']
        self.assertEqual(data['task'],' AND ')
        self.assertEqual(data['source'],unrelated)
        self.assertEqual(len(audit['removed_schema_spans']),2)
        with self.assertRaisesRegex(ValueError,'INVALID_SCHEMA_CONTEXT'):
            build_context('','',schema,schema_context='bad')

    def test_unrelated_containing_object_is_not_rewritten(self):
        schema={'type':'string'}
        source=json.dumps({'example':schema})
        messages=build_context('',source,schema,schema_context='omit')
        self.assertEqual(json.loads(messages[1]['content'])['request_data']['source'],source)

    def test_scripted_generation_omit_keeps_local_masks_and_schema(self):
        schema={'type':'object','properties':{'density':{'type':'number','minimum':0}},'additionalProperties':False}
        with tempfile.TemporaryDirectory() as tmp:
            vocab=Path(tmp)/'vocab.json'
            vocab.write_text(json.dumps({'vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256}))
            tokenizer=Tokenizer()
            with PreparedSchema.prepare(schema,vocab,tokenizer,257,
                    completion_policy={'max_value_bytes':64},measure_mass=False) as handle:
                task='Extract density=320. Output JSON. '+json.dumps(schema)
                result=handle.generate_semantic(ScriptedAnswers(tokenizer,['320']),task,schema_context='omit')
                self.assertTrue(result['schema_valid'])
                self.assertEqual(result['result']['value'],{'density':320})
                self.assertEqual(result['schema_context'],'omit')
                self.assertEqual(result['trace'][0]['schema_context'],'omit')
                self.assertEqual(len(result['context_metadata']['removed_schema_spans']),1)
                with self.assertRaisesRegex(AssertionError,'blocked'):
                    handle.generate_semantic(ScriptedAnswers(tokenizer,['-1']),task,schema_context='omit')


if __name__=='__main__':
    unittest.main()
