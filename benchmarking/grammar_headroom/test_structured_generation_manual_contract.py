"""CPU checks of the manual cohort's scoring and input contract."""
import json
from pathlib import Path
import unittest

from .structured_generation_manual import load_schema, score_manual
from .structured_generation_protocol import score, tasks


class ManualContractTests(unittest.TestCase):
    def test_fences_are_only_an_interface_issue(self):
        schema={'type':'object','properties':{'a':{'const':'x\r'}},'required':['a']}
        raw='```json\n{"a":"x\\r"}\n```'
        result=score_manual(raw,schema)
        self.assertEqual(result['status'],'valid')
        self.assertFalse(result['raw_json_syntax_ok'])
        self.assertEqual(result['interface_wrapping'],'markdown_fence')
        self.assertEqual(score(raw,schema)['status'],'json_error')
        changed=score_manual('```json\n{"a":"x\\n"}\n```',schema)
        self.assertEqual(changed['status'],'schema_error')
        malformed=score_manual('```json\n{"a":"x\\q"}\n```',schema)
        self.assertEqual(malformed['status'],'json_error')
        prose=score_manual('Answer:\n'+raw,schema)
        self.assertEqual(prose['status'],'json_error')

    def test_manual_schema_files_preserve_frozen_oracle_fixtures(self):
        from jsonschema.validators import validator_for
        count=0
        for task in tasks():
            original,rewritten,edits=load_schema(task)
            a=validator_for(original)(original)
            b=validator_for(original)(rewritten)
            examples=json.loads(Path(task['examples_path']).read_text())
            fixtures=examples['valid']+[x['instance'] for x in examples['invalid']]+[{},[],None,'',0,False]
            for value in fixtures:
                with self.subTest(task=task['task_id']):
                    self.assertEqual(a.is_valid(value),b.is_valid(value))
                count+=1
        self.assertEqual(count,257)


if __name__=='__main__':
    unittest.main()
