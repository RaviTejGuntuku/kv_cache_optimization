"""A real compiler decision masked locally, then returned to the generator."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_benchmark_tasks import cheese_case
from implementation.run_semantic_tasks import COMPILER, RUNTIME, invoke, parse_final


class MaskHandoff(unittest.TestCase):
    def test_original_optional_controller_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            schema=root/'schema.json'; artifact=root/'artifact.json'; answers=root/'answers.json'
            schema.write_text(json.dumps(cheese_case()['schema']))
            compiled=invoke(COMPILER,schema,8192)
            artifact.write_text(json.dumps(compiled['artifact']))
            answers.write_text('[]')
            decision=invoke(RUNTIME,artifact,answers)
            self.assertEqual(decision['path'],'/rind_microlattice')
            self.assertEqual(len(decision['options']),3)
            mask_input=root/'mask.json'
            mask_input.write_text(json.dumps(dict(
                values=[str(i) for i in range(len(decision['options']))],
                vocabulary=['0','1','2','3','EOS'],eos_id=4,max_tokens=2,tokens=[2,4])))
            process=subprocess.run([str(RUNTIME.with_name('finite-mask')),str(mask_input)],capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            masked=json.loads(process.stdout)
            self.assertEqual(masked['status'],'complete')
            answers.write_text(json.dumps([parse_final(masked['wire'])]))
            pending=invoke(RUNTIME,artifact,answers)
            self.assertEqual(pending['path'],'/cave_aisle')
            self.assertEqual(pending['committed']['/rind_microlattice'],{'serialized_json':'true'})
