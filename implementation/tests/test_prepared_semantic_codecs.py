"""Menu descriptions are prepared once, reused across requests and disk loads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_literal_choice_prompt import BUNDLE
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.tests.test_sequential_holes import Tokenizer


class PreparedCodecTests(unittest.TestCase):
    def test_resident_and_disk_menus_need_no_runtime_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); vocab = root/'vocab.json'
            vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]], eos_id=256)))
            tok = Tokenizer()
            schema = dict(type='object', properties={'a':dict(enum=['x','y']), 'b':dict(enum=['r','s'])},
                          required=['a','b'], additionalProperties=False)
            with PreparedSchema.prepare(schema, vocab, tok, 257, measure_mass=True) as resident:
                resident.save(root/'artifact.json')
                with PreparedSchema.load(root/'artifact.json', vocab, tok, 257) as loaded:
                    for bundle, answers in ((None, ['0','0']), (BUNDLE, ['"x"','"r"'])):
                        traces = []
                        with patch('implementation.aot_masks.semantic_index_spec', side_effect=AssertionError('runtime index build')), \
                             patch('implementation.literal_choice_prompt.literal_spec', side_effect=AssertionError('runtime literal build')):
                            for handle in (resident, loaded, loaded):
                                session = ScriptedAnswers(tok, answers)
                                result = handle.generate_semantic(session, 'Extract a=x and b=r.',
                                    schema_context='omit', template_bundle=bundle)
                                self.assertEqual(result['result']['value'], {'a':'x', 'b':'r'})
                                self.assertTrue(result['schema_valid'])
                                traces.append([(c['input_ids'], c['output_ids'], c['mask_metrics']) for c in session.calls])
                        self.assertEqual(traces[0], traces[1])
                        self.assertEqual(traces[1], traces[2])


if __name__ == '__main__':
    unittest.main()
