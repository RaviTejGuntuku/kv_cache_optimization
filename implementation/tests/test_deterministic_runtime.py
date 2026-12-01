import json
import os
import subprocess
import sys
import unittest

from implementation.deterministic_runtime import signature
from implementation.prompt_template_bundle import default_template_bundle, DEFAULT_TEMPLATE_SHA


class DeterministicRuntimeTests(unittest.TestCase):
    def test_frozen_default(self):
        self.assertEqual(default_template_bundle().sha256, DEFAULT_TEMPLATE_SHA)

    def test_exact_tokens_and_masks_not_timing(self):
        a = dict(status='valid_completion', output='1', calls=[dict(
            input_ids=[1], output_ids=[2], finish_reason='eos',
            mask_metrics={'per_step': [{'mask_sha256': 'abc'}]})])
        b = json.loads(json.dumps(a)); b['seconds'] = 9
        self.assertEqual(signature(a), signature(b))
        b['calls'][0]['input_ids'] = [3]
        self.assertNotEqual(signature(a), signature(b))
        b = json.loads(json.dumps(a))
        b['calls'][0]['mask_metrics']['per_step'][0]['mask_sha256'] = 'different'
        self.assertNotEqual(signature(a), signature(b))

    def test_strict_configuration_in_fresh_process(self):
        code = ('from implementation.deterministic_runtime import configure; '
                'import json; print(json.dumps(configure()))')
        result = subprocess.run([sys.executable, '-c', code], check=True,
                                capture_output=True, text=True,
                                env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
        settings = json.loads(result.stdout)
        self.assertTrue(settings['deterministic_algorithms'])
        self.assertFalse(settings['warn_only'])
        self.assertEqual(settings['threads'], 1)


if __name__ == '__main__':
    unittest.main()
