"""Compare compact and legacy native masks at every real scripted token state."""
import unittest
from unittest.mock import patch

import numpy as np
from implementation.runtime_session import RuntimeSession
from implementation.tests import test_semantic_question_generation as fixtures


class BitsetTransportTests(fixtures.SemanticGenerationTests):
    def run_case(self, *args, **kwargs):
        testcase = self
        class ComparingSession(RuntimeSession):
            def receive(self):
                packed = super().receive()
                if 'allowed_bitset_hex' in packed:
                    self.send({'op': 'mask'})
                    legacy = super().receive()
                    raw = bytes.fromhex(packed['allowed_bitset_hex'])
                    size = packed['vocabulary_size']
                    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8),
                                         bitorder='little', count=size).astype(bool).tolist()
                    testcase.assertEqual(bits, legacy.pop('allowed'))
                    testcase.assertEqual(len(raw), (size+7)//8)
                    other = {k:v for k,v in packed.items()
                             if k not in ('allowed_bitset_hex','vocabulary_size')}
                    testcase.assertEqual(other, legacy)
                return packed
        with patch('implementation.semantic_question_generation.RuntimeSession', ComparingSession):
            return super().run_case(*args, **kwargs)

    def test_fieldwise_unique_records(self):
        item = dict(type='object', properties={'x':dict(type='string', maxLength=3)},
                    required=['x'], additionalProperties=False)
        self.run_case(dict(type='array', items=item, minItems=2, maxItems=2, uniqueItems=True),
                      ['"a"', '"b"'], [{'x':'a'}, {'x':'b'}])


if __name__ == '__main__':
    unittest.main()
