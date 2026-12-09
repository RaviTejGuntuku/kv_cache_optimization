"""Host-side diagnostics must match the prior GPU-mask implementation exactly."""
import hashlib
import unittest
from unittest.mock import Mock

import torch
from implementation.semantic_question_generation import LocalAnswerEngine


class HostDiagnosticsTests(unittest.TestCase):
    def test_same_mask_greedy_choice_mass_and_fingerprint(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for finish in (False, True):
                for temperature in (0., .7):
                    for measure in (False, True):
                        with self.subTest(device=device, finish=finish,
                                          temperature=temperature, measure=measure):
                            logits = torch.tensor([3., 8., -2., 4., 6., 1.], device=device)
                            runtime = Mock()
                            runtime.receive.return_value = dict(status='stream_mask',
                                allowed=[True, False, True, True, True, False], can_finish=finish)
                            engine = LocalAnswerEngine(runtime, [b'x']*6, {4,5},
                                temperature=temperature, measure=measure)
                            # Reference is the pre-optimization mask/diagnostics.
                            allowed = torch.tensor([True, False, True, True, finish, finish],
                                                   dtype=torch.bool, device=device)
                            expected = dict(argmax_token=int(logits.argmax()),
                                argmax_blocked=not bool(allowed[logits.argmax()]),
                                allowed_tokens=int(allowed.sum()), prefix_bytes=0,
                                eos_allowed=any(bool(allowed[t]) for t in (4,5)),
                                mask_sha256=hashlib.sha256(bytes(allowed.cpu().tolist())).hexdigest())
                            if measure:
                                probabilities = torch.softmax(logits.float()/(temperature or 1.), dim=-1)
                                expected['removed_mass'] = float(probabilities[~allowed].sum())
                            expected_logits = logits.masked_fill(~allowed, -float('inf'))
                            engine.mask(logits)
                            self.assertTrue(torch.equal(logits, expected_logits))
                            self.assertEqual(int(logits.argmax()), int(expected_logits.argmax()))
                            self.assertEqual(engine.steps, [expected])
                            runtime.send.assert_called_once_with({'op':'mask', 'mask_encoding':'bitset_hex_lsb'})

    def test_empty_and_wrong_size_masks_still_fail(self):
        for bits in ([False]*6, [True]*7):
            runtime = Mock()
            runtime.receive.return_value = dict(status='stream_mask', allowed=bits, can_finish=False)
            engine = LocalAnswerEngine(runtime, [b'x']*6, {5}, temperature=0., measure=False)
            with self.assertRaisesRegex(RuntimeError, 'LOCAL_MASK_INVALID_VOCABULARY_OR_EMPTY'):
                engine.mask(torch.zeros(6))


if __name__ == '__main__':
    unittest.main()
