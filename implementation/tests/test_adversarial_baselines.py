import unittest
from implementation.adversarial_baselines import terminating_transition
class TerminationTransitions(unittest.TestCase):
    def test_root_string_and_nested_closes(self):
        self.assertTrue(terminating_transition(b'"a',0,b'b"',9))
        self.assertFalse(terminating_transition(b'"a',0,b'\\"',9))
        self.assertFalse(terminating_transition(b'{"x":',0,b'"a"',9))
        self.assertTrue(terminating_transition(b'{"x":',0,b'"a"}',9))
    def test_numbers_and_eos(self):
        self.assertFalse(terminating_transition(b'1',0,b'0',9))
        self.assertTrue(terminating_transition(b'10',9,b'',9))
    def test_partial_utf8(self):
        self.assertFalse(terminating_transition(b'"',0,b'\xc3',9))
        self.assertTrue(terminating_transition(b'"\xc3',0,b'\xa9"',9))
