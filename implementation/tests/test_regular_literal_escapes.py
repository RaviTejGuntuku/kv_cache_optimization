"""Encoded regex literals compared with ECMAScript Unicode and native execution."""
import json
import subprocess
import unittest

from implementation.schema_validation import ECMA_SEARCH_JS
from implementation.tests import test_finite as finite
from implementation.tests import test_regular_language as regular


class RegularLiteralEscapeTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile
    accepts = regular.RegexTests.accepts

    def assert_oracle(self, patterns, values):
        code = ECMA_SEARCH_JS + '''
const fs = require('fs');
const x = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(x.patterns.map(p => x.values.map(v => ecmaSearch(p,v)))));
'''
        oracle = json.loads(subprocess.check_output(
            ['node', '-e', code], input=json.dumps(dict(patterns=patterns, values=values)).encode()))
        for pattern, expected in zip(patterns, oracle):
            with self.subTest(pattern=pattern):
                compiled = self.compile(dict(type='string', pattern=pattern))
                if compiled['status'] != 'compiled':
                    self.assertEqual(compiled['code'], 'UNSATISFIABLE_SCHEMA', compiled)
                    self.assertFalse(any(expected), pattern)
                    continue
                plan = compiled['artifact']['plan']
                self.assertEqual([self.accepts(plan, v) for v in values], expected, pattern)

    def test_hex_unicode_and_control_literals(self):
        patterns = [r'^\x41$', r'^\x00$', r'^\x7f$', r'^\xff$',
                    r'^\u0041$', r'^\u00e9$', r'^\u{41}$',
                    r'^\u{000000000041}$', r'^\u{1F600}$', r'^\u{10ffff}$',
                    r'^\cA$', r'^\ca$', r'^\cZ$', r'^\cz$',
                    r'^\x22$', r'^\u005c$', r'^\x2e$', r'^\x2a$',
                    r'^\x41+\u0042?$', r'\x41', r'^\u{1f600}{1,2}$']
        values = ['', 'A', 'B', 'AA', 'AB', 'AAB', 'a', 'xAy', 'A\n',
                  'é', 'ÿ', '😀', '😀😀', '😀😀😀', '\U0010ffff',
                  '\0', '\x01', '\x1a', '\x7f', '"', '\\', '.', '*']
        self.assert_oracle(patterns, values)

    def test_character_classes_ranges_and_complements(self):
        patterns = [r'^[\x41-\x43]$', r'^[\u0041-\u0043]$',
                    r'^[\cA-\cC]$', r'^[\x2d]$', r'^[\x5d]$',
                    r'^[^\x41-\x43]$', r'^[\x41\d]$',
                    r'^[\u{1f600}-\u{1f602}]$', r'^[\uD7FF-\uE000]$',
                    r'^[\uD800-\uE000]$', r'^[^\uD800]$',
                    r'^[\uD800-\uDFFF]$', r'^[\uD800-\uDFFF]*$']
        values = ['', 'A', 'B', 'C', 'D', '0', '9', '-', ']', 'é',
                  '\x01', '\x02', '\x03', '\x04', '\ud7ff', '\ue000',
                  '\uffff', '😀', '😁', '😂', '😃']
        self.assert_oracle(patterns, values)

    def test_fixed_surrogate_pairs_form_one_atom(self):
        patterns = [r'^\uD83D\uDE00$', r'^[\uD83D\uDE00]$',
                    r'^\uD83D\uDE00{2}$', r'^[\uD83D\uDE00-\uD83D\uDE02]$',
                    r'^\uD800\uDC00$', r'^\uDBFF\uDFFF$',
                    r'^\uD83D$', r'^\uDE00$', r'^\u{D83D}\u{DE00}$',
                    r'^\uD83D\u{DE00}$', r'^\uD83D\u0041$',
                    r'^\uD83D{1}\uDE00$', r'^\uD83D?A$',
                    r'^(\uD83D|A)$']
        values = ['', 'A', '😀', '😀😀', '😀😀😀', '😁', '😂',
                  '\U00010000', '\U0010ffff', '\ud7ff', '\ue000', '😀A']
        self.assert_oracle(patterns, values)

    def test_length_and_native_byte_budget_are_preserved(self):
        for pattern, value in [(r'^\x00$', '\0'), (r'^\cA$', '\x01'),
                               (r'^\u00e9$', 'é'), (r'^\uD83D\uDE00$', '😀')]:
            encoded = len(json.dumps(value, ensure_ascii=False).encode())
            schema = dict(type='string', pattern=pattern, minLength=1, maxLength=1)
            self.assertEqual(self.compile(schema, encoded-1)['code'], 'NO_INSTANCE_WITHIN_LIMITS')
            result = self.compile(schema, encoded)
            self.assertEqual(result['status'], 'compiled', result)
            for candidate in [value, '', value+value, 'x']:
                generated = self.call(finite.RUNTIME, result['artifact'], [candidate])
                self.assertEqual(generated['status']=='success', candidate==value, generated)
        self.assertEqual(self.compile(dict(type='string', pattern=r'^\uD83D\uDE00$', minLength=2))['code'],
                         'UNSATISFIABLE_SCHEMA')

    def test_malformed_escapes_match_unicode_syntax_rejection(self):
        patterns = [r'\x', r'\x0', r'\xGG', r'\u', r'\u123', r'\uQQQQ',
                    r'\u{}', r'\u{', r'\u{1f600', r'\u{110000}', r'\u{ffffffffffffffff}',
                    r'\u{-1}', r'\u{+41}', r'\u{ 41}', r'\c', r'\c0', r'\c_',
                    r'[\c_]', r'[\x43-\x41]', r'[\u{1f602}-\u{1f600}]']
        code = '''const x=JSON.parse(require('fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(x.map(p=>{try {new RegExp(p,'u');return true;}catch(e){return false;}})));'''
        valid = json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(patterns).encode()))
        self.assertFalse(any(valid))
        for pattern in patterns:
            with self.subTest(pattern=pattern):
                self.assertEqual(self.compile(dict(type='string',pattern=pattern))['code'], 'INVALID_SCHEMA')

    def test_backreferences_and_properties_remain_outside_this_change(self):
        for pattern in [r'^(a)\1$', r'^\p{Letter}$', r'\@']:
            self.assertEqual(self.compile(dict(type='string',pattern=pattern))['code'], 'CONSTRUCTION_UNAVAILABLE')
