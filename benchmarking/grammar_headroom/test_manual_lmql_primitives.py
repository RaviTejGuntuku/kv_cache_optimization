"""CPU scalar checks for handwritten native JSON primitives (no GPU)."""
import json
import re
import unittest
from pathlib import Path
from lmql.ops.regex import Regex
from .manual_lmql_primitives import JSON_PATTERNS


class NativeJsonPrimitiveTests(unittest.TestCase):
    def test_canonical_string_prefixes(self):
        examples = ['""', '"a"', '"a]b-c"', '"\\\\\\\""',
            '"\\u0000\\u001f"', '"\\u0080\\u00e9"',
            '"\\ud800"', '"\\ud83d\\ude00"', '"[]{}: ,$"']
        for value in examples:
            json.loads(value)
            self.assertTrue(re.fullmatch(JSON_PATTERNS['STRING'], value))
            for n in range(len(value)+1):
                with self.subTest(value=value, prefix=n):
                    derivative = Regex(JSON_PATTERNS['STRING']).d(value[:n])
                    self.assertIsNotNone(derivative)
                    self.assertTrue(derivative.fullmatch(value[n:]))
                    # The runtime recompiles derivative patterns for follow sets.
                    re.compile(derivative.pattern)

    def test_scalar_and_structural_prefixes(self):
        cases = {'HEAD':['n','t','f','"','[','{','-','0','9'],
            'UNSIGNED':['0','1','10','999'], 'DIGITS':['','0','123'],
            'FRACTION':['','.0','.125'], 'EXPONENT':['','e1','E-12','e+0'],
            'ARRAY_NEXT':[']',','], 'OBJECT_NEXT':['}',','],
            'ARRAY_FIRST':['',']'], 'OBJECT_FIRST':['','}'], 'MORE':['',',']}
        for name, values in cases.items():
            for value in values:
                for n in range(len(value)+1):
                    with self.subTest(name=name,value=value,prefix=n):
                        derivative=Regex(JSON_PATTERNS[name]).d(value[:n])
                        self.assertIsNotNone(derivative)
                        self.assertTrue(derivative.fullmatch(value[n:]))
                        re.compile(derivative.pattern)

    def test_case_specific_scalar_prefixes(self):
        root=Path('experiments/specs/structured_generation_headroom/manual/lmql')
        cases={20:{'NONNEGATIVE':['0','123'],'PERCENT':['0','99','100'],
            'SIGNED_PERCENT':['-100','-1','0','100'],
            'DURATION':['1','10','999','1000','5000'],
            'TYPE':['"transient"','"continuous"'],
            'TRANSIENT_FREQUENCY':['-50','-1','0','149','150']},
            26:{'REPO':['"a/b"','"\\u0000/\\ud800"'],
            'FORMAT':['"Y"','"abcY"','"\\u00e9Y"'],
            'ZONE_WHOLE':['-11','-10','-1','0','1','12','13']},
            28:{'UUID':['"00000000-0000-1000-8000-000000000000"',
            '"00000000-0000-1000-8000-000000000000\\u000a"']}}
        for task,patterns in cases.items():
            environment=json.loads((root/('benchmark-stress-'+str(task)+'.patterns.json')).read_text())
            for name,values in patterns.items():
                for value in values:
                    for n in range(len(value)+1):
                        with self.subTest(task=task,name=name,value=value,prefix=n):
                            derivative=Regex(environment[name]).d(value[:n])
                            self.assertIsNotNone(derivative)
                            self.assertTrue(derivative.fullmatch(value[n:]))
                            re.compile(derivative.pattern)


if __name__ == '__main__':
    unittest.main()
