"""Unicode, escaping, byte accounting, and atomic incremental string parsing."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import RUNTIME


class StringPrefixes(unittest.TestCase):
    def call(self,chunks,minimum=0,maximum=100,byte_limit=4096):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'request.json'
            path.write_text(json.dumps(dict(chunks=chunks,min_chars=minimum,max_chars=maximum,max_value_bytes=byte_limit)))
            proc=subprocess.run([str(RUNTIME.with_name('string-prefix')),str(path)],capture_output=True,text=True)
            self.assertIn(proc.returncode,[0,1],proc.stderr)
            return json.loads(proc.stdout)

    def test_all_byte_boundaries_and_canonical_size(self):
        values=['','a','é','中文','😀','a"\\\n\t\b\f\r','\x00\x01\x1f','/','\u2028']
        for value in values:
            canonical=json.dumps(value,ensure_ascii=False).encode()
            for ascii_only in [False,True]:
                wire=json.dumps(value,ensure_ascii=ascii_only).encode()
                # Every single-byte token boundary, including inside UTF-8 and \u.
                result=self.call([[b] for b in wire],len(value),len(value),len(canonical))
                self.assertEqual(result['status'],'ok',(value,result))
                self.assertTrue(all(s['accepted'] for s in result['steps']),(wire,result))
                self.assertEqual(result['steps'][-1],dict(accepted=True,complete=True,characters=len(value),serialized_bytes=len(canonical)))
                self.assertTrue(self.call([list(wire)],len(value),len(value),len(canonical))['steps'][-1]['complete'])
        self.assertEqual(self.call(['"\\/"'])['steps'][-1]['serialized_bytes'],3)

    def test_invalid_unicode_and_escape_sequences(self):
        invalid=[b'"\xc0\x80"',b'"\xe0\x80\x80"',b'"\xed\xa0\x80"',b'"\xf4\x90\x80\x80"',
                 b'"\x80"',b'"\\uDC00"',b'"\\uD800x"',b'"\\uD800\\u0041"',b'"\\x"',b'"\\uXYZ0"',
                 b'"\n"',b'"a"junk',b'12',b'null']
        for wire in invalid:
            result=self.call([list(wire)])
            self.assertFalse(result['steps'][0]['accepted'],wire)
            self.assertFalse(result['steps'][0]['complete'])
        for partial in [b'"',b'"\\',b'"\\u123',b'"\\uD800',b'"\xf0\x9f']:
            result=self.call([list(partial)])
            self.assertTrue(result['steps'][0]['accepted'],partial)
            self.assertFalse(result['steps'][0]['complete'])

    def test_limits_and_rejection_are_atomic(self):
        result=self.call(['"','ab','x','"'],maximum=1,byte_limit=3)
        self.assertEqual([s['accepted'] for s in result['steps']],[True,False,True,True])
        self.assertEqual(result['steps'][-1]['characters'],1)
        result=self.call(['"é','a','"'],minimum=2,maximum=2,byte_limit=5)
        self.assertTrue(result['steps'][-1]['complete'])
        # A two-byte character cannot consume the space needed for the second
        # required character when only two content bytes are available.
        self.assertFalse(self.call(['"é'],minimum=2,maximum=2,byte_limit=4)['steps'][0]['accepted'])
        self.assertEqual(self.call([],minimum=2,maximum=1)['status'],'error')
        self.assertEqual(self.call([],minimum=1,byte_limit=2)['status'],'error')
        self.assertFalse(self.call(['""'],minimum=1)['steps'][0]['accepted'])
