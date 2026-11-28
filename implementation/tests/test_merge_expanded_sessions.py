"""Continuation results cannot replace completed cells or mix configurations."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.analysis.merge_expanded_sessions import merge


class MergeSessionsTests(unittest.TestCase):
    def test_disjoint_sessions_and_incompatible_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema = {'type': 'integer'}
            digest = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'tasks': [dict(id='A', schema=schema, schema_sha256=digest)]}))
            common = dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                          repetitions=1, device={'name': 'test'}, mask_aot_seconds=1,
                          max_generated_tokens=8192)
            first, second = root / 'first.json', root / 'second.json'
            def write(path, system, **settings):
                row = dict(id='A', system=system, repetition=0, schema_sha256=digest,
                           result={'status': 'success', 'value': 1}, total_seconds=2)
                path.write_text(json.dumps(dict(common, results=[row], **settings)))
            write(first, 'ours_local_masks')
            write(second, 'plain')
            result = json.loads(merge([first, second], manifest))
            self.assertEqual([r['measurement_session'] for r in result['results']], ['first', 'second'])
            self.assertEqual(len(result['measurement_sessions']), 2)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                merge([first, first], manifest)
            changed = json.loads(second.read_text())
            changed['max_generated_tokens'] = 4096
            second.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'incompatible setting'):
                merge([first, second], manifest)


if __name__ == '__main__':
    unittest.main()
