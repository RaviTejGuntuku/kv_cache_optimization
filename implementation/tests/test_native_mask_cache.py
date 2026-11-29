"""Prepared-domain reuse must not share request state or change accepted tokens."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import RUNTIME


class NativeMaskCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'vocabulary.json'
        self.path.write_text(json.dumps(dict(vocabulary=['a', 'b', 'ab', 'EOS'], eos_id=3)))
        self.process = subprocess.Popen([str(RUNTIME.with_name('mask-server')), str(self.path), '2'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.close)

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=5)
        self.process.stdout.close()
        self.process.stderr.close()

    def send(self, op, id='cache', **fields):
        self.process.stdin.write(json.dumps(dict(op=op, id=id, **fields)) + '\n')
        self.process.stdin.flush()
        return json.loads(self.process.stdout.readline())

    def compile(self, id, **spec):
        return self.send('compile', id, spec=spec)

    def accept(self, id, state, token):
        return self.send('accept', id, token=token, position=state['position'], generation=state['generation'])

    def test_reuse_after_drop_and_independent_sessions(self):
        self.assertFalse(self.compile('first', kind='finite', values=['a', 'b'])['cache_hit'])
        # Canonical object keys, but not the request's domain identity, define reuse.
        self.assertTrue(self.compile('second', values=['a', 'b'], kind='finite')['cache_hit'])
        a = self.send('start', 'a', domain='first', max_tokens=2)
        b = self.send('start', 'b', domain='second', max_tokens=1)
        self.assertEqual(a['allowed'], [0, 1])
        self.assertEqual(b['status'], 'no_completion_within_limits')
        a = self.accept('a', a, 0)
        self.assertEqual(self.send('inspect', 'b'), b)
        self.send('drop', 'first')
        self.send('drop', 'second')
        self.assertTrue(self.compile('third', kind='finite', values=['a', 'b'])['cache_hit'])
        self.assertEqual(self.accept('a', a, 3)['wire'], 'a')

    def test_lru_eviction_preserves_live_sessions(self):
        self.compile('a', kind='finite', values=['a'])
        a = self.send('start', 'live', domain='a', max_tokens=2)
        self.send('drop', 'a')
        self.compile('b', kind='finite', values=['b'])
        self.assertTrue(self.compile('touch-a', kind='finite', values=['a'])['cache_hit'])
        self.compile('ab', kind='finite', values=['ab'])  # evicts b
        self.assertTrue(self.compile('still-a', kind='finite', values=['a'])['cache_hit'])
        self.assertFalse(self.compile('evicted-b', kind='finite', values=['b'])['cache_hit'])
        stats = self.send('cache_stats')
        self.assertEqual((stats['entries'], stats['capacity'], stats['evictions']), (2, 2, 2))
        a = self.accept('live', a, 0)
        self.assertEqual(self.accept('live', a, 3)['status'], 'complete')

    def test_distinct_domains_and_preparation_limits_do_not_alias(self):
        # A two-byte language; token "ab" can complete with fewer tokens than a,b.
        rows = [[-1] * 128 for _ in range(3)]
        rows[0][ord('a')] = 1
        rows[1][ord('b')] = 2
        dfa = dict(transitions=rows, accepting=[False, False, True])
        self.assertFalse(self.compile('small', kind='dfa', byte_dfa=dfa, max_value_bytes=1)['cache_hit'])
        self.assertFalse(self.compile('large', kind='dfa', byte_dfa=dfa, max_value_bytes=2)['cache_hit'])
        self.assertTrue(self.compile('large2', kind='dfa', byte_dfa=dfa, max_value_bytes=2)['cache_hit'])
        self.assertEqual(self.send('start', 's', domain='small', max_tokens=3)['allowed'], [])
        self.assertEqual(self.send('start', 'l', domain='large', max_tokens=2)['allowed'], [2])
        self.assertEqual(self.send('start', 'l2', domain='large2', max_tokens=3)['allowed'], [0, 2])
        self.assertEqual(self.send('start', 'short', domain='large2', max_tokens=3, max_value_bytes=1)['allowed'], [])
        self.assertEqual(self.send('start', 'excluded', domain='large2', max_tokens=3, excluded_wires=['ab'])['allowed'], [])
        self.assertEqual(self.send('inspect', 'l2')['allowed'], [0, 2])

    def test_failed_preparation_does_not_evict_cached_domain(self):
        self.compile('a', kind='finite', values=['a'])
        self.compile('b', kind='finite', values=['b'])
        self.assertEqual(self.compile('bad', kind='unknown', max_value_bytes=2)['status'], 'error')
        self.assertTrue(self.compile('a2', kind='finite', values=['a'])['cache_hit'])
        self.assertEqual(self.send('cache_stats')['evictions'], 0)

    def test_zero_capacity_disables_retention(self):
        process = subprocess.Popen([str(RUNTIME.with_name('mask-server')), str(self.path), '0'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            for name in ['first', 'second']:
                process.stdin.write(json.dumps(dict(op='compile', id=name,
                    spec=dict(kind='finite', values=['a']))) + '\n')
                process.stdin.flush()
                self.assertFalse(json.loads(process.stdout.readline())['cache_hit'])
            process.stdin.write(json.dumps(dict(op='cache_stats', id='cache')) + '\n')
            process.stdin.flush()
            self.assertEqual(json.loads(process.stdout.readline())['entries'], 0)
        finally:
            process.stdin.close()
            process.wait(timeout=5)
            process.stdout.close()
            process.stderr.close()
