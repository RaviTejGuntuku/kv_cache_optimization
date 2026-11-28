"""Exclusive baseline request reuse, reset failures, and retention bounds."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import unittest
from implementation.request_cache import RequestCache


class RequestCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache = RequestCache(max_entries=2)
        self.builds = 0

    def factory(self):
        self.builds += 1
        return {'consumed': 0, 'built': self.builds}

    @staticmethod
    def reset(value):
        value['consumed'] = 0

    def test_reuse_resets_consumption_and_preserves_compilation(self):
        with self.cache.get('schema', self.factory, self.reset) as first:
            first['consumed'] = 20
            self.assertEqual(self.cache.info()['active'], 1)
            self.assertEqual(self.cache.info()['entries'], 0)
        with self.cache.get('schema', self.factory, self.reset) as second:
            self.assertIs(first, second)
            self.assertEqual(second['consumed'], 0)
        self.assertEqual(self.builds, 1)
        self.assertEqual(self.cache.info(), dict(hits=1, misses=1, evictions=0, bypasses=0,
                                               entries=1, active=0, capacity=2))

    def test_nested_same_key_never_shares_mutable_object(self):
        with self.cache.get('a', self.factory, self.reset) as first:
            with self.cache.get('a', self.factory, self.reset) as second:
                self.assertIsNot(first, second)
                self.assertEqual(self.cache.info()['active'], 2)
        self.assertEqual(self.cache.info()['entries'], 1)

    def test_concurrent_same_key_never_shares_mutable_object(self):
        barrier = Barrier(2)
        def request(index):
            with self.cache.get('a', lambda: {'request': index}, lambda value: None) as value:
                barrier.wait(timeout=5)
                return value
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = list(pool.map(request, [0, 1]))
        self.assertIsNot(first, second)
        self.assertEqual(self.cache.info()['active'], 0)
        self.assertEqual(self.cache.info()['entries'], 1)

    def test_failed_factory_and_failed_reset_are_discarded(self):
        def fail(*args):
            raise ValueError('cannot initialize')
        with self.assertRaises(ValueError):
            with self.cache.get('a', fail, self.reset):
                self.fail('must not yield')
        with self.cache.get('a', self.factory, self.reset):
            pass
        with self.assertRaises(ValueError):
            with self.cache.get('a', self.factory, fail):
                self.fail('must not yield')
        self.assertEqual(self.cache.info()['entries'], 0)
        self.assertEqual(self.cache.info()['active'], 0)
        with self.cache.get('a', self.factory, self.reset):
            pass
        self.assertEqual(self.builds, 2)

    def test_request_failure_is_reset_before_reuse(self):
        with self.assertRaises(ValueError):
            with self.cache.get('a', self.factory, self.reset) as value:
                value['consumed'] = 10
                raise ValueError('request failed')
        with self.cache.get('a', self.factory, self.reset) as value:
            self.assertEqual(value['consumed'], 0)
        self.assertEqual(self.builds, 1)

    def test_lru_eviction_and_distinct_configuration_keys(self):
        for key in [('xgrammar', '{}', 100), ('llguidance', '{}', 100),
                    ('xgrammar', '{}', 100), ('xgrammar', '{}', 101)]:
            with self.cache.get(key, self.factory, self.reset):
                pass
        self.assertEqual(self.builds, 3)
        self.assertEqual(self.cache.info()['evictions'], 1)
        with self.cache.get(('llguidance', '{}', 100), self.factory, self.reset):
            pass
        self.assertEqual(self.builds, 4)

    def test_bypass_leaves_existing_entry_untouched(self):
        with self.cache.get('a', self.factory, self.reset) as original:
            pass
        with self.cache.get('a', self.factory, self.reset, enabled=False) as uncached:
            self.assertIsNot(original, uncached)
        with self.cache.get('a', self.factory, self.reset) as reused:
            self.assertIs(reused, original)
        self.assertEqual(self.cache.info()['bypasses'], 1)
        empty = RequestCache(max_entries=0)
        with empty.get('a', self.factory, self.reset):
            pass
        self.assertEqual(empty.info()['entries'], 0)
        self.assertEqual(empty.info()['bypasses'], 1)

    def test_clear_during_lease_prevents_repopulation(self):
        with self.cache.get('a', self.factory, self.reset):
            self.cache.clear()
            self.assertEqual(self.cache.info()['active'], 1)
        self.assertEqual(self.cache.info()['entries'], 0)
        self.assertEqual(self.cache.info()['active'], 0)
        self.assertEqual(self.cache.info()['misses'], 0)


if __name__ == '__main__':
    unittest.main()
