"""Schema-cache contract tests: identity, isolation, eviction, and cold bypass."""
from decimal import Decimal
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from implementation.schema_cache import CompiledSchemaCache
from implementation import run_semantic_tasks as driver


class SchemaCacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.compiler = Path(self.directory.name) / 'compiler'
        self.source = Path(self.directory.name) / 'schema.json'
        self.compiler.write_bytes(b'compiler-v1')
        self.source.write_text('{"type":"string"}')
        self.cache = CompiledSchemaCache()
        self.calls = 0

    def produce(self):
        self.calls += 1
        return dict(status='compiled', artifact=dict(plan=[Decimal('0.1234567890123456789')]))

    def compile(self, arguments=('8192',), **kwargs):
        return self.cache.compile(self.compiler, self.source, arguments, self.produce, **kwargs)

    def test_success_hit_isolated_from_initial_and_hit_mutations(self):
        first = self.compile()
        first['artifact']['plan'].append('changed')
        second = self.compile()
        self.assertEqual(second['artifact']['plan'], [Decimal('0.1234567890123456789')])
        second['artifact']['plan'].clear()
        self.assertEqual(self.compile()['artifact']['plan'], [Decimal('0.1234567890123456789')])
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.cache.info()['hits'], 2)

    def test_exact_source_dialect_and_property_order_invalidate(self):
        for source in ['{"properties":{"a":{},"b":{}}}',
                       '{"properties":{"b":{},"a":{}}}',
                       '{"$schema":"https://json-schema.org/draft/2020-12/schema","properties":{"b":{},"a":{}}}']:
            self.source.write_text(source)
            self.compile()
        self.assertEqual(self.calls, 3)

    def test_identical_schema_at_another_path_hits(self):
        self.compile()
        other = Path(self.directory.name) / 'copy.json'
        other.write_bytes(self.source.read_bytes())
        self.cache.compile(self.compiler, other, ('8192',), self.produce)
        self.assertEqual(self.calls, 1)

    def test_compiler_contents_invalidate_even_if_size_same(self):
        self.compile()
        self.compiler.write_bytes(b'compiler-v2')
        self.compile()
        self.assertEqual(self.calls, 2)

    def test_cli_limits_and_numeric_profile_invalidate(self):
        arguments = [('8192',), ('32768',),
                     ('8192', '{"significant_digits":16}'),
                     ('8192', '{"significant_digits":17}'),
                     ('8192', 'null', '{"max_recursive_calls":128}'),
                     ('8192', 'null', '{"max_recursive_calls":256}')]
        for args in arguments:
            self.compile(args)
            self.compile(args)
        self.assertEqual(self.calls, len(arguments))
        self.assertEqual(self.cache.info()['hits'], len(arguments))

    def test_failures_and_exceptions_are_not_cached(self):
        def fail():
            self.calls += 1
            return dict(status='error', code='CONSTRUCTION_UNAVAILABLE')
        for _ in range(2):
            self.cache.compile(self.compiler, self.source, (), fail)
        def raises():
            raise RuntimeError('compiler crashed')
        with self.assertRaisesRegex(RuntimeError, 'compiler crashed'):
            self.cache.compile(self.compiler, self.source, (), raises)
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.cache.info()['entries'], 0)

    def test_context_and_per_call_bypass_preserve_warm_cache(self):
        self.compile()
        with self.cache.disabled():
            self.compile()
            with self.cache.disabled():
                self.compile()
            self.compile()
        self.compile(enabled=False)
        self.compile()
        self.assertEqual(self.calls, 5)
        self.assertEqual(self.cache.info()['bypasses'], 4)
        self.assertEqual(self.cache.info()['hits'], 1)

    def test_context_restores_after_exception(self):
        with self.assertRaises(ValueError):
            with self.cache.disabled():
                raise ValueError('test')
        self.compile()
        self.compile()
        self.assertEqual(self.calls, 1)

    def test_lru_eviction_is_bounded_and_hits_refresh_recency(self):
        self.cache = CompiledSchemaCache(max_entries=2)
        self.compile(('1',))
        self.compile(('2',))
        self.compile(('1',))
        self.compile(('3',))
        self.compile(('1',))
        self.assertEqual(self.calls, 3)
        self.compile(('2',))
        self.assertEqual(self.calls, 4)
        self.assertEqual(self.cache.info()['entries'], 2)
        self.assertEqual(self.cache.info()['evictions'], 2)

    def test_byte_limit_and_disabled_capacity(self):
        self.compile()
        one_entry_bytes = self.cache.info()['bytes']
        self.cache = CompiledSchemaCache(max_bytes=one_entry_bytes)
        self.compile()
        self.compile(('8193',))
        self.assertLessEqual(self.cache.info()['bytes'], one_entry_bytes)
        self.assertEqual(self.cache.info()['entries'], 1)
        self.assertEqual(self.cache.info()['evictions'], 1)
        self.cache = CompiledSchemaCache(max_bytes=1)
        self.compile()
        self.assertEqual(self.cache.info()['entries'], 0)
        self.cache = CompiledSchemaCache(max_entries=0)
        self.compile()
        self.assertEqual(self.cache.info()['entries'], 0)

    def test_clear_resets_entries_and_statistics(self):
        self.compile()
        self.compile()
        self.cache.clear()
        self.assertEqual(self.cache.info()['bytes'], 0)
        self.assertEqual(self.cache.info()['hits'], 0)
        self.assertEqual(self.cache.info()['entries'], 0)
        self.compile()
        self.assertEqual(self.calls, 2)

    def test_source_or_compiler_changed_during_compile_not_stored(self):
        for path in [self.source, self.compiler]:
            def change():
                result = self.produce()
                path.write_bytes(path.read_bytes() + b' ')
                return result
            self.cache.compile(self.compiler, self.source, (), change)
            self.assertEqual(self.cache.info()['entries'], 0)

    def test_compile_schema_adapter_preserves_arguments_and_bypass(self):
        profile = dict(significant_digits=16)
        limits = dict(max_recursive_calls=10)
        with patch.object(driver, 'COMPILER', self.compiler), \
             patch.object(driver, 'COMPILED_SCHEMA_CACHE', self.cache), \
             patch.object(driver, 'invoke', side_effect=lambda *args: self.produce()) as invoke:
            driver.compile_schema(self.source, 8192, profile, limits)
            driver.compile_schema(self.source, 8192, profile, limits)
            self.assertEqual(invoke.call_count, 1)
            self.assertEqual(invoke.call_args.args, (self.compiler, self.source, 8192,
                '{"significant_digits":16}', '{"max_recursive_calls":10}'))
            driver.compile_schema(self.source, 8192, profile, limits, use_cache=False)
            self.assertEqual(invoke.call_count, 2)


if __name__ == '__main__':
    unittest.main()
