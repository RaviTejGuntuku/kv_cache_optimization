"""Budget configuration and bounded domain reuse without model/GPU work."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from implementation.live_comparison import add_generation_arguments,resolve_generation_limits,HoleMasks


class ComparisonLimits(unittest.TestCase):
    def setUp(self):
        directory=tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.vocabulary=Path(directory.name)/'vocabulary.json'
        self.vocabulary.write_text(json.dumps(dict(vocabulary=['0','1','2',''],eos_id=3)))

    def resolve(self,*argv):
        parser=argparse.ArgumentParser()
        parser.add_argument('--reasoning',action='store_true')
        add_generation_arguments(parser)
        args=parser.parse_args(argv)
        return args,resolve_generation_limits(args,parser)

    def test_defaults_preserve_original_measurement(self):
        args,limits=self.resolve()
        self.assertEqual(limits,dict(document_tokens=2048,hole_tokens=256,output_bytes=8192,
                                     holes=None,context_tokens=16384))
        self.assertEqual(args.schema_cache,'off')
        self.assertEqual(self.resolve('--reasoning')[1]['hole_tokens'],2048)

    def test_generous_limits_are_explicit(self):
        _,limits=self.resolve('--max-tokens','8192','--max-hole-tokens','1024',
                              '--max-output-bytes','32768','--max-context','32768','--max-holes','512')
        self.assertEqual(list(limits.values()),[8192,1024,32768,512,32768])

    def test_invalid_limits_fail_before_loading_model(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for name in ('max-tokens','max-hole-tokens','max-output-bytes','max-context','max-holes'):
                with self.subTest(name=name),self.assertRaises(SystemExit):self.resolve('--'+name,'0')
            with self.assertRaises(SystemExit):self.resolve('--max-context','2048')

    def test_domain_cache_reuses_exact_specs_and_drops_lru_alias(self):
        with patch('implementation.live_comparison.MaskClient') as factory:
            client=factory.return_value
            client.command.side_effect=lambda **r:dict(status='compiled' if r['op']=='compile' else 'dropped')
            holes=HoleMasks(self.vocabulary,None,4,domain_cache_entries=2)
            a=dict(kind='finite',values=['0']);b=dict(kind='finite',values=['1']);c=dict(kind='finite',values=['2'])
            first=holes.domain(a);second=holes.domain(b)
            self.assertEqual(holes.domain(dict(values=['0'],kind='finite')),first)
            holes.domain(c)
            self.assertIn(dict(op='drop',id=second),[x.kwargs for x in client.command.call_args_list])
            self.assertNotEqual(holes.domain(b),second)
            self.assertEqual(holes.cache_info(),dict(hits=1,misses=4,evictions=2,entries=2,capacity=2))
            holes.close()

    def test_configured_byte_limit_reaches_primitive_prewarm(self):
        with patch('implementation.live_comparison.MaskClient') as factory:
            factory.return_value.command.return_value=dict(status='compiled')
            holes=HoleMasks(self.vocabulary,None,4,max_value_bytes=32768)
            holes.prewarm()
            specs=[c.kwargs['spec'] for c in factory.return_value.command.call_args_list]
            self.assertEqual([s['max_value_bytes'] for s in specs if 'max_value_bytes' in s],[32768]*3)
            holes.close()

    def test_rejected_domain_is_not_cached(self):
        with patch('implementation.live_comparison.MaskClient') as factory:
            factory.return_value.command.return_value=dict(status='error')
            holes=HoleMasks(self.vocabulary,None,4)
            with self.assertRaises(RuntimeError):holes.domain(dict(kind='unknown'))
            self.assertEqual(holes.cache_info()['entries'],0)
            holes.close()
