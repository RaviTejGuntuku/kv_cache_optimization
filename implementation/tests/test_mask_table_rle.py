"""Lossless prepared-table compression, including legacy dense imports."""
import copy
import json
import unittest
from implementation.tests.test_native_mask_persistence import NativeMaskPersistence


class MaskTableRle(unittest.TestCase):
    setUp = NativeMaskPersistence.setUp
    server = NativeMaskPersistence.server

    def prepare(self):
        source = self.server()
        rows = [[-1]*256 for _ in range(2)]
        rows[0][ord('a')] = 1; rows[1][ord('a')] = 1; rows[1][ord('b')] = 1
        spec = dict(kind='dfa', byte_dfa=dict(transitions=rows, accepting=[False,True]),
                    max_value_bytes=128, prepare_exclusions=True)
        self.assertEqual(source('compile','dfa',spec=spec)['status'],'compiled')
        source('seal')
        registry = source('export_registry')['registry']
        self.assertEqual(registry['version'],2)
        self.assertTrue(any(isinstance(row,dict) for row in registry['domains']['dfa']['prepared']['distance']))
        return source, registry

    @staticmethod
    def dense(value):
        if isinstance(value,dict) and set(value)=={'runs'}:
            return [entry for count,entry in value['runs'] for _ in range(count)]
        if isinstance(value,dict):return {k:MaskTableRle.dense(v) for k,v in value.items()}
        if isinstance(value,list):return [MaskTableRle.dense(v) for v in value]
        return value

    def test_v2_compression_and_v1_dense_import_keep_every_token_mask(self):
        source, registry = self.prepare()
        dense = self.dense(registry);dense['version'] = 1
        self.assertLess(len(json.dumps(registry)),len(json.dumps(dense)))
        for payload in [registry,dense]:
            target = self.server()
            self.assertEqual(target('import_registry',registry=payload)['status'],'imported')
            self.assertEqual(target('cache_stats')['misses'],0)
            self.assertEqual(target('export_registry')['registry'],registry)
            for index,wire in enumerate(['a','ab','aab','a'*100]):
                for budget in [len(wire)+1,len(wire)+3]:
                    session=f'{index}-{budget}-{payload["version"]}'
                    a=source('start',session,domain='dfa',max_tokens=budget)
                    b=target('start',session,domain='dfa',max_tokens=budget)
                    for token in list(wire.encode())+[256]:
                        self.assertEqual(a['allowed'],b['allowed']);self.assertIn(token,b['allowed'])
                        a=source('accept',session,token=token,position=a['position'],generation=a['generation'])
                        b=target('accept',session,token=token,position=b['position'],generation=b['generation'])
                    self.assertEqual(b['wire'],wire)

    def test_malformed_lengths_and_overflow_are_rejected_atomically(self):
        _, registry = self.prepare(); target = self.server()
        rows = [ {'runs':[[0,1]]}, {'runs':[[128,1]]}, {'runs':[[130,1]]},
                 {'runs':[[2**64-1,1]]}, {'runs':[[-1,1]]},
                 {'runs':[[129,2**64-1]]}, {'runs':[[129,1]],'extra':0} ]
        for row in rows:
            bad=copy.deepcopy(registry)
            bad['domains']['dfa']['prepared']['distance'][0]=row
            self.assertEqual(target('import_registry',registry=bad)['status'],'error',row)
        self.assertEqual(target('import_registry',registry=registry)['status'],'imported')


if __name__=='__main__':unittest.main()
