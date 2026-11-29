"""Round-trip prepared tables across processes, including exclusion capacities."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from implementation.run_semantic_tasks import RUNTIME


class NativeMaskPersistence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.vocab = Path(self.temp.name) / 'vocab.json'
        self.vocab.write_text(json.dumps({'vocabulary': [[b] for b in range(256)] + ['EOS'], 'eos_id': 256}))

    def server(self):
        p = subprocess.Popen([str(RUNTIME.with_name('mask-server')), str(self.vocab)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        def close():
            p.stdin.close(); p.wait(timeout=5); p.stdout.close(); p.stderr.close()
        self.addCleanup(close)
        def send(op, id='registry', **fields):
            p.stdin.write(json.dumps(dict(op=op,id=id,**fields))+'\n');p.stdin.flush()
            line=p.stdout.readline()
            self.assertTrue(line, 'mask server exited')
            return json.loads(line)
        return send

    def prepare(self):
        source=self.server()
        rows=[[-1]*256 for _ in range(2)]
        rows[0][ord('a')]=1;rows[0][ord('b')]=1
        specs={
            'finite':dict(kind='finite',values=['a','ab']),
            'count':dict(kind='count',min_count=2,max_count=12),
            'number':dict(kind='number',max_value_bytes=12),
            'integer':dict(kind='number',integer=True,max_value_bytes=12),
            'string':dict(kind='string',max_value_bytes=12),
            'bounded':dict(kind='string',max_chars=2,max_value_bytes=12),
            'dfa':dict(kind='dfa',byte_dfa=dict(transitions=rows,accepting=[False,True]),max_value_bytes=2,prepare_exclusions=True)}
        for name,spec in specs.items():self.assertEqual(source('compile',name,spec=spec)['status'],'compiled')
        source('seal')
        return source,source('export_registry')['registry']

    def test_all_domains_roundtrip_and_fresh_sessions(self):
        source,registry=self.prepare();target=self.server()
        self.assertEqual(target('import_registry',registry=registry)['status'],'imported')
        self.assertEqual(target('cache_stats')['misses'],0)
        self.assertEqual(target('export_registry')['registry'],registry)
        self.assertEqual(target('compile','new',spec=dict(kind='finite',values=['x']))['status'],'error')
        values={'finite':['a','ab'],'count':['2','12'],'number':['1.5','-2'],'integer':['0','-12'],
                'string':['"a"','"b"'],'bounded':['"ab"','""'],'dfa':['a','b']}
        for name,documents in values.items():
            for index,document in enumerate(documents):
                session=f'{name}-{index}';a=source('start',session,domain=name,max_tokens=20);b=target('start',session,domain=name,max_tokens=20)
                for token in list(document.encode())+[256]:
                    self.assertEqual(a['allowed'],b['allowed']);self.assertIn(token,b['allowed'])
                    a=source('accept',session,token=token,position=a['position'],generation=a['generation'])
                    b=target('accept',session,token=token,position=b['position'],generation=b['generation'])
                self.assertEqual(b['status'],'complete');self.assertEqual(b['wire'],document)
        a=source('start','exclude',domain='dfa',max_tokens=3,excluded_wires=['a'])
        b=target('start','exclude',domain='dfa',max_tokens=3,excluded_wires=['a'])
        self.assertEqual(a['allowed'],b['allowed']);self.assertEqual(b['allowed'],[ord('b')])

    def test_reject_corruption_atomically(self):
        _,registry=self.prepare();target=self.server()
        for mutate in [lambda r:r.update(version=999),
                       lambda r:r['vocabulary'].update(eos_id=0),
                       lambda r:r['domains']['string']['prepared']['edges'][0].append([9999,1,1]),
                       lambda r:r['domains']['dfa']['prepared']['distance'].pop(),
                       lambda r:r['domains']['finite']['prepared']['nodes'][0]['tokens'].append([97,9999])]:
            bad=copy.deepcopy(registry);mutate(bad)
            self.assertEqual(target('import_registry',registry=bad)['status'],'error')
        self.assertEqual(target('import_registry',registry=registry)['status'],'imported')
        self.assertEqual(target('import_registry',registry=registry)['status'],'error')


if __name__=='__main__':unittest.main()
