import json
from pathlib import Path
import tempfile
import unittest
from implementation.mask_client import MaskClient


class MaskSessions(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        path=Path(self.temp.name)/'vocab.json'
        path.write_text(json.dumps(dict(vocabulary=['0','1','2','"','a','EOS'],eos_id=5)))
        self.client=MaskClient(path); self.addCleanup(self.client.close)

    def send(self,op,id,**fields): return self.client.command(op=op,id=id,**fields)

    def accept(self,id,state,token):
        return self.send('accept',id,token=token,position=state['position'],generation=state['generation'])

    def test_interleaving_and_shared_domain_lifetime(self):
        self.assertEqual(self.send('compile','choice',spec=dict(kind='finite',values=['0','1']))['status'],'compiled')
        a=self.send('start','a',domain='choice',max_tokens=2)
        b=self.send('start','b',domain='choice',max_tokens=2)
        a=self.accept('a',a,0)
        self.assertEqual(self.send('inspect','b')['position'],0)
        b=self.accept('b',b,1)
        self.assertEqual(self.send('drop','choice')['status'],'dropped')
        self.assertEqual(self.send('start','c',domain='choice',max_tokens=2)['status'],'error')
        self.assertEqual(self.accept('a',a,5)['wire'],'0')
        self.assertEqual(self.accept('b',b,5)['wire'],'1')

    def test_rejections_cancellation_and_generation_identity(self):
        self.send('compile','choice',spec=dict(kind='finite',values=['0','1']))
        state=self.send('start','s',domain='choice',max_tokens=2)
        self.assertEqual(self.accept('s',state,2)['status'],'error')
        self.assertEqual(self.send('inspect','s'),state)
        advanced=self.accept('s',state,1)
        self.assertEqual(self.accept('s',state,0)['message'],'STALE_RESPONSE')
        self.assertEqual(self.send('inspect','s'),advanced)
        self.send('cancel','s',generation=state['generation'])
        fresh=self.send('start','s',domain='choice',max_tokens=2)
        self.assertNotEqual(fresh['generation'],state['generation'])
        self.assertEqual(self.accept('s',state,0)['message'],'STALE_SESSION')
        self.assertEqual(self.send('cancel','s',generation=state['generation'])['message'],'STALE_SESSION')
        self.assertEqual(self.send('inspect','s'),fresh)
        self.assertEqual(self.send('start','s',domain='choice',max_tokens=2)['message'],'DUPLICATE_SESSION')

    def test_all_domains_and_byte_budget_override(self):
        cases=[('count',dict(kind='count',min_count=1,max_count=2),[2,5],2),
               ('number',dict(kind='number',max_value_bytes=32),[1,5],2),
               ('string',dict(kind='string',max_value_bytes=32),[3,4,3,5],4)]
        for name,spec,tokens,budget in cases:
            self.assertEqual(self.send('compile',name,spec=spec)['status'],'compiled')
            kwargs={} if name=='count' else {'max_value_bytes':3}
            state=self.send('start',name,domain=name,max_tokens=budget,**kwargs)
            for token in tokens: state=self.accept(name,state,token)
            self.assertEqual(state['status'],'complete')
            self.assertEqual(state['remaining_tokens'],0)
            self.assertEqual(self.accept(name,state,5)['message'],'SESSION_COMPLETE')
        self.assertEqual(self.send('start','too_large',domain='string',max_tokens=4,max_value_bytes=33)['status'],'error')
        state=self.send('start','small',domain='string',max_tokens=4,max_value_bytes=1)
        self.assertEqual(state['status'],'no_completion_within_limits')
