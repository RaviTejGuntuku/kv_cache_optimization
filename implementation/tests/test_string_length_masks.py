"""Independent decoded-character and budget oracle for length-aware masks."""
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from implementation.mask_client import MaskClient


class StringLengthMasks(unittest.TestCase):
    def client(self, vocabulary):
        temporary=tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        path=Path(temporary.name)/'vocabulary.json'
        path.write_text(json.dumps(dict(vocabulary=[list(v) for v in vocabulary]+[[]],eos_id=len(vocabulary))))
        client=MaskClient(path); self.addCleanup(client.close)
        return client,len(vocabulary)

    def test_decoded_unicode_and_escape_lengths(self):
        values=['','a','é','😀','\n','\x0b','aé','😀😀','e\u0301']
        vocabulary=[json.dumps(v,ensure_ascii=False).encode() for v in values]
        client,eos=self.client(vocabulary)
        for lo,hi in [(0,0),(1,1),(2,2),(1,None)]:
            domain=f'{lo}-{hi}'
            result=client.command(op='compile',id=domain,spec=dict(kind='string',min_chars=lo,max_chars=hi,max_value_bytes=24))
            self.assertEqual(result['status'],'compiled',result)
            for byte_limit in [2,3,4,6,24]:
                state=client.command(op='start',id=f'{domain}-{byte_limit}',domain=domain,max_tokens=2,max_value_bytes=byte_limit)
                expected=[i for i,v in enumerate(values) if lo<=len(v) and (hi is None or len(v)<=hi) and len(vocabulary[i])<=byte_limit]
                self.assertEqual(state['allowed'],expected,(lo,hi,byte_limit,state))

    def test_every_admitted_prefix_has_a_budgeted_completion(self):
        vocabulary=[b'"',b'a',b'\xc3',b'\xa9',b'"a',b'a"']
        client,eos=self.client(vocabulary)
        result=client.command(op='compile',id='bounded',spec=dict(kind='string',min_chars=1,max_chars=2,max_value_bytes=8))
        self.assertEqual(result['status'],'compiled')
        serial=0
        for tokens,byte_limit in [(2,8),(4,3),(5,4),(5,5)]:
            completions=[]
            for size in range(tokens):
                for sequence in itertools.product(range(eos),repeat=size):
                    wire=b''.join(vocabulary[i] for i in sequence)
                    try: value=json.loads(wire.decode('utf-8'))
                    except (ValueError,UnicodeError): continue
                    if isinstance(value,str) and 1<=len(value)<=2 and len(wire)<=byte_limit and json.dumps(value,ensure_ascii=False).encode()==wire:
                        completions.append(sequence+(eos,))
            prefixes={sequence[:i] for sequence in completions for i in range(len(sequence)+1)}|{()}
            for prefix in prefixes:
                serial+=1; identifier=str(serial)
                state=client.command(op='start',id=identifier,domain='bounded',max_tokens=tokens,max_value_bytes=byte_limit)
                for token in prefix:
                    state=client.command(op='accept',id=identifier,token=token,position=state['position'],generation=state['generation'])
                expected=sorted({sequence[len(prefix)] for sequence in completions if len(sequence)>len(prefix) and sequence[:len(prefix)]==prefix})
                self.assertEqual(state['allowed'],expected,(tokens,byte_limit,prefix,state))
                client.command(op='cancel',id=identifier,generation=state['generation'])

    def test_invalid_bounds_and_unicode_are_rejected(self):
        client,eos=self.client([b'"\xed\xa0\x80"',b'"\xc0\x80"',b'"\xf4\x90\x80\x80"',b'"a"'])
        result=client.command(op='compile',id='good',spec=dict(kind='string',min_chars=1,max_chars=1,max_value_bytes=12))
        self.assertEqual(result['status'],'compiled')
        self.assertEqual(client.command(op='start',id='one',domain='good',max_tokens=2)['allowed'],[3])
        for lo,hi in [(2,1),(-1,1),(1,-1)]:
            self.assertEqual(client.command(op='compile',id=f'bad{lo}-{hi}',spec=dict(kind='string',min_chars=lo,max_chars=hi,max_value_bytes=12))['status'],'error')

    def test_upper_bound_frontiers_against_exhaustive_token_sequences(self):
        # Includes composite-only completions: choosing the fewest additional
        # characters is not always the cheapest completion in model tokens.
        vocabularies=[
            [b'"',b'a',b'"a',b'a"',b'""'],
            [b'"\\',b'n',b'nab"',b'"',b'a"'],
            [b'"\xc3',b'\xa9',b'\xa9a"',b'"'],
        ]
        serial=0
        for vocabulary in vocabularies:
            client,eos=self.client(vocabulary)
            for hi in [0,1,2,3]:
                domain=str(hi)
                self.assertEqual(client.command(op='compile',id=domain,spec=dict(kind='string',min_chars=0,max_chars=hi,max_value_bytes=10))['status'],'compiled')
                for tokens,byte_limit in [(2,10),(3,10),(5,3),(5,6)]:
                    completions=[]
                    for size in range(tokens):
                        for sequence in itertools.product(range(eos),repeat=size):
                            wire=b''.join(vocabulary[i] for i in sequence)
                            try: value=json.loads(wire.decode('utf-8'))
                            except (ValueError,UnicodeError): continue
                            if isinstance(value,str) and len(value)<=hi and len(wire)<=byte_limit and json.dumps(value,ensure_ascii=False).encode()==wire:
                                completions.append(sequence+(eos,))
                    prefixes={sequence[:i] for sequence in completions for i in range(len(sequence)+1)}|{()}
                    for prefix in prefixes:
                        serial+=1; identifier=str(serial)
                        state=client.command(op='start',id=identifier,domain=domain,max_tokens=tokens,max_value_bytes=byte_limit)
                        for token in prefix:
                            state=client.command(op='accept',id=identifier,token=token,position=state['position'],generation=state['generation'])
                        expected=sorted({sequence[len(prefix)] for sequence in completions if len(sequence)>len(prefix) and sequence[:len(prefix)]==prefix})
                        self.assertEqual(state['allowed'],expected,(vocabulary,hi,tokens,byte_limit,prefix,state))
                        client.command(op='cancel',id=identifier,generation=state['generation'])

    def test_large_upper_bound_and_exact_boundary(self):
        client,eos=self.client([b'"',b'a'*1000,b'a'])
        self.assertEqual(client.command(op='compile',id='large',spec=dict(kind='string',max_chars=2000,max_value_bytes=8192))['status'],'compiled')
        state=client.command(op='start',id='s',domain='large',max_tokens=7)
        for token in [0,1,1]:
            state=client.command(op='accept',id='s',token=token,position=state['position'],generation=state['generation'])
        self.assertEqual(state['allowed'],[0])
        for token in [0,eos]:
            state=client.command(op='accept',id='s',token=token,position=state['position'],generation=state['generation'])
        self.assertEqual(state['status'],'complete')
        self.assertEqual(len(json.loads(state['wire'])),2000)
