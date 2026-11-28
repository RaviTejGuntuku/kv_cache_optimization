"""ECMAScript oracle for regex semantics, plus exhaustive token-budget checks."""
import itertools
import json
import subprocess
import unittest
from implementation.tests import test_finite as finite
from implementation.mask_client import MaskClient

class RegexTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def accepts(self,plan,value):
        q=0
        for c in json.dumps(value,ensure_ascii=False,separators=(',',':')).encode():
            if c>=len(plan['transitions'][q]):return False
            q=plan['transitions'][q][c]
            if q<0:return False
        return plan['accepting'][q]

    def test_ecmascript_language_and_length_intersection(self):
        patterns=['^a*$','^(a|bb)+$','^[ab]{1,3}$','^(?:a?b){0,2}$',r'^\d{1,2}$',
                  r'^[a\-]{1,2}$',r'^["\\\n]*$',r'^a+?$','^()$','^[a-b]?a$']
        values=[''.join(v) for n in range(4) for v in itertools.product(['a','b','0','-','\n','"','\\'],repeat=n)]+['é','a\n']
        code='const fs=require("fs");const x=JSON.parse(fs.readFileSync(0,"utf8"));console.log(JSON.stringify(x.patterns.map(p=>x.values.map(v=>new RegExp(p,"u").test(v)))));'
        oracle=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(dict(patterns=patterns,values=values)).encode()))
        for index,pattern in enumerate(patterns):
            for lo,hi in [(0,None),(1,2)]:
                schema=dict(type='string',pattern=pattern,minLength=lo)
                if hi is not None:schema['maxLength']=hi
                result=self.compile(schema)
                expected=[yes and len(v)>=lo and (hi is None or len(v)<=hi) for yes,v in zip(oracle[index],values)]
                if result['status']=='error':
                    self.assertFalse(any(expected),(schema,result));continue
                plan=result['artifact']['plan']
                self.assertEqual([self.accepts(plan,v) for v in values],expected,schema)
                for value,valid in [('a',expected[values.index('a')]),('a\n',expected[values.index('a\n')])]:
                    response=self.call(finite.RUNTIME,result['artifact'],[value])
                    self.assertEqual(response['status']=='success',valid,(schema,value,response))

    def test_wildcard_and_complement_unicode_oracle(self):
        patterns=['^.$','^.*$',r'^[^:]{1,2}$',r'^[^a-z]$',r'^[^]$',
                  r'^(a|[^a]){1,2}$',r'^(.+)/(.+)$',
                  r'^([^:]+:[a-fA-F0-9]+|[a-fA-F0-9]{32})$']
        points=[0,8,9,10,13,31,34,47,58,92,97,127,128,0x7ff,0x800,
                0x2028,0x2029,0xd7ff,0xe000,0xffff,0x10000,0x10ffff]
        values=['','text/csv','sha256:ab12','abc:',':ab','a/b/c',
                'f'*32,'g'*32]+[chr(c) for c in points]
        values += [a+b for a in ['a',':','😀','\n'] for b in ['b',':','😀','\r']]
        code='const fs=require("fs");const x=JSON.parse(fs.readFileSync(0,"utf8"));console.log(JSON.stringify(x.patterns.map(p=>x.values.map(v=>new RegExp(p,"u").test(v)))));'
        oracle=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(dict(patterns=patterns,values=values)).encode()))
        for pattern,expected in zip(patterns,oracle):
            compiled=self.compile(dict(type='string',pattern=pattern))
            self.assertEqual(compiled['status'],'compiled',compiled)
            plan=compiled['artifact']['plan']
            for value,valid in zip(values,expected):
                self.assertEqual(self.accepts(plan,value),valid,(pattern,repr(value)))
        compiled=self.compile(dict(type='string',pattern='^[^:]+$',minLength=2,maxLength=2))
        for value,valid in [('😀a',True),('😀',False),('😀aa',False),('😀:',False)]:
            response=self.call(finite.RUNTIME,compiled['artifact'],[value])
            self.assertEqual(response['status']=='success',valid,(value,response))

    def test_unicode_literals_and_complement_class_algebra(self):
        patterns=[r'^\D{1,2}$',r'^\W$',r'^\S$',r'^[a\D]$',r'^[0\D]$',
                  r'^[^\D]$',r'^[\D\W]$',r'^[^\D\W]$',r'^[\s\S]$',
                  r'^[^\s\S]$',r'^[\b]$',r'^[^\b]$',
                  '^é+$','^[é-ê]$','^[😀-😁]$','^😀é?$','é','^[^é😀]$',
                  '^\ufeff$','^\U0010ffff$','^[\ud7ff-\ue000]$']
        points=[0,8,9,10,13,32,48,49,57,58,65,90,95,97,122,127,128,
                0xa0,0x1680,0x2000,0x2028,0x2029,0x202f,0x205f,0x3000,
                0xfeff,0x7ff,0x800,0xd7ff,0xe000,0xffff,0x10000,0x10ffff]
        values=['','é','ê','è','😀','😁','😂','😀é','éé','aéz','é\n','abc']
        values += [chr(c) for c in points]
        values += [a+b for a in ['é','😀','a','0','\n'] for b in ['é','😀','a','0']]
        code='const fs=require("fs");const x=JSON.parse(fs.readFileSync(0,"utf8"));console.log(JSON.stringify(x.patterns.map(p=>x.values.map(v=>new RegExp(p,"u").test(v)))));'
        oracle=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(dict(patterns=patterns,values=values)).encode()))
        for pattern,expected in zip(patterns,oracle):
            result=self.compile(dict(type='string',pattern=pattern))
            if not any(expected):
                self.assertEqual(result['code'],'UNSATISFIABLE_SCHEMA',result)
                continue
            self.assertEqual(result['status'],'compiled',result)
            plan=result['artifact']['plan']
            for value,valid in zip(values,expected):
                self.assertEqual(self.accepts(plan,value),valid,(pattern,repr(value)))
        for pattern in [r'^[a-\D]$',r'^[\W-z]$','^[ê-é]$']:
            self.assertEqual(self.compile(dict(type='string',pattern=pattern))['code'],'INVALID_SCHEMA')
        for pattern in [r'\p{Letter}']:
            self.assertEqual(self.compile(dict(type='string',pattern=pattern))['code'],'CONSTRUCTION_UNAVAILABLE')

    def test_unicode_literal_native_completion_and_byte_limits(self):
        schema=dict(type='string',pattern='^[é😀]$',minLength=1,maxLength=1)
        self.assertEqual(self.compile(schema,3)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        for limit in [4,5,6]:
            artifact=self.compile(schema,limit)['artifact']
            for value in ['é','😀','e','éé']:
                result=self.call(finite.RUNTIME,artifact,[value])
                self.assertEqual(result['status']=='success',
                                 value in ['é','😀'] and len(json.dumps(value,ensure_ascii=False).encode())<=limit,
                                 (limit,value,result))

    def test_wildcard_utf8_wire_excludes_malformed_scalars(self):
        plan=self.compile(dict(type='string',pattern='^[^]$'))['artifact']['plan']
        def accepts_wire(wire):
            q=0
            for byte in wire:
                q=plan['transitions'][q][byte]
                if q<0:return False
            return plan['accepting'][q]
        for payload in [b'\xc0\x80',b'\xed\xa0\x80',b'\xf4\x90\x80\x80',b'\x80',b'\xe0\x80\x80']:
            self.assertFalse(accepts_wire(b'"'+payload+b'"'),payload)
        for value in ['😀','\u0800','\ud7ff','\ue000','\U0010ffff']:
            self.assertTrue(self.accepts(plan,value),repr(value))

    def test_complement_native_mask_respects_utf8_and_byte_budget(self):
        plan=self.compile(dict(type='string',pattern='^[^:]$',maxLength=1))['artifact']['plan']
        path=self.path/'complement-vocab.json'
        path.write_text(json.dumps(dict(vocabulary=['"','😀',':','a','😀"','EOS'],eos_id=5)))
        with MaskClient(path) as client:
            self.assertEqual(client.command(op='compile',id='complement',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=6))['status'],'compiled')
            for limit in [3,5,6]:
                name=str(limit)
                state=client.command(op='start',id=name,domain='complement',max_tokens=4,max_value_bytes=limit)
                state=client.command(op='accept',id=name,token=0,position=state['position'],generation=state['generation'])
                self.assertNotIn(2,state['allowed'])
                self.assertIn(3,state['allowed'])
                self.assertEqual(1 in state['allowed'],limit==6)
                self.assertEqual(4 in state['allowed'],limit==6)

    def test_unanchored_search_and_single_anchors(self):
        patterns=['a','ab|cd','^a','a$','','^','$',r'a\$',r'^a\$',r'a\\$',
                  '[^:]+:',r'\d{2}',r'(a|b)$']
        values=['','a','ab','ba','aba','cd','XcdY','12','a12b','a$',
                'ba$tail','a\\','ba\\','😀a😀','\na\n','a\n','\na','x:y']
        code='const fs=require("fs");const x=JSON.parse(fs.readFileSync(0,"utf8"));console.log(JSON.stringify(x.patterns.map(p=>x.values.map(v=>new RegExp(p,"u").test(v)))));'
        oracle=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(dict(patterns=patterns,values=values)).encode()))
        for pattern,expected in zip(patterns,oracle):
            for upper in [None,2]:
                schema=dict(type='string',pattern=pattern)
                if upper is not None:schema['maxLength']=upper
                compiled=self.compile(schema)
                self.assertEqual(compiled['status'],'compiled',compiled)
                for value,valid in zip(values,expected):
                    self.assertEqual(self.accepts(compiled['artifact']['plan'],value),valid and (upper is None or len(value)<=upper),(pattern,repr(value),upper))
        artifact=self.compile(dict(type='string',pattern='cat',maxLength=5))['artifact']
        for value,valid in [('cat',True),('a cat',True),('cat\n',True),('dog',False),('xxcatx',False)]:
            self.assertEqual(self.call(finite.RUNTIME,artifact,[value])['status']=='success',valid)

    def test_internal_anchors_and_original_patterns(self):
        self.assertEqual(self.compile(dict(type='string',pattern='^a|b$'))['status'],'compiled')
        for pattern in ['a^b', 'a$b']:
            self.assertEqual(self.compile(dict(type='string',pattern=pattern))['code'],'UNSATISFIABLE_SCHEMA')
        for pattern in ['^[z-a]$','^a{3,2}$','^(a$','^a**$']:
            self.assertEqual(self.compile(dict(type='string',pattern=pattern))['code'],'INVALID_SCHEMA')
        self.assertEqual(self.compile(dict(type='string',pattern='^[]$'))['code'],'UNSATISFIABLE_SCHEMA')
        schema=dict(type='string',pattern=r'^FR-\d{4}[A-Z]$')
        self.assertEqual(self.compile(schema,9)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        result=self.compile(schema,10)
        self.assertEqual(result['artifact']['plan']['min_bytes'],10)
        self.assertEqual(self.call(finite.RUNTIME,result['artifact'],['FR-1234A'])['value'],'FR-1234A')
        self.assertEqual(self.call(finite.RUNTIME,result['artifact'],['FR-123A'])['code'],'MODEL_OUTPUT_INVALID')

    def test_all_token_continuations_have_budgeted_completion(self):
        plan=self.compile(dict(type='string',pattern='^[ab]{1,2}$'))['artifact']['plan']
        vocab=['"','a','b','"a','ab','b"','EOS'];eos=6
        path=self.path/'vocab.json';path.write_text(json.dumps(dict(vocabulary=vocab,eos_id=eos)))
        with MaskClient(path) as client:
            self.assertEqual(client.command(op='compile',id='regex',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=8))['status'],'compiled')
            serial=0
            for budget,byte_limit in [(1,4),(3,3),(4,4),(5,4),(6,2)]:
                accepted=[]
                for n in range(budget):
                    for seq in itertools.product(range(eos),repeat=n):
                        wire=''.join(vocab[t] for t in seq)
                        if len(wire)<=byte_limit and wire in ['"a"','"b"','"aa"','"ab"','"ba"','"bb"']:accepted.append(seq+(eos,))
                prefixes={s[:i] for s in accepted for i in range(len(s)+1)}|{()}
                for prefix in prefixes:
                    serial+=1;id=str(serial)
                    state=client.command(op='start',id=id,domain='regex',max_tokens=budget,max_value_bytes=byte_limit)
                    for token in prefix:
                        state=client.command(op='accept',id=id,token=token,position=state['position'],generation=state['generation'])
                    expected=sorted({s[len(prefix)] for s in accepted if len(s)>len(prefix) and s[:len(prefix)]==prefix})
                    self.assertEqual(state['allowed'],expected,(budget,byte_limit,prefix,state))
                    client.command(op='cancel',id=id,generation=state['generation'])

    def test_finite_predicate_intersections(self):
        schema={'type':'array','items':{'enum':['red','blue',None]},'minItems':2,'maxItems':2,
                'contains':{'type':'string','pattern':'^r[a-z]+$'},'minContains':1,'maxContains':1}
        from implementation.probe_generation import probe
        case=dict(id='pattern-match',schema=schema,task='Colors',source='',max_output_bytes=100)
        self.assertTrue(probe(case,['red',None])['accepted_value'])
        self.assertTrue(probe(case,['blue','red'])['accepted_value'])
        self.assertFalse(probe(case,['red','red'])['accepted_value'])
        result=self.compile({'enum':['a','b',True,None],'pattern':'^a$'})
        self.assertEqual(result['artifact']['plan']['values'],['a',True,None])

    def test_ecmascript_whitespace_unicode_and_character_lengths(self):
        points=list(range(0x21))+[0x85,0xa0,0x1680,0x180e,*range(0x2000,0x200c),0x2028,0x2029,0x202f,0x205f,0x3000,0xfeff]
        values=[chr(c) for c in points]
        code='const fs=require("fs");const vs=JSON.parse(fs.readFileSync(0,"utf8"));console.log(JSON.stringify(vs.map(v=>/^\\s$/u.test(v))));'
        expected=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(values).encode()))
        compiled=self.compile(dict(type='string',pattern=r'^\s$',minLength=1,maxLength=1))
        self.assertEqual(compiled['status'],'compiled',compiled)
        self.assertEqual([self.accepts(compiled['artifact']['plan'],v) for v in values],expected)
        for value,valid in [('\u00a0',True),('\ufeff',True),('\u0085',False),('\u2000\u2000',False)]:
            result=self.call(finite.RUNTIME,compiled['artifact'],[value])
            self.assertEqual(result['status']=='success',valid,(value,result))
        schema=dict(type='string',pattern=r'^[A-Za-z\s]{3,50}$')
        result=self.compile(schema)
        self.assertTrue(self.accepts(result['artifact']['plan'],'Raw\u202fMilk'))
        self.assertFalse(self.accepts(result['artifact']['plan'],'Raw1Milk'))

    def test_independent_validator_uses_ecmascript_character_classes(self):
        from implementation.schema_validation import validator_for
        whitespace=validator_for(dict(type='string',pattern=r'^\s$'))
        self.assertTrue(whitespace.is_valid('\ufeff'))
        self.assertFalse(whitespace.is_valid('\u0085'))
        digit=validator_for(dict(type='string',pattern=r'^\d$'))
        self.assertFalse(digit.is_valid('\u0661'))
        self.assertTrue(digit.is_valid('1'))

    def test_unicode_whitespace_native_mask_counts_utf8_bytes(self):
        plan=self.compile(dict(type='string',pattern=r'^\s$',minLength=1,maxLength=1))['artifact']['plan']
        path=self.path/'unicode-vocab.json'
        path.write_text(json.dumps(dict(vocabulary=['"','\u3000',' ','EOS'],eos_id=3)))
        with MaskClient(path) as client:
            compiled=client.command(op='compile',id='unicode',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=5))
            self.assertEqual(compiled['status'],'compiled')
            for limit in [4,5]:
                name=str(limit)
                state=client.command(op='start',id=name,domain='unicode',max_tokens=4,max_value_bytes=limit)
                state=client.command(op='accept',id=name,token=0,position=state['position'],generation=state['generation'])
                self.assertEqual(1 in state['allowed'],limit==5)
                self.assertIn(2,state['allowed'])

    def test_exact_maximum_wire_length_and_runtime_handoff(self):
        cases=[(r'^[a\n]{1,2}$',None,6),(r'^\s{1,2}$',None,14),('^a*$',None,None),('^a*$',3,5)]
        for pattern,length,expected in cases:
            schema=dict(type='string',pattern=pattern)
            if length is not None:schema['maxLength']=length
            artifact=self.compile(schema)['artifact']
            self.assertEqual(artifact['plan']['max_bytes'],expected)
            decision=self.call(finite.RUNTIME,artifact,[])
            self.assertEqual(decision.get('domain_max_bytes'),expected)
            if expected is not None:self.assertEqual(decision['max_value_bytes'],expected)
        artifact=self.compile(dict(type='string',pattern='^[a]{1,5}$'),4)['artifact']
        decision=self.call(finite.RUNTIME,artifact,[])
        self.assertEqual(decision['domain_max_bytes'],7)
        self.assertEqual(decision['max_value_bytes'],4)

    def test_minimization_ignores_dead_cycles_without_losing_live_values(self):
        artifact=self.compile(dict(type='string',pattern='^(a|b*[])$'))['artifact']
        self.assertEqual(artifact['plan']['max_bytes'],3)
        self.assertTrue(self.accepts(artifact['plan'],'a'))
        self.assertFalse(self.accepts(artifact['plan'],'b'))

    def test_shared_token_prefixes_preserve_duplicate_ids_and_budgets(self):
        plan=self.compile(dict(type='string',pattern='^a{1,2}b$'))['artifact']['plan']
        vocab=['"a','"a','b"','ab"','"ab"','"aab"','"ax"','EOS','']
        path=self.path/'prefix-vocab.json'
        path.write_text(json.dumps(dict(vocabulary=vocab,eos_id=7)))
        with MaskClient(path) as client:
            self.assertEqual(client.command(op='compile',id='prefix',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=5))['status'],'compiled')
            for budget,expected in [(4,[0,1,4]),(5,[0,1,4,5])]:
                state=client.command(op='start',id='case'+str(budget),domain='prefix',max_tokens=3,max_value_bytes=budget)
                self.assertEqual(state['allowed'],expected)
                def accept(token):
                    nonlocal state
                    state=client.command(op='accept',id='case'+str(budget),token=token,position=state['position'],generation=state['generation'])
                accept(1)
                self.assertEqual(state['allowed'],[2] if budget==4 else [2,3])
                accept(2)
                self.assertEqual(state['allowed'],[7])
                accept(7)
                self.assertEqual(state['status'],'complete')
