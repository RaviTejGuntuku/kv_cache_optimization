"""Boundary assertions are resolved on scalar neighbors before wire encoding."""
import itertools
import json
import subprocess
import unittest
from implementation.tests import test_regular_language as regex
from implementation.tests import test_finite as finite
from implementation.schema_validation import ECMA_SEARCH_JS


class WordBoundaryTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile
    accepts=regex.RegexTests.accepts

    def test_ecmascript_oracle_for_assertions_groups_and_unicode(self):
        patterns=[r'\b',r'\B',r'\bcat\b',r'\Bcat\B',r'^\b',r'\b$',r'^\B$',
                  r'^\b\w+\b$',r'\b(a|b)+\b',r'(\b|a)b',r'(\b)*',r'(\B)+',
                  r'^a\Bb$',r'^a\bb$',r'\b\B',r'\B\B',r'\b\b',
                  r'(a\b|\Bb)',r'\bé\b',r'\Bé\B',r'\b.\b',r'[\b]\b',
                  r'^a|b$',r'(^a|b$)',r'^a$|^b$',r'a^b',r'a$b',r'^^$',
                  r'(^|x)a',r'a($|x)',r'(^\b|\Bb$)',r'(^)*',r'($)+',
                  r'^$|^([a-z][a-zA-Z0-9]*\.)?[A-Z][A-Z0-9_]*(\[[0-9]+\])?$']
        values=[''.join(xs) for n in range(4) for xs in itertools.product(['a','b','0','_',' ','é','😀'],repeat=n)]
        values += ['cat',' cat ','cats','scat','scats','écaté','cat\n','\ncat','a\nb','\bcat','\tcat','K','ſ','PORT','node.PORT','PORT[0]','node.PORT[12]','PORTx','a.PORT','PORT\n']
        code=ECMA_SEARCH_JS+'const fs=require("fs");const x=JSON.parse(fs.readFileSync(0,"utf8"));console.log(JSON.stringify(x.patterns.map(p=>x.values.map(v=>ecmaSearch(p,v)))));'
        oracle=json.loads(subprocess.check_output(['node','-e',code],input=json.dumps(dict(patterns=patterns,values=values)).encode()))
        for pattern,expected in zip(patterns,oracle):
            for low,high in [(0,None),(1,2)]:
                schema=dict(type='string',pattern=pattern,minLength=low)
                if high is not None:schema['maxLength']=high
                result=self.compile(schema)
                expected_limited=[valid and len(value)>=low and (high is None or len(value)<=high)
                                  for value,valid in zip(values,expected)]
                if result['status']=='error':
                    self.assertEqual(result['code'],'UNSATISFIABLE_SCHEMA',result)
                    self.assertFalse(any(expected_limited),(pattern,low,high));continue
                plan=result['artifact']['plan']
                for value,valid in zip(values,expected_limited):
                    self.assertEqual(self.accepts(plan,value),valid,(pattern,low,high,repr(value)))

    def test_runtime_masks_and_completion_budgets(self):
        schema={'type':'string','pattern':r'\bcat\b'}
        self.assertEqual(self.compile(schema,4)['code'],'NO_INSTANCE_WITHIN_LIMITS')
        artifact=self.compile(schema,20)['artifact']
        for value,valid in [('cat',True),(' cat ',True),('écaté',True),('cats',False),('scat',False),('a cat b',True)]:
            result=self.call(finite.RUNTIME,artifact,[value])
            self.assertEqual(result['status']=='success',valid,(value,result))

    def test_direct_quantification_rejected_but_group_assertions_allowed(self):
        for pattern in [r'\b*',r'\B+',r'\b?',r'\B{1,2}',r'^*',r'$+',r'^?']:
            self.assertEqual(self.compile({'type':'string','pattern':pattern})['code'],'INVALID_SCHEMA')
        self.assertEqual(self.compile({'type':'string','pattern':r'(\b)*'})['status'],'compiled')

    def test_token_masks_preserve_every_budgeted_completion(self):
        from implementation.mask_client import MaskClient
        plan=self.compile(dict(type='string',pattern=r'\ba\b',maxLength=2))['artifact']['plan']
        vocab=['"','a','b',' ','"a','a"','EOS'];eos=6
        path=self.path/'vocab.json';path.write_text(json.dumps(dict(vocabulary=vocab,eos_id=eos)))
        with MaskClient(path) as client:
            client.command(op='compile',id='boundary',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=4))
            serial=0
            for budget,limit in [(2,4),(4,3),(5,4)]:
                accepted=[]
                for n in range(budget):
                    for seq in itertools.product(range(eos),repeat=n):
                        wire=''.join(vocab[t] for t in seq)
                        if wire in ['"a"','" a"','"a "'] and len(wire)<=limit:
                            accepted.append(seq+(eos,))
                prefixes={seq[:n] for seq in accepted for n in range(len(seq)+1)}|{()}
                for prefix in prefixes:
                    serial+=1;name=str(serial)
                    state=client.command(op='start',id=name,domain='boundary',max_tokens=budget,max_value_bytes=limit)
                    for token in prefix:
                        state=client.command(op='accept',id=name,token=token,position=state['position'],generation=state['generation'])
                    expected=sorted({seq[len(prefix)] for seq in accepted if len(seq)>len(prefix) and seq[:len(prefix)]==prefix})
                    self.assertEqual(state['allowed'],expected,(budget,limit,prefix))
                    client.command(op='cancel',id=name,generation=state['generation'])

    def test_contains_and_key_filters_use_boundary_language(self):
        from implementation.probe_generation import probe
        cases=[({'type':'array','items':{'type':'string'},'contains':{'pattern':r'\bcat\b'},
                 'minItems':2,'maxItems':2,'minContains':1,'maxContains':1},
                [(['cat','cats'],True),(['cats','scat'],False),(['cat',' cat '],False)]),
               ({'type':'object','propertyNames':{'pattern':r'\bfoo\b'},'additionalProperties':{'type':'boolean'}},
                [({'foo':True},True),({'x-foo':False},True),({'foobar':True},False)])]
        for schema,values in cases:
            case=dict(id='boundary-composition',schema=schema,task='',source='',max_output_bytes=100)
            for value,expected in values:
                self.assertEqual(probe(case,value)['accepted_value'],expected,(schema,value))
