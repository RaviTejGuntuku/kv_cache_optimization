"""Exhaustive small-word oracle for request-local DFA exclusions and budgets."""
from functools import lru_cache
import itertools
import json
import unittest
from implementation.tests import test_regular_language as regular
from implementation.mask_client import MaskClient


class ExcludedDfaTests(unittest.TestCase):
    setUp=regular.RegexTests.setUp
    call=regular.RegexTests.call
    compile=regular.RegexTests.compile

    def test_all_exclusion_subsets_and_budgeted_token_paths(self):
        plan=self.compile({'type':'string','pattern':'^(a|ab|b)$'})['artifact']['plan']
        vocabulary=['"','a','b','"a','a"','b"','"a"','"ab"','"b"','EOS']
        words=['"a"','"ab"','"b"'];eos=9
        path=self.path/'vocab.json';path.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=eos)))
        with MaskClient(path) as client:
            self.assertEqual(client.command(op='compile',id='base',spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=4))['status'],'compiled')
            serial=0
            for excluded_count in range(4):
                for excluded in itertools.combinations(words,excluded_count):
                    for byte_budget in [3,4]:
                        allowed_words=set(words)-set(excluded)
                        allowed_words={word for word in allowed_words if len(word)<=byte_budget}
                        @lru_cache(None)
                        def viable(prefix,tokens):
                            if tokens==0:return False
                            if prefix in allowed_words:return True  # EOS
                            if tokens==1 or not any(word.startswith(prefix) for word in allowed_words):return False
                            return any(viable(prefix+token,tokens-1) for token in vocabulary[:eos])
                        for token_budget in [1,2,3,4]:
                            pending=[[]]
                            while pending:
                                sequence=pending.pop();serial+=1;identity=str(serial)
                                state=client.command(op='start',id=identity,domain='base',max_tokens=token_budget,
                                                     max_value_bytes=byte_budget,excluded_wires=list(excluded)+['"outside"'])
                                for token in sequence:
                                    state=client.command(op='accept',id=identity,token=token,position=state['position'],generation=state['generation'])
                                prefix=''.join(vocabulary[token] for token in sequence)
                                remaining=token_budget-len(sequence)
                                expected=[token for token in range(eos) if viable(prefix+vocabulary[token],remaining-1)] if remaining>1 else []
                                if remaining>0 and prefix in allowed_words:expected.append(eos)
                                self.assertEqual(state['allowed'],expected,(excluded,byte_budget,token_budget,sequence,state))
                                for token in expected:
                                    if token!=eos:pending.append(sequence+[token])
                                client.command(op='cancel',id=identity,generation=state['generation'])
            # Exclusions cannot leak into another session sharing the base.
            unexcluded=client.command(op='start',id='clean',domain='base',max_tokens=2,max_value_bytes=4)
            self.assertEqual(unexcluded['allowed'],[6,7,8])
            for bad in [['"a"','"a"']]:
                error=client.command(op='start',id='bad',domain='base',max_tokens=3,excluded_wires=bad)
                self.assertEqual(error['status'],'error')

    def test_irrelevant_exclusions_preserve_budgeted_domain(self):
        plan=self.compile({'type':'string','pattern':'^(a|ab|b)$'})['artifact']['plan']
        vocabulary=['"a"','"ab"','"b"','"image"','EOS']
        path=self.path/'vocab.json';path.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=4)))
        with MaskClient(path) as client:
            for limit in [3,4]:
                domain=str(limit)
                client.command(op='compile',id=domain,spec=dict(kind='dfa',byte_dfa=plan,max_value_bytes=limit))
                for i,excluded in enumerate([['"image"'],['"a'],['not-json'],['"ab"'],['"image"','"a"']]):
                    state=client.command(op='start',id=f'{limit}-{i}',domain=domain,max_tokens=2,
                                         excluded_wires=excluded)
                    expected=[j for j,word in enumerate(vocabulary[:3]) if len(word)<=limit and word not in excluded]
                    self.assertEqual(state.get('allowed'),expected,state)
                    client.command(op='cancel',id=f'{limit}-{i}',generation=state['generation'])
