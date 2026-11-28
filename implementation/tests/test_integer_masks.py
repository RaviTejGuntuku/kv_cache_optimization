import itertools
from decimal import Decimal
import re
import unittest
from implementation.tests import test_number_masks as number

class IntegerMasks(unittest.TestCase):
    call=number.NumberMasks.call

    def test_integer_wire_language_and_completion(self):
        vocab=['0','1','-','e','+','1e','1.0','1e-1','EOS'];eos=8
        pattern=re.compile(r'-?(?:0|[1-9][0-9]*)(?:[eE]\+?[0-9]+)?\Z')
        for limit,budget in [(1,2),(3,3),(4,4)]:
            accepted=[]
            for n in range(budget):
                for seq in itertools.product(range(eos),repeat=n):
                    wire=''.join(vocab[i] for i in seq)
                    if len(wire)<=limit and pattern.fullmatch(wire):
                        self.assertEqual(Decimal(wire)%1,0)
                        accepted.append(seq+(eos,))
            prefixes={s[:i] for s in accepted for i in range(len(s)+1)}|{()}
            for prefix in prefixes:
                expected=sorted({s[len(prefix)] for s in accepted if s[:len(prefix)]==prefix and len(s)>len(prefix)})
                result=self.call(vocab,eos,budget,limit,list(prefix),integer=True)
                self.assertEqual(result['allowed'],expected,(prefix,result))

    def test_large_exact_integer_and_exponent_dead_end(self):
        vocab=['-','9007199254740993','e+','99','EOS'];eos=4
        result=self.call(vocab,eos,5,30,[0,1,2,3,eos],integer=True)
        self.assertEqual(result['wire'],'-9007199254740993e+99')
        self.assertNotIn(2,self.call(vocab,eos,3,30,[1],integer=True)['allowed'])
