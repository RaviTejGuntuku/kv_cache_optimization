import unittest
import torch
import xgrammar as xg
from benchmarking.grammar_headroom.constraints import XGrammarConstraint


class ConstraintTests(unittest.TestCase):
    def test_mask_blocks_wrong_property_and_requires_value_type(self):
        # Byte vocabulary makes rejection locations explicit without network assets.
        vocab=[bytes([i]) for i in range(128)]+[b'<eos>']
        info=xg.TokenizerInfo(vocab, vocab_type=xg.VocabType.RAW, stop_token_ids=[128])
        compiled=xg.GrammarCompiler(info).compile_json_schema(
            {'type':'object','properties':{'x':{'type':'integer'}},
             'required':['x'],'additionalProperties':False},strict_mode=False)
        constraint=XGrammarConstraint(compiled,129)
        for text,blocked in [('{"','y'),('x":','"'),('1}',None)]:
            for token in text.encode():
                logits=torch.zeros((1,129));constraint.mask(logits)
                self.assertTrue(torch.isfinite(logits[0,token]))
                constraint.accept(token)
            if blocked:
                logits=torch.zeros((1,129));constraint.mask(logits)
                self.assertTrue(torch.isneginf(logits[0,ord(blocked)]))
        logits=torch.zeros((1,129));constraint.mask(logits)
        self.assertTrue(torch.isfinite(logits[0,128]))
        constraint.accept(128)

    def test_array_cardinality_enum_and_local_reference(self):
        vocab=[bytes([i]) for i in range(128)]+[b'<eos>']
        info=xg.TokenizerInfo(vocab,vocab_type=xg.VocabType.RAW,stop_token_ids=[128])
        schema={'type':'array','minItems':2,'maxItems':2,
                'items':{'$ref':'#/$defs/value'},'$defs':{'value':{'enum':['a','b']}}}
        compiled=xg.GrammarCompiler(info).compile_json_schema(schema,strict_mode=False)
        for text,expected in [('["a","b"]',True),('["a"]',False),
                              ('["a","b","a"]',False),('["a","c"]',False)]:
            c=XGrammarConstraint(compiled,129)
            accepted=True
            for token in [*text.encode(),128]:
                logits=torch.zeros((1,129));c.mask(logits)
                if not torch.isfinite(logits[0,token]):accepted=False;break
                c.accept(token)
            self.assertEqual(accepted,expected,text)


if __name__=='__main__':unittest.main()
