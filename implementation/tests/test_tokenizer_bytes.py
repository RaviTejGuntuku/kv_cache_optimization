import unittest
from implementation.tokenizer_bytes import byte_vocabulary


class TokenizerBytes(unittest.TestCase):
    def test_bytelevel_decoding_and_added_tokens(self):
        t={'model':{'type':'BPE','vocab':{'0':0,'Ġ1':1,'Ã':2,'©':3,'Ā':4}},
           'decoder':{'type':'ByteLevel'},'added_tokens':[
               {'id':5,'content':'EOS','special':True},
               {'id':6,'content':'<tool_call>','special':False}]}
        vocab,eos=byte_vocabulary(t,{'eos_token':'EOS'})
        self.assertEqual(eos,5)
        self.assertEqual(vocab,[b'0',b' 1',b'\xc3',b'\xa9',b'\0',b'',b'<tool_call>'])
        t['decoder']['type']='ByteFallback'
        with self.assertRaises(ValueError): byte_vocabulary(t,{'eos_token':'EOS'})
