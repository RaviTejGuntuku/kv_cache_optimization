import unittest
from benchmarking.grammar_headroom.schema_grammar import compile_schema,observe

class SchemaGrammarTests(unittest.TestCase):
    def test_schema_specific_constraints(self):
        compiled,details=compile_schema({'type':'object','properties':{'state':{'enum':['on','off']}},'required':['state'],'additionalProperties':False})
        self.assertEqual(observe(compiled,'{"state":"on"}')['status'],'complete')
        for text in ['{}','{"state":"bad"}','{"other":1}']:
            self.assertEqual(observe(compiled,text)['status'],'rejected')
        self.assertFalse(details['exact_schema_equivalence'])
        self.assertIn('root ::=',details['ebnf'])

    def test_hex_length(self):
        compiled,_=compile_schema({'type':'string','pattern':'^[a-f0-9]{24}$'})
        self.assertEqual(observe(compiled,'"'+'a'*24+'"')['status'],'complete')
        for n in [22,40]:self.assertEqual(observe(compiled,'"'+'a'*n+'"')['status'],'rejected')

if __name__=='__main__':unittest.main()
