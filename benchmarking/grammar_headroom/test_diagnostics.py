import unittest
from benchmarking.grammar_headroom.diagnostics import diagnose,attach_emission_steps

class DiagnosticsTests(unittest.TestCase):
    def test_required_and_type_locations(self):
        s={'type':'object','required':['a'],'properties':{'b':{'type':'integer'}}}
        text='{"b":"hi"}'
        r=diagnose(text,'eos',s)
        self.assertEqual(r['outcome'],'wrong_result')
        errors={d['keyword']:d for d in r['diagnostics']}
        self.assertEqual(errors['required']['source']['char_start'],len(text)-1)
        self.assertEqual(errors['required']['source']['char_end'],len(text)-1)
        d=errors['type'];self.assertEqual(text[d['source']['char_start']:d['source']['char_end']],'"hi"')
        self.assertEqual(d['schema_pointer'],'/properties/b/type')
    def test_syntax_eos_vs_deadline(self):
        for text in ['{','"a\\q"','NaN','{"x":1,}']:
            self.assertEqual(diagnose(text,'eos',{})['outcome'],'syntactic_failure')
            self.assertEqual(diagnose(text,'deadline',{})['outcome'],'infrastructure_failure')
    def test_wrappers_and_no_repair(self):
        for text in ['```json\n{}\n```','Here is JSON: {}','{} explanation']:
            self.assertEqual(diagnose(text,'eos',{})['outcome'],'output_contract_failure')
        self.assertEqual(diagnose('{broken: {}}','eos',{})['outcome'],'syntactic_failure')
    def test_duplicates_unicode_and_combinator(self):
        text='{"😀":1,"😀":"bad"}'
        r=diagnose(text,'eos',{'properties':{'😀':{'type':'integer'}}})
        d=r['diagnostics'][0];self.assertEqual(text[d['source']['char_start']:d['source']['char_end']],'"bad"')
        self.assertGreater(d['source']['byte_start'],d['source']['utf16_start'])
        r=diagnose('[1,1]','eos',{'uniqueItems':True})
        self.assertEqual(r['diagnostics'][0]['source']['char_start'],3)
        self.assertEqual(r['diagnostics'][0]['related'][0]['char_start'],1)
        r=diagnose('false','eos',{'oneOf':[{'type':'string'},{'type':'integer'}]})
        self.assertEqual(len(r['diagnostics'][0]['children']),2)
    def test_final_emission_is_not_detection(self):
        r=diagnose('"😀"','eos',{'const':'other'})
        attach_emission_steps(r,'"😀"',[(0,''),(1,'"'),(2,'"�'),(3,'"😀'),(4,'"😀"')])
        d=r['diagnostics'][0]
        self.assertEqual(d['emission_steps'],[1,3,4])
        self.assertIsNone(d['earliest_proven_invalid_step'])

if __name__=='__main__':unittest.main()
