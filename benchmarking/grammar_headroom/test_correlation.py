import unittest
from benchmarking.grammar_headroom.correlation_parser import observe

S={'type':'object','required':['a','b'],'properties':{'a':{'type':'number'},'b':{'type':'array','items':{'type':'number'}}},'additionalProperties':False}
class ObserverTests(unittest.TestCase):
 def test_live_number(self):
  o=observe('{"a":1',S)
  self.assertEqual(o['schema_state']['required_names'],['b'])
  n=next(x for x in o['productions'] if x['id']=='value:5');self.assertFalse(n['complete'])
 def test_completion(self):
  o=observe('{"a":1,',S)
  self.assertTrue(next(x for x in o['productions'] if x['id']=='value:5')['complete'])
  self.assertEqual(o['parser']['state'],'key')
  self.assertIsNone(o['schema_state']['closure_allowed'])
 def test_nested(self):
  o=observe('{"a":1,"b":[2,',S);self.assertEqual(o['parser']['depth'],2)
  self.assertEqual(o['parser']['container'],'array')
 def test_complete(self):
  o=observe('{"a":1,"b":[2]}',S);self.assertEqual(o['parse_status'],'complete');self.assertEqual(o['parser']['depth'],0)
 def test_escape(self):
  self.assertEqual(observe('"abc\\u0',{})['parser']['state'],'unicode_escape')
 def test_duplicate(self):self.assertEqual(observe('{"a":1,"a":2}',S)['parse_status'],'dead')
 def test_terminal_owner(self):
  o=observe('{"a":1,',S);roles={x['role']:x['production_id'].split(':')[0] for x in o['terminals']}
  self.assertEqual(roles['key'],'member');self.assertEqual(roles[','],'members');self.assertEqual(roles['number'],'value')
 def test_branches(self):
  s={'anyOf':[{'const':12},{'const':14}]}
  self.assertEqual(observe('1',s)['schema_state']['branch_candidates'],2)
 def test_pending(self):self.assertEqual(observe('{"a":',S)['parse_status'],'viable_incomplete')
if __name__=='__main__':unittest.main()
