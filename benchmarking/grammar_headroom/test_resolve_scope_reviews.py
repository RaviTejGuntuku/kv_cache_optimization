import unittest
from jsonschema import Draft202012Validator
from .resolve_scope_reviews import resolve_graph, composition_result

class ReferenceReviewTests(unittest.TestCase):
    def parity(self, schema, instances):
        g=resolve_graph(schema,'test')
        self.assertEqual(g['errors'],[])
        for x in instances:
            self.assertEqual(Draft202012Validator(schema).is_valid(x),Draft202012Validator(g['normalized']).is_valid(x),repr(x))
        return g

    def test_embedded_resource(self):
        self.parity({'$id':'https://example.org/root','$defs':{'child':{'$id':'child','$defs':{'v':{'type':'string'}},'$ref':'#/$defs/v'}},'$ref':'child'},['x',1,{}])

    def test_empty_property_name(self):
        self.parity({'type':'object','properties':{'':{'type':'integer'}}},[{'':1},{'':'x'},{}])

    def test_boolean_ref_preserves_allof(self):
        for value in [True,False]:
            self.parity({'$defs':{'b':value},'$ref':'#/$defs/b','allOf':[{'type':'string'}]},['x',1])

    def test_source_wins_over_registered_id(self):
        g=resolve_graph({'$id':'https://json-schema.org/draft/2020-12/schema','$defs':{'myvalue':{'enum':['a']}},'$ref':'#/$defs/myvalue'},'test')
        self.assertEqual(g['errors'],[])
        self.assertTrue(Draft202012Validator(g['normalized']).is_valid('a'))
        self.assertFalse(Draft202012Validator(g['normalized']).is_valid('b'))

    def test_recursion_distinction(self):
        g=resolve_graph({'type':'object','properties':{'next':{'$ref':'#'}}},'test')
        self.assertTrue(g['recursive']);self.assertFalse(g['same_instance_cycles'])
        g=resolve_graph({'$ref':'#'},'test')
        self.assertTrue(g['same_instance_cycles'])

    def test_missing_reference(self):
        g=resolve_graph({'$ref':'https://example.org/missing'},'test')
        self.assertTrue(g['errors'])
        self.assertEqual(composition_result(g)['reason'],'missing_or_invalid_reference')

    def test_independent_child_choice(self):
        g=resolve_graph({'oneOf':[{'type':'string'},{'type':'object','properties':{'x':{'oneOf':[{'type':'string'},{'type':'integer'}]}}}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_type_split_then_object_presence_choice(self):
        g=resolve_graph({'oneOf':[{'type':'string'},{'type':'object','anyOf':[{'required':['type']},{'required':['url']}]}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_overlapping_anyof_with_descendant_choice(self):
        g=resolve_graph({'anyOf':[{'properties':{'x':{'anyOf':[{'type':'string'},{'type':'integer'}]}}},{'properties':{'x':{'type':'string'}}}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_overlapping_oneof_not_cleared(self):
        g=resolve_graph({'oneOf':[{'properties':{'x':{'anyOf':[{'type':'string'},{'type':'integer'}]}}},{'properties':{'x':{'type':'string'}}}]},'test')
        self.assertNotEqual(composition_result(g)['status'],'pass')

    def test_nested_union(self):
        g=resolve_graph({'anyOf':[{'anyOf':[{'type':'string'},{'type':'integer'}]},{'type':'boolean'}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_deterministic_conjunction(self):
        g=resolve_graph({'allOf':[{'properties':{'x':{'allOf':[{'type':'string'},{'minLength':2}]}}},{'properties':{'x':{'maxLength':4}}}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_inherited_tag_separates_nested_choices(self):
        g=resolve_graph({'type':'object','required':['kind'],'oneOf':[{'properties':{'kind':{'enum':['a']},'x':{'anyOf':[{'type':'string'},{'type':'integer'}]}}},{'properties':{'kind':{'enum':['b']},'x':{'type':'string'}}}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_plain_conjunct_filters_one_choice(self):
        g=resolve_graph({'allOf':[{'oneOf':[{'type':'object','properties':{'state':{'enum':['a']}},'required':['state']},{'type':'object','properties':{'state':{'enum':['b']}},'required':['state']}]},{'type':'object','properties':{'id':{'type':'integer'}},'required':['id']}]},'test')
        self.assertEqual(composition_result(g)['status'],'pass')

    def test_shared_reference_context_is_revisited(self):
        from .audit_choice_interactions import audit
        s={'$defs':{'value':{'oneOf':[{'type':'string'},{'type':'integer'}]}},'allOf':[{'$ref':'#/$defs/value'},{'allOf':[{'$ref':'#/$defs/value'},{}]}]}
        first=audit(s);full=audit(s,revisit_contexts=True)
        self.assertIn('shared_reference_context',first['issues'])
        self.assertNotIn('shared_reference_context',full['issues'])
        self.assertGreater(full['operators'],first['operators'])

    def test_interaction_retained(self):
        g=resolve_graph({'allOf':[{'anyOf':[{'type':'string'},{'type':'integer'}]},{'oneOf':[{'type':'string'},{'type':'boolean'}]}]},'test')
        self.assertNotEqual(composition_result(g)['status'],'pass')

if __name__=='__main__':unittest.main()
