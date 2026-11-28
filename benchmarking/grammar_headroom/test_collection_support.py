import unittest
from .resolve_collection_support import item_domain
from .resolve_scope_reviews import resolve_graph

class CollectionSupportTests(unittest.TestCase):
    def classify(self,s):
        g=resolve_graph(s,'fixture');return item_domain(g['normalized'],g['pool'])
    def test_scalar_ids(self):
        self.assertEqual(self.classify({'type':'integer','minimum':1}),'scalar')
        self.assertEqual(self.classify({'type':['string','null']}),'scalar')
    def test_optional_nested_product(self):
        self.assertEqual(self.classify({'type':'object','additionalProperties':False,'properties':{'id':{'type':'string'},'meta':{'type':'object','additionalProperties':False,'properties':{'x':{'type':'integer'}}}},'required':['id']}),'closed_product')
    def test_general_objects_remain_outside(self):
        self.assertEqual(self.classify({'type':'object'}),'open_object_unique_item')
        self.assertEqual(self.classify({'type':'object','additionalProperties':False,'properties':{'xs':{'type':'array','items':{'type':'string'}}}}),'non_product_field')
    def test_finite_objects_and_arrays(self):
        self.assertEqual(self.classify({'enum':[{'a':1},[1,2]]}),'finite_enum')
    def test_alias(self):
        s={'$defs':{'x':{'type':'integer'}},'type':'object','additionalProperties':False,'properties':{'id':{'$ref':'#/$defs/x'}}}
        g=resolve_graph(s,'fixture');root=g['pool']['n0'].copy();root.pop('$defs')
        self.assertEqual(item_domain(root,g['pool']),'closed_product')
    def test_no_sibling_dropping(self):
        self.assertEqual(item_domain({'$ref':'#/$defs/x','not':{'const':1}},{'x':{'type':'integer'}}),'reference_with_assertion_siblings')
    def test_dependency_not_product(self):
        self.assertEqual(self.classify({'type':'object','additionalProperties':False,'dependentRequired':{'a':['b']}}),'coupled_object_unique_item')

if __name__=='__main__':unittest.main()
