import unittest
from experiments.analysis.categorize_original60 import classify

class CategoriesTests(unittest.TestCase):
    def test_empty_fact_not_required_property(self):
        r={'id':'B-kb_1028_Normalized','status':'valid_completion','semantic_score':{'passed':False,'issues':[
            {'path':'/metadata/managedFields/0/fieldsV1','reason':'missing_reference_fact','expected':{},'disposition':'fail'},
            {'path':'/allowedTopologies','reason':'collection_cardinality','disposition':'fail'}]}}
        c=classify(r,[dict(path='/allowedTopologies',reason='collection_cardinality',decision='dismiss')])
        self.assertEqual(c['categories'],['Omitted explicitly stated empty field set'])
        self.assertEqual(c['outcome'],'Schema-valid completion')
        self.assertFalse(r['semantic_score']['passed'])
    def test_duplicate_and_deadline_not_semantic_failures(self):
        self.assertIn('Duplicate JSON keys',classify(dict(status='invalid_json',error='duplicate key'))['categories'])
        self.assertEqual(classify(dict(status='generation_deadline'))['categories'],['Incomplete at time deadline'])

if __name__=='__main__':unittest.main()
