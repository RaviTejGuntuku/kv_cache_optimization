"""Opaque array DFAs cannot silently inherit a different preparation policy."""
import unittest
from implementation.sequential_run import prepare_strict_source
from implementation.completion_certificate import certify_artifact, CompletionUncertified


class CanonicalArrayPolicyTests(unittest.TestCase):
    def artifact(self, child, policy):
        schema={'type':'array','minItems':1,'maxItems':1,'uniqueItems':True,
            'items':{'type':'object','properties':{'a':child},'required':['a'],
                     'additionalProperties':False}}
        prepared=prepare_strict_source(schema,'',completion_policy=policy)
        self.assertEqual(prepared['compiled']['status'],'compiled',prepared['compiled'])
        return prepared['compiled']['artifact']

    def test_public_array_record_policy_is_rejected_before_certification(self):
        for count in [2,3]:
            schema={'type':'array','uniqueItems':True,'items':{'type':'object',
                'properties':{'a':{'type':'array','items':{'type':'boolean'}}},
                'additionalProperties':False}}
            prepared=prepare_strict_source(schema,'',completion_policy={'max_items':count})
            self.assertEqual(prepared['compiled']['code'],'UNSUPPORTED_COMBINATION')
            self.assertIn('containing arrays',prepared['compiled']['message'])

    def test_imported_array_artifact_still_requires_bound_policy(self):
        artifact=self.artifact({'type':'boolean'},{'max_items':2})
        # Persisted experimental artifacts retain their safety check even though
        # the public compiler no longer constructs this out-of-scope domain.
        artifact['plan']['item']['contains_array']=True
        artifact.pop('completion_lowering_limits',None)
        with self.assertRaisesRegex(CompletionUncertified,'compiler-bound count policy'):
            certify_artifact(artifact,{'max_items':2})

    def test_scalar_record_keeps_legacy_compatibility(self):
        artifact=self.artifact({'type':'boolean'},{'max_items':2})
        self.assertFalse(artifact['plan']['item']['contains_array'])
        artifact.pop('completion_lowering_limits')
        certify_artifact(artifact,{'max_items':2})


if __name__=='__main__':unittest.main()
