"""Opaque array DFAs cannot silently inherit a different preparation policy."""
from copy import deepcopy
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

    def test_count_provenance_survives_canonicalization(self):
        policy={'max_items':2}
        artifact=self.artifact({'type':'array','items':{'type':'boolean'}},policy)
        domain=artifact['plan']['item']
        self.assertTrue(domain['contains_array'])
        self.assertEqual(artifact['completion_lowering_limits']['max_items'],2)
        certified=certify_artifact(artifact,policy)
        self.assertTrue(certified['artifact']['plan']['item']['contains_array'])
        for count in range(4):
            wire='{"a":['+','.join(['true']*count)+']}'
            state=0
            for byte in wire.encode():
                state=domain['transitions'][state][byte]
                if state<0:break
            self.assertEqual(state>=0 and domain['accepting'][state],count<=2)

    def test_missing_or_changed_policy_requires_recompilation(self):
        artifact=self.artifact({'type':'array','items':{'type':'boolean'}},{'max_items':2})
        with self.assertRaisesRegex(CompletionUncertified,'recompile'):
            certify_artifact(artifact,{'max_items':3})
        imported=deepcopy(artifact);imported.pop('completion_lowering_limits')
        with self.assertRaisesRegex(CompletionUncertified,'compiler-bound count policy'):
            certify_artifact(imported,{'max_items':2})

    def test_scalar_record_keeps_legacy_compatibility(self):
        artifact=self.artifact({'type':'boolean'},{'max_items':2})
        self.assertFalse(artifact['plan']['item']['contains_array'])
        artifact.pop('completion_lowering_limits')
        certify_artifact(artifact,{'max_items':2})


if __name__=='__main__':unittest.main()
