"""Cohort-specific human-readable evidence without altering original reviews."""
import hashlib
import json
from pathlib import Path
import unittest
from experiments.analysis.targeted60_adjudication import output_hash


ROOT = Path('experiments/specs/targeted_semantic60')


class ReviewProfileTests(unittest.TestCase):
    def test_base_preserved_and_only_eleven_explicit_agent_decisions_added(self):
        base = json.loads((ROOT/'manual_review.json').read_text())
        profile = json.loads((ROOT/'semantic_questions_source_review.json').read_text())
        size = len(base['decisions'])
        self.assertEqual(profile['decisions'][:size],base['decisions'])
        for key, value in base.items():
            if key != 'decisions': self.assertEqual(profile[key],value)
        self.assertEqual(profile['cohort_profile']['base_review_sha256'],
                         hashlib.sha256((ROOT/'manual_review.json').read_bytes()).hexdigest())
        added = profile['decisions'][size:]
        self.assertEqual(len(added),11)
        self.assertTrue(all(d['reviewer']=='agent source audit' for d in added))
        self.assertTrue(all(d['evidence_quotes'] and d['reason'] for d in added))
        self.assertEqual(sum('/20261129_original60_semantic_questions/' in d['reviewed_source'] for d in added),8)
        self.assertEqual([(d['task'],d['system']) for d in added if 'targeted60_l40s' in d['reviewed_source']],
                         [('M-eval-272','unconstrained'),('M-eval-272','xgrammar_ordered'),('M-eval-179','ours')])

    def test_new_decisions_bind_exact_saved_outputs(self):
        base = json.loads((ROOT/'manual_review.json').read_text())
        profile = json.loads((ROOT/'semantic_questions_source_review.json').read_text())
        for decision in profile['decisions'][len(base['decisions']):]:
            raw = json.loads(Path(decision['reviewed_source']).read_text())
            self.assertEqual(raw['id'],decision['task'])
            self.assertEqual(raw['system'],decision['system'])
            self.assertEqual(output_hash(raw['output']),decision['output_sha256'])


if __name__=='__main__':unittest.main()
