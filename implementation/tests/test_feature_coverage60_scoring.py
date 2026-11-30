"""Semantic oracles from frozen source review, including wrong-but-valid facts."""
from copy import deepcopy
from decimal import Decimal
import json
import unittest
from implementation import feature_coverage60_scoring as scoring
from implementation import targeted_semantic_scoring as historical


class FeatureCoverageScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tasks=scoring.catalog()[0]

    def task(self,id):return self.tasks[id]
    def verdict(self,id,value):return scoring.score(self.task(id),value)['status']
    def set_path(self,value,path,replacement):
        parts=[p.replace('~1','/').replace('~0','~') for p in path.split('/')[1:]]
        for part in parts[:-1]:value=value[int(part)] if isinstance(value,list) else value[part]
        key=int(parts[-1]) if isinstance(value,list) else parts[-1];value[key]=replacement

    def test_all_reference_instances_have_executable_rubrics(self):
        self.assertEqual(len(self.tasks),60)
        for t in self.tasks.values():
            with self.subTest(id=t['id']):
                result=scoring.score(t,t['reference'])
                self.assertEqual(result['status'],'semantic_pass',result)

    def test_all_serialized_references_pass_exact_decimal_parser(self):
        from implementation.run_semantic_tasks import exact_json, parse_json
        for task in self.tasks.values():
            with self.subTest(id=task['id']):
                value=parse_json(exact_json(task['reference']))
                result=scoring.score(task,value)
                self.assertEqual(result['status'],'semantic_pass',result)

    def test_real_unreviewed_array_permutation_still_needs_review(self):
        task=self.task('benchson_train-o61781')
        value=deepcopy(task['reference'])
        value['boards'][0]['sources'].reverse()
        result=scoring.score(task,value)
        self.assertEqual(result['status'],'unscored')
        self.assertTrue(any(issue['reason'].startswith('Order changed') for issue in result['issues']))

    def test_all_aliases_preserve_existing_verdicts(self):
        aliases=[t for t in self.tasks.values() if t['historical_task_id']]
        self.assertEqual(len(aliases),26)
        for t in aliases:
            for value in (t['reference'],{},None):
                actual=scoring.score(t,value)
                expected=historical.score(dict(t,id=t['historical_task_id']),value)
                self.assertEqual((actual['status'],actual['issues']),(expected['status'],expected['issues']))

    def test_every_new_task_detects_changed_source_fact(self):
        tasks=[t for t in self.tasks.values() if not t['historical_task_id']]
        self.assertEqual(len(tasks),34)
        for t in tasks:
            rules,_=scoring.rules_for(t)
            path,rule=next((p,r) for p,r in rules.items() if r.get('required_for_request_success',True) and r['comparison'] in {'exact_scalar_value','exact_decimal_value'})
            changed=deepcopy(t['reference']);v=rule['expected']
            replacement=not v if isinstance(v,bool) else v+123 if scoring.number(v) else '__wrong_source_fact__'
            self.set_path(changed,path,replacement)
            with self.subTest(id=t['id']):self.assertEqual(self.verdict(t['id'],changed),'semantic_fail')

    def test_all_components_are_identity_checked(self):
        for component in ('input','schema','reference'):
            task=deepcopy(self.task('mdonigian-eval-361'));task[component]={}
            result=scoring.score(task,task['reference'])
            self.assertEqual(result['status'],'unscored');self.assertEqual(result['issues'][0]['component'],component)
        task=deepcopy(self.task('mdonigian-eval-361'));task['source_review_addition']={}
        self.assertEqual(scoring.score(task,task['reference'])['status'],'semantic_pass') # Untrusted metadata ignored.

    def test_twitter_identifier_string_preserves_all_digits(self):
        t=self.task('benchson_test-sp_18_Normalized');value=deepcopy(t['reference'])
        value['twitter']['id']=str(value['twitter']['id'])
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['twitter']['id']='1234567890123456788'
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')
        value['twitter']['id']=1234567890123456000
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_typography_equivalence_is_scoped_not_global(self):
        t=self.task('benchson_test-sp_18_Normalized');value=deepcopy(t['reference'])
        value['linkedin']['handle']='jane‑doe‑123456';value['aboutme']['bio']='Full‑stack developer and tech speaker.'
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['id']=value['id'].replace('-','‑')
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_exact_decimals_and_timezone_instant(self):
        t=self.task('mdonigian-eval-361');value=deepcopy(t['reference'])
        value['frequency_khz']=Decimal('14195.000');value['contact_time']='2026-03-11T12:23:00-06:00'
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['frequency_khz']=Decimal('14195.000001')
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')
        value['frequency_khz']=True
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_unknown_fact_null_or_omission_but_not_invention(self):
        t=self.task('mdonigian-eval-285');value=deepcopy(t['reference'])
        value['hardness_mgL']=None
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['hardness_mgL']=30
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_source_review_optional_subtree_can_be_omitted(self):
        t=self.task('mdonigian-eval-291');value=deepcopy(t['reference']);del value['sensory_panel']
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')

    def test_keyed_records_reorder_without_crossing_facts(self):
        t=self.task('mdonigian-eval-392');value=deepcopy(t['reference'])
        value['fruiting_body_clusters'].reverse()
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['fruiting_body_clusters'][0]['cap_diameter_mm']=45
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_ordered_series_keeps_order(self):
        t=self.task('mdonigian-eval-386');value=deepcopy(t['reference']);value['pH_measurements'].reverse()
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_machine_windows_match_dates_and_membership(self):
        t=self.task('mdonigian-eval-402');value=deepcopy(t['reference']);value['machine_operational_windows'].reverse()
        for window in value['machine_operational_windows']:window['allowed_machines'].reverse()
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['machine_operational_windows'][0]['allowed_machines']=['HARV-01','PROCESSOR02']
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_semantics_does_not_reuse_uniqueness_validation(self):
        t=self.task('mdonigian-eval-402');value=deepcopy(t['reference'])
        value['adjacent_parcel_codes'].append(value['adjacent_parcel_codes'][0])
        # Source review explicitly treats parcel membership as a set. The
        # independent schema validator rejects duplicate items; facts are intact.
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        from jsonschema import Draft202012Validator
        self.assertTrue(any(e.validator=='uniqueItems' for e in Draft202012Validator(t['schema']).iter_errors(value)))

    def test_embedded_payload_formatting_only(self):
        t=self.task('benchson_train-sp_332_Normalized');value=deepcopy(t['reference']);payload=json.loads(value['payload'])
        value['payload']=json.dumps(payload,indent=2)
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        payload['data']['event_type']='purchase';value['payload']=json.dumps(payload)
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_http_framing_does_not_change_requested_method_or_path(self):
        t=self.task('benchson_train-o76577');value=deepcopy(t['reference'])
        value['virtualServer']['backend']['healthMonitors'][0]['send']='GET /health HTTP/1.1\n\n'
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['virtualServer']['backend']['healthMonitors'][0]['send']='POST /health HTTP/1.1\n\n'
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_unspecified_recovery_version_and_literal_regex(self):
        t=self.task('benchson_train-sp_310_Normalized');value=deepcopy(t['reference']);records=next(iter(value.values()))
        value={'iglu:com.snowplowanalytics.snowplow/recoveries/jsonschema/2-0-0':records}
        records[0]['conditions'][0]['value']['regex']='^[^@]+@[^@]+'+chr(92)+'.[^@]+$'
        result=scoring.score(t,value)
        self.assertEqual(result['status'],'semantic_pass');self.assertFalse(result['exact_reference_match'])
        records[0]['conditions'][0]['value']['regex']='^[^@]+@[^@]+'+chr(92)*2+'.[^@]+$'
        self.assertEqual(self.verdict(t['id'],value),'semantic_fail')

    def test_paraphrases_and_extra_facts_remain_reviewable(self):
        t=self.task('mdonigian-eval-392');value=deepcopy(t['reference'])
        value['fruiting_body_clusters'][1]['odour_descriptor']='faint anise'
        self.assertEqual(self.verdict(t['id'],value),'semantic_pass')
        value['fruiting_body_clusters'][1]['odour_descriptor']='licorice-like aroma'
        self.assertEqual(self.verdict(t['id'],value),'unscored')
        value=deepcopy(t['reference']);value['unmentioned_fact']='invented'
        self.assertEqual(self.verdict(t['id'],value),'unscored')

if __name__=='__main__':unittest.main()
