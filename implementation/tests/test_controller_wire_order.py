"""Controller-first wire prefixes must preserve every feasible branch value."""
import json
from pathlib import Path
import tempfile
import unittest
from jsonschema import Draft202012Validator
from implementation.sequential_run import prepare_strict_source
from implementation.completion_certificate import certify_artifact
from implementation.run_semantic_tasks import exact_json
from experiments.analysis.native_stream60_audit import frontier_document,replay_reference

class ControllerWireOrder(unittest.TestCase):
    def check(self,schema,values,controllers):
        policy={'max_value_bytes':4096}
        prepared=prepare_strict_source(schema,'',completion_policy=policy)
        self.assertEqual(prepared['compiled']['status'],'compiled',prepared)
        artifact=certify_artifact(prepared['compiled']['artifact'],policy)['artifact']
        def inspect(node):
            if isinstance(node,dict):
                if node.get('op')=='dispatch':
                    for branch in node['branches']:
                        if branch['present'] and branch['plan']['op']=='object':
                            self.assertEqual(branch['plan']['slots'][0]['name'],node['controller'])
                for key,value in node.items():
                    if key not in ('transitions','token_transitions'):inspect(value)
            elif isinstance(node,list):
                for value in node:inspect(value)
        inspect(artifact)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'plan.json';path.write_text(exact_json(artifact))
            for value in values:
                Draft202012Validator(schema).validate(value)
                reference,_=replay_reference(path,value)
                self.assertEqual(reference['status'],'success',reference)
                wire=reference['json_text'];self.assertEqual(json.loads(wire),value)
                self.assertEqual(frontier_document(path,wire)['status'],'accepted')
                for controller,dependent in controllers:
                    if controller in value and dependent in value:
                        self.assertLess(wire.index(json.dumps(controller)+':'),wire.index(json.dumps(dependent)+':'))

    def test_controller_after_alphabetically_earlier_consequence(self):
        schema={'type':'object','properties':{'z_mode':{'enum':['raw','processed']},
                  'a_evidence':{'type':'string'}},'additionalProperties':False,
                'if':{'properties':{'z_mode':{'const':'raw'}},'required':['z_mode']},
                'then':{'required':['a_evidence']}}
        self.check(schema,[{}, {'a_evidence':'optional'}, {'z_mode':'raw','a_evidence':'proof'},
                           {'z_mode':'processed'}, {'z_mode':'processed','a_evidence':'optional'}],
                   [('z_mode','a_evidence')])

    def test_counted_continuation_rebuilds_cost_table(self):
        schema={'type':'object','properties':{'z_mode':{'enum':['raw','processed']},
                  'a_evidence':{'type':'string'}},'required':['z_mode'],
                'additionalProperties':False,'minProperties':1,'maxProperties':2,
                'if':{'properties':{'z_mode':{'const':'raw'}}},
                'then':{'required':['a_evidence']}}
        self.check(schema,[{'z_mode':'raw','a_evidence':'proof'},
                           {'z_mode':'processed'}, {'z_mode':'processed','a_evidence':'optional'}],
                   [('z_mode','a_evidence')])

    def test_actual_conditional_references(self):
        tasks={t['id']:t for t in json.loads(Path('experiments/specs/targeted_semantic60/tasks.json').read_text())['tasks']}
        for identity,controllers in [('M-eval-284',[('vessel_type','hazmat_certificate_id'),
                    ('hull_keel_condition','corrosion_report')]),
                    ('M-eval-276',[('pasteurization_status','batch_trace_code'),
                                  ('rind_treatment','wash_frequency_days')])]:
            with self.subTest(identity=identity):
                task=tasks[identity];self.check(task['schema'],[task['reference']],controllers)

if __name__=='__main__':unittest.main()
