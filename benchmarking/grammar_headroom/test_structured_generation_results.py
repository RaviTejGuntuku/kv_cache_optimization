import json
from pathlib import Path
import tempfile
import unittest

from .analyze_structured_generation import validate, performance, distribution, container_depth, cache_timing_pairs
from .structured_generation_protocol import score


class ResultsTests(unittest.TestCase):
    def test_cache_timings_compare_the_same_schema(self):
        def row(task,phase,seconds,status='valid'):
            return dict(model='m',system='lmql',task_id=task,seed=0,phase=phase,
                        status=status,timings=dict(T_request=seconds))
        rows=[row('a','pilot',100),row('b','pilot',1),row('a','warm',90),
              row('c','warm',2),row('d','pilot',1,'unsupported_schema'),row('d','warm',1)]
        pairs=cache_timing_pairs(rows,'m','lmql')
        self.assertEqual([(a['task_id'],a['timings']['T_request'],b['timings']['T_request']) for a,b in pairs],
                         [('a',100,90)])

    def test_performance_definitions_and_output_depth(self):
        row=dict(timings=dict(T_setup=2,T_reason=4,T_final=5,T_request=11),
                 work=dict(reasoning_generated=8,final_generated=10))
        values=performance(row)
        self.assertEqual(values['reasoning_model_tokens_per_second'],2)
        self.assertEqual(values['final_model_tokens_per_second'],2)
        self.assertAlmostEqual(values['compile_inclusive_final_tokens_per_second'],10/7)
        self.assertAlmostEqual(values['request_model_tokens_per_second'],18/11)
        self.assertEqual(distribution(range(1,11))['p90'],9)
        self.assertEqual(container_depth({'a':[{'b':1}]}),3)

    def test_projection_excludes_warm_diagnostic_rows(self):
        from .structured_generation_runpod_pipeline import projected_full_seconds
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in range(6):
                path=root/'raw'/str(i)/'final.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(task_id=str(i),phase='pilot' if i<5 else 'warm',
                    timings=dict(T_request=10 if i<5 else 1000))))
            self.assertEqual(projected_full_seconds(root),876)

    def test_projection_uses_suite_coverage_instead_of_multiplying_rejections(self):
        from .structured_generation_runpod_pipeline import projected_full_seconds
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in range(5):
                path=root/'raw'/str(i)/'final.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(dict(task_id=str(i),phase='pilot',system='lmql',
                    status='incomplete' if i==0 else 'unsupported_schema',
                    timings=dict(T_request=100 if i==0 else 1))))
            self.assertAlmostEqual(projected_full_seconds(root,{'lmql':['task-0']}),595.2)

    def fixture(self, root):
        identity=dict(attempt_id='a'*24, task_id='task', model='model', revision='rev',
                      seed=0, phase='primary', system='unconstrained')
        schema={'type':'object','required':['a']}
        row=dict(**identity, schema=schema, output='{"a":1}', **score('{"a":1}',schema),
                 work=dict(reasoning_generated=3,final_generated=5),
                 reasoning=dict(mode='native'),calls=[dict(phase='reasoning'),dict(phase='final')])
        path=root/'raw'/identity['attempt_id']/'final.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(row))
        (root/'run_manifest.json').write_text(json.dumps(dict(finished_at=1,planned_cells=[identity],
             budgets=dict(reasoning=4096,final=4096))))
        return path,row

    def test_wrong_score_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path,row=self.fixture(root)
            self.assertTrue(validate(root)['passed'])
            row['output']='{}';path.write_text(json.dumps(row))
            self.assertFalse(validate(root)['checks']['scores_recompute'])

    def test_missing_reasoning_boundary_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path,row=self.fixture(root)
            row['reasoning']={'mode':'incomplete'};path.write_text(json.dumps(row))
            self.assertFalse(validate(root)['checks']['reasoning_before_final'])

    def test_budget_is_global(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path,row=self.fixture(root)
            row['work']['final_generated']=4097;path.write_text(json.dumps(row))
            self.assertFalse(validate(root)['checks']['budgets'])


if __name__=='__main__':
    unittest.main()
