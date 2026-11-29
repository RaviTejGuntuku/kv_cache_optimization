"""Ablation tables distinguish invalid, failed, missing, and changed outputs."""
import unittest
from experiments.analysis.prompt_ablation_report import analyze, render


MANIFEST = dict(tasks=[dict(id='A', schema={'type': 'integer'}, schema_sha256='a'),
                       dict(id='B', schema={'type': 'integer'}, schema_sha256='b')])


def row(task='A', repetition=0, value=1, status='success', seconds=2):
    return dict(id=task, system='ours_local_masks', repetition=repetition,
                schema_sha256=task.lower(), result=dict(status=status, value=value),
                schema_valid=True, total_seconds=seconds, generated_tokens=3,
                trace=[dict(backend=dict(input_tokens=10, output_tokens=3))])


class PromptAblationTests(unittest.TestCase):
    def test_missing_variant_and_tasks_are_explicitly_partial(self):
        result = analyze({'full': dict(results=[row()]), 'local': dict(results=[])}, MANIFEST)
        self.assertEqual(len(result), 4)
        full_a = next(r for r in result if r['task'] == 'A' and r['variant'] == 'full')
        self.assertEqual((full_a['valid'], full_a['observed'], full_a['missing']), (1, 1, 2))
        self.assertIsNone(full_a['warm_seconds'])
        text = render(result, {k: dict(file=k, sha256='test') for k in ['full', 'local']})
        self.assertIn('**PARTIAL**: 1/12', text)
        self.assertIn('| B | local | 0/3 | 0/0/3 |', text)

    def test_invalid_and_failed_rows_do_not_create_successful_warm_median(self):
        rows = [row(), row(repetition=1, value='invalid', seconds=0.01),
                row(repetition=2, status='error', seconds=0.001)]
        result = analyze({'full': dict(results=rows)}, MANIFEST)[0]
        self.assertEqual((result['valid'], result['invalid'], result['failed'], result['missing']), (1, 1, 1, 0))
        self.assertEqual(result['warm_valid'], 0)
        self.assertIsNone(result['warm_seconds'])
        self.assertIsNone(result['input_tokens'])

    def test_complete_warm_metrics_and_changed_valid_outputs(self):
        full = [row(repetition=i, seconds=i+1) for i in range(3)]
        local = [row(repetition=i, value=2 if i == 1 else 1, seconds=2*i+1) for i in range(3)]
        local[2]['trace'].append(dict(backend=dict(input_tokens=20, output_tokens=2)))
        local[2]['generated_tokens'] = 5
        result = analyze({'full': dict(results=full), 'local': dict(results=local)}, MANIFEST)
        local_a = next(r for r in result if r['task'] == 'A' and r['variant'] == 'local')
        self.assertEqual(local_a['warm_seconds'], 4)
        self.assertEqual(local_a['input_tokens'], 20)
        self.assertEqual(local_a['generated_tokens'], 4)
        self.assertEqual(local_a['holes'], 1.5)
        self.assertEqual((local_a['changed_outputs'], local_a['paired_valid']), (1, 3))

    def test_changes_count_only_paired_valid_repetitions(self):
        result = analyze({'full': dict(results=[row(), row(repetition=1, value='invalid')]),
                          'local': dict(results=[row(value=2), row(repetition=1, value=2), row(repetition=2)])}, MANIFEST)
        local_a = next(r for r in result if r['task'] == 'A' and r['variant'] == 'local')
        self.assertEqual((local_a['changed_outputs'], local_a['paired_valid']), (1, 1))

    def test_duplicate_or_out_of_range_repetition_and_wrong_schema_are_rejected(self):
        for rows in [[row(), row()], [row(repetition=3)], [dict(row(), schema_sha256='wrong')]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze({'full': dict(results=rows)}, MANIFEST)

    def test_baseline_rows_are_not_mixed_with_our_prompt_ablation(self):
        result = analyze({'full': dict(results=[dict(row(), system='plain')])}, MANIFEST)
        self.assertTrue(all(r['observed'] == 0 for r in result))


if __name__ == '__main__':
    unittest.main()
