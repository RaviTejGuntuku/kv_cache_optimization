"""Execute supported frozen benchmark tasks with explicit CPU response fixtures."""
import argparse
import json
from pathlib import Path
from implementation.run_semantic_tasks import run, exact_json
from implementation.tests.check_contract_tasks import verify

ROOT = Path(__file__).resolve().parents[1]


def benchmark_case(task_id, responses):
    manifest = json.loads((ROOT / 'docs/benchmark_contract_tasks/tasks.json').read_text())
    verify(manifest)
    task = next(t for t in manifest['tasks'] if t['id'] == task_id)
    return dict(id=task['id'], origin={'benchmark': task['benchmark'],
                'upstream_id': task['upstream_id'], 'schema_sha256': task['schema_sha256'],
                'schema_modified': False}, schema=task['schema'],
                task=task['input']['prompt_or_description'], source='',
                max_output_bytes=8192,
                script=[dict(path=p, kind=k, response=r) for p, k, r in responses],
                expected={'status': 'success', 'value': task['reference']})


def calendar_case():
    return benchmark_case('T01', [
        ('/event_date', 'VALUE', '2026-09-15'),
        ('/event_location', 'VALUE', 'San Francisco Convention Center, Hall A'),
        ('/event_time', 'VALUE', '09:30:00'),
        ('/event_title', 'VALUE', 'Annual Tech Innovation Conference'),
        ('', 'CHOICE', 0),
    ])


def telemetry_case():
    return benchmark_case('T02', [
        ('/apogee_m', 'VALUE', 312.5),
        ('/wing_loading_kgm2', 'PRESENCE', 1), ('/wing_loading_kgm2', 'VALUE', 18.3),
        ('/lift_ratio', 'PRESENCE', 1), ('/lift_ratio', 'VALUE', 14.7),
        ('/thermals_encountered_count', 'PRESENCE', 1), ('/thermals_encountered_count', 'VALUE', 3),
        ('', 'CHOICE', 0),
    ])


def scores_case():
    return benchmark_case('T03', [
        ('', 'COUNT', 3),
        ('/0/score', 'VALUE', 92.5), ('/0/userId', 'VALUE', 'user_001'),
        ('/0/role', 'PRESENCE', 1), ('/0/role', 'VALUE', 'admin'),
        ('/1/score', 'VALUE', 78), ('/1/userId', 'VALUE', 'user_002'),
        ('/1/role', 'PRESENCE', 1), ('/1/role', 'VALUE', 'member'),
        ('/2/score', 'VALUE', 84.3), ('/2/userId', 'VALUE', 'user_003'),
        ('/2/role', 'PRESENCE', 0),
    ])


def cheese_case():
    return benchmark_case('T06', [
        ('/rind_microlattice', 'CHOICE', 2),
        ('/cave_aisle', 'VALUE', 'North Passage 3'),
        ('/affinage_weeks', 'VALUE', 16),
        ('/culture_lineage', 'VALUE', 'Lactococcus lactis subsp. cremoris - Alpine strain CL-17'),
        ('', 'CHOICE', 0),
    ])


def spores_case():
    # Upstream witness replay tests mechanics, not factual grounding: the prompt
    # confirms spores but supplies neither the numeric count nor print richness.
    return benchmark_case('T07', [
        ('/spores_observed', 'CHOICE', 1),
        ('/spore_count_estimate', 'VALUE', 15000),
        ('/spore_print_richness', 'PRESENCE', 1), ('/spore_print_richness', 'VALUE', 'moderate'),
        ('/odor_descriptor', 'PRESENCE', 0), ('', 'CHOICE', 0),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = [run(case()) for case in [calendar_case, telemetry_case, scores_case, cheese_case, spores_case]]
    args.output.write_text(exact_json({
        'note': 'CPU scripted integration only. Original schema and description preserved. No live model or semantic-quality measurement.',
        'scripted_task_ids': ['T01', 'T02', 'T03', 'T06', 'T07'], 'generation_tasks_pending': 14, 'compile_rejection_tasks_checked_separately': 5,
        'semantic_caveats': {'T02': 'Conformance-only prompt; reference is one witness.',
                             'T07': 'Reference invents count/richness absent from source. Not a grounded semantic success.'},
        'cases': results,
    }) + '\n')
    print('T01, T02, T03, T06, T07: unchanged benchmark tasks passed scripted CPU integration; 14 generation targets pending; 5 rejection targets checked separately.')


if __name__ == '__main__':
    main()
