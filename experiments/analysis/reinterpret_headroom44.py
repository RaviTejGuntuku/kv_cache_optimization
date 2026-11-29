"""Audit the frozen 44 schemas under the explicitly selected 2020-12 semantics."""
import json
from pathlib import Path
from collections import Counter
from jsonschema import Draft202012Validator
from implementation.draft202012_import import reinterpret
from implementation.schema_validation import validator_for
from implementation.task_manifest import load_manifest
from implementation.tests.check_contract_tasks import digest


def main():
    source = Path('experiments/specs/structured_generation_headroom/suite44/tasks.json')
    out = Path('experiments/specs/headroom44_202012')
    out.mkdir(exist_ok=True)
    existing = json.loads(Path('experiments/specs/expanded_comparison/tasks.json').read_text())
    prompt = next(t['input']['prompt_or_description'] for t in existing['tasks']
                  if t['benchmark'] == 'original_headroom44')
    tasks, audit = [], []
    for entry in json.loads(source.read_text()):
        original = json.loads(Path(entry['schema_path']).read_text())
        examples = json.loads(Path(entry['examples_path']).read_text())
        effective, declarations = reinterpret(original)
        row = dict(id=entry['task_id'], source_schema_sha256=digest(original),
                   effective_schema_sha256=digest(effective), source_declarations=declarations,
                   effective_schema=effective, changed_probes=[])
        try:
            Draft202012Validator.check_schema(effective)
            validator = validator_for(effective)
            probes, references = [], []
            for kind in ['valid', 'invalid']:
                for i, value in enumerate(examples[kind]):
                    valid = validator.is_valid(value)
                    label = f'{kind}-{i}'
                    probes.append(dict(label=label, instance=value, expected_valid=valid,
                                       source_expected_valid=kind == 'valid'))
                    if valid: references.append(value)
                    if valid != (kind == 'valid'):
                        row['changed_probes'].append(label)
            if not references:
                row['status'] = 'needs_2020_12_reference'
            else:
                row['status'] = 'ready_for_compilation'
                raw = dict(schema=original, provenance=entry)
                request = dict(prompt_or_description=prompt)
                tasks.append(dict(id=entry['task_id'], benchmark='original_headroom44_reinterpreted',
                    schema=effective, schema_sha256=digest(effective),
                    schema_origin='draft202012_reinterpretation', task_origin='authored_prompt',
                    upstream_record=raw, upstream_record_sha256=digest(raw),
                    derivation=dict(policy='force-draft2020-12-v1', source_declarations=declarations),
                    input=request, input_sha256=digest(request), reference=references[0],
                    probes=probes, target_outcome='valid_task_completion'))
        except Exception as error:
            row.update(status='invalid_2020_12_schema' if type(error).__name__ == 'SchemaError'
                       else 'oracle_error', error=str(error)[:2000])
        audit.append(row)
    manifest = dict(version='targeted-contract-stress-v1',
                    scope='Original headroom schemas reinterpreted as Draft 2020-12; not legacy conformance.',
                    tasks=tasks)
    (out/'tasks.json').write_text(json.dumps(manifest, indent=2)+'\n')
    summary = dict(total=len(audit), statuses=dict(Counter(r['status'] for r in audit)),
                   schemas_with_changed_probes=sum(bool(r['changed_probes']) for r in audit),
                   changed_probes=sum(len(r['changed_probes']) for r in audit), cases=audit)
    (out/'audit.json').write_text(json.dumps(summary, indent=2)+'\n')
    load_manifest(out/'tasks.json')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'}, indent=2))


if __name__ == '__main__':
    main()
