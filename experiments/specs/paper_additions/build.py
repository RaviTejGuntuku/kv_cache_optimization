"""Import fixed upstream extraction tasks; no generation/outcome-based selection."""
import hashlib
import json
from pathlib import Path
import requests
from jsonschema import Draft202012Validator

OUT = Path(__file__).parent
CACHE = Path('/tmp/paper-task-additions')
MD_REV = '0435570007cd6f06b2775021d23d8547e2eb6e3a'
MD_IDS = ['eval-023','eval-042','eval-052','eval-098','eval-192','eval-208','eval-253','eval-293','eval-114','eval-219','eval-262','eval-267','eval-272','eval-276',
          'eval-277','eval-284','eval-286','eval-296','eval-304','eval-418',
          'eval-269','eval-274','eval-283','eval-287','eval-324']
MD_URL = f'https://huggingface.co/datasets/mdonigian/json-schema-compliance-benchmark/resolve/{MD_REV}/json_schema_compliance.jsonl'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(value):
    return sha(json.dumps(value, sort_keys=True, separators=(',', ':')).encode())

def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_bytes()

def finalize(task):
    schema, reference = task['schema'], task['reference']
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(reference)
    task.update(schema_sha256=digest(schema), input_sha256=digest(task['input']),
                upstream_record_sha256=digest(task['upstream_record']),
                reference_origin='upstream; unchanged', target_outcome='valid_task_completion',
                probes=[dict(label='Unchanged upstream gold validates', instance=reference, expected_valid=True)],
                validation_policy='Draft 2020-12, format annotation; unknown evaluation_config is scoring metadata, not an assertion')
    return task

def build():
    raw = download(MD_URL, CACHE/'mdonigian.jsonl')
    records = {r['id']:r for r in map(json.loads, raw.decode().splitlines())}
    rows = []
    for identity in MD_IDS:
        r = records[identity]
        assert r['style'] == 'extraction'
        rows.append(finalize(dict(id='M-'+identity, name=r['category']+' extraction: '+identity,
            benchmark='mdonigian', upstream_id=identity, schema_origin='original', task_origin='original',
            prompt_origin='original upstream prompt, unchanged', schema=r['schema'], reference=r['reference_output'],
            upstream_record=r, input=dict(kind='extraction', prompt_or_description=r['prompt']),
            provenance=dict(source_url=MD_URL, revision=MD_REV, source_file_sha256=sha(raw)),
            selection_reason='Contextual extraction, selected before new model runs for patterns, nesting, uniqueness and conditional/alternative interactions; no compiler-success filter.',
            semantic_scoring=dict(status='rubric audit pending', reference='Unchanged upstream reference; source paragraph is authoritative.',
                policy='Exact IDs, numeric facts and categorical decisions; compare list records with task-appropriate order; accept meaning-preserving free-text paraphrases. Freeze per-field assertions before GPU execution.'),
            exposure='New to the 43-task selection; no claim that the upstream dataset is unseen by models or all previous project studies.')))
    assert len(rows)==25
    (OUT/'tasks.json').write_text(json.dumps(dict(version='paper-extraction-additions-v1',status='Pre-run candidates; semantic scorer and model-specific context budgets not yet frozen',tasks=rows),indent=2)+'\n')
    print(json.dumps([dict(id=t['id'],benchmark=t['benchmark'],pages=t['provenance'].get('pages'),name=t['name']) for t in rows],indent=2))

if __name__=='__main__':build()
