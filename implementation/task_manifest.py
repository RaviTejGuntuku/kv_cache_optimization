"""Load frozen development tasks or explicitly labeled targeted stress tasks."""
import json
from jsonschema import validators,Draft202012Validator
from implementation.tests.check_contract_tasks import MANIFEST,verify,digest


def load_manifest(path=MANIFEST):
    manifest=json.loads(path.read_text())
    if manifest.get('version')=='benchmark-contract-tasks-v1':
        verify(manifest);return manifest
    if manifest.get('version')!='targeted-contract-stress-v1':raise ValueError('UNKNOWN_MANIFEST_VERSION')
    ids=set()
    for task in manifest['tasks']:
        if not isinstance(task.get('target_outcome'),str) or not task['target_outcome'].strip():
            raise ValueError('MISSING_TARGET_OUTCOME')
        if task['id'] in ids:raise ValueError('DUPLICATE_TASK')
        ids.add(task['id'])
        if digest(task['schema'])!=task['schema_sha256']:raise ValueError('SCHEMA_HASH_MISMATCH')
        if digest(task['input'])!=task['input_sha256']:raise ValueError('PROMPT_HASH_MISMATCH')
        if task['schema_origin']=='original':
            raw=task['upstream_record'];schema=raw['schema']
            if isinstance(schema,str):schema=json.loads(schema)
            if schema!=task['schema'] or digest(raw)!=task['upstream_record_sha256']:raise ValueError('UPSTREAM_RECORD_MISMATCH')
            origin=task.get('task_origin','original')
            if origin not in {'original','authored_prompt'}:raise ValueError('UNLABELED_TASK_ORIGIN')
            if origin=='original' and task['input']['prompt_or_description']!=raw.get('description',raw.get('prompt')):raise ValueError('ORIGINAL_PROMPT_CHANGED')
        elif task['schema_origin']=='draft202012_reinterpretation':
            from implementation.draft202012_import import reinterpret
            raw=task['upstream_record']
            if digest(raw)!=task['upstream_record_sha256']:raise ValueError('UPSTREAM_RECORD_MISMATCH')
            effective,declarations= reinterpret(raw['schema'])
            if effective!=task['schema'] or declarations!=task['derivation']['source_declarations']:
                raise ValueError('DIALECT_REINTERPRETATION_MISMATCH')
            if task.get('task_origin')!='authored_prompt':raise ValueError('UNLABELED_TASK_ORIGIN')
        elif task['schema_origin']=='extracted_subschema':
            raw=task['upstream_record']
            if digest(raw)!=task['upstream_record_sha256']:raise ValueError('UPSTREAM_RECORD_MISMATCH')
            root=raw['schema']
            if isinstance(root,str):root=json.loads(root)
            derivation=task['derivation'];pointer=derivation['json_pointer']
            if not pointer.startswith('/'):raise ValueError('INVALID_EXTRACTION_POINTER')
            selected=root
            for token in pointer.split('/')[1:]:
                token=token.replace('~1','/').replace('~0','~')
                selected=selected[int(token)] if isinstance(selected,list) else selected[token]
            if not isinstance(selected,dict):raise ValueError('EXTRACTION_REQUIRES_OBJECT_SCHEMA')
            dialect=derivation['inherited_dialect']
            if dialect!=root.get('$schema') or '$schema' in selected:raise ValueError('EXTRACTION_DIALECT_MISMATCH')
            if task['schema']!=dict(selected,**{'$schema':dialect}):raise ValueError('EXTRACTED_SCHEMA_CHANGED')
            if task.get('task_origin')!='authored_prompt':raise ValueError('UNLABELED_TASK_ORIGIN')
        elif task['schema_origin']!='authored':raise ValueError('UNLABELED_SCHEMA_ORIGIN')
        cls=validators.validator_for(task['schema'],default=Draft202012Validator);cls.check_schema(task['schema'])
        validator=cls(task['schema'])
        if not validator.is_valid(task['reference']):raise ValueError(('INVALID_REFERENCE',task['id']))
        for probe in task['probes']:
            if validator.is_valid(probe['instance'])!=probe['expected_valid']:raise ValueError(('BAD_PROBE_ORACLE',task['id']))
    return manifest
