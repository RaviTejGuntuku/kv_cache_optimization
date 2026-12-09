"""CPU integration driver: real compiled generation, explicitly scripted filler.

Scripts are never included in model prompt packets. They are a deterministic test
substitute for a learned backend, not evidence of measured semantic accuracy.
"""
import argparse
import copy
import json
import os
from decimal import Decimal
from pathlib import Path
import subprocess
import tempfile
from implementation.schema_validation import validator_for
from implementation.schema_cache import CompiledSchemaCache
from benchmarking.grammar_headroom.hole_prompt_templates import render

ROOT = Path(__file__).resolve().parents[1]
COMPILER = Path(os.environ.get("SCHEMA_COMPILER", str(ROOT / 'implementation/_build/default/compiler/compile.exe')))
RUNTIME = Path(os.environ.get('SCHEMA_RUNTIME', str(ROOT / 'implementation/build/schema-runtime')))
COMPILED_SCHEMA_CACHE = CompiledSchemaCache()


FAILURES = {'EVIDENCE_MISSING', 'EVIDENCE_AMBIGUOUS', 'SOURCE_SCHEMA_CONFLICT',
            'ANSWER_OUTSIDE_LIMITS', 'MODEL_REFUSED'}


def parse_final(text):
    """Prototype serial-hole-v1 final-frame adapter (no grouped slots yet)."""
    if text.startswith('!FAIL '):text='\n'+text
    if '\n!FAIL ' in text:
        # The marker cannot be part of valid raw JSON; an abort discards the draft.
        suffix = text.split('\n!FAIL ', 1)[1]
        if suffix not in FAILURES:
            raise ValueError('MODEL_OUTPUT_INVALID: invalid failure frame')
        return {'failure': suffix}
    return parse_json(text)


def parse_json(text):
    """Exact JSON boundary without the model protocol's failure framing."""
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('MODEL_OUTPUT_INVALID: duplicate key')
            result[k] = v
        return result
    def invalid_constant(value):
        raise ValueError('MODEL_OUTPUT_INVALID: non-JSON number')
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant, parse_float=Decimal)


def exact_json(value):
    """Serialize parsed decimal values without a float round trip (CPU reports)."""
    if isinstance(value, Decimal):
        if not value.is_finite(): raise ValueError('Nonfinite JSON number')
        return str(value)
    if isinstance(value, dict):
        return '{' + ','.join(json.dumps(k) + ':' + exact_json(v) for k, v in value.items()) + '}'
    if isinstance(value, list):
        # Capacity histograms and DFA rows can contain hundreds of thousands
        # of exact integers. The C encoder preserves their spelling and order
        # without a separate Python encoder invocation for every entry.
        if all(type(v) is int for v in value):
            return json.dumps(value, separators=(',', ':'), allow_nan=False)
        return '[' + ','.join(exact_json(v) for v in value) + ']'
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def invoke(exe, first, second, *extra):
    p = subprocess.run([str(exe), str(first), str(second), *extra], capture_output=True, text=True)
    if p.returncode not in (0, 1, 2):
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout, parse_float=Decimal)


def compile_schema(path, budget, numeric_profile=None, generation_limits=None, *, use_cache=True):
    extra=[] if numeric_profile is None else [exact_json(numeric_profile)]
    if generation_limits is not None:
        extra=[exact_json(numeric_profile), exact_json(generation_limits)]
    return COMPILED_SCHEMA_CACHE.compile(COMPILER, path, [str(budget), *extra],
        lambda: invoke(COMPILER,path,budget,*extra), enabled=use_cache)


def property_schema(schema, pointer):
    for key in pointer.split('/')[1:]:
        if isinstance(schema,bool):return schema
        if schema.get('type') == 'array':
            prefix=schema.get('prefixItems',[]);index=int(key)
            schema=prefix[index] if 0<=index<len(prefix) else schema.get('items',True)
        else:
            schema=schema.get('properties',{}).get(key.replace('~1', '/').replace('~0', '~'),schema.get('additionalProperties',True))
    return schema


def prompt_packet(case, result, step):
    local = property_schema(case['schema'], result['path'])
    for pointer,metadata in sorted(result['committed'].items(),key=lambda item:len(item[0])):
        if pointer.endswith('/@schema') and isinstance(metadata,dict) and 'schema_json' in metadata:
            scope=pointer[:-len('/@schema')]
            if result['path']==scope or result['path'].startswith(scope+'/'):
                local=property_schema(parse_json(metadata['schema_json']),result['path'][len(scope):])
    # Source projection can lose a field's rules through allOf or a static ref.
    # The compiled hole still carries its enforced local domain.
    if local is True and 'schema_constraints' in result:
        local=result['schema_constraints']
    packet = dict(breakpoint=result['kind'], decision_id=f"{case['id']}:{step}",
                  target=result['path'], task=case['task'], source=case['source'],
                  committed=result['committed'], description=local.get('description') if isinstance(local,dict) else None,
                  evidence_policy='Use supplied evidence and explicit task rules. Do not invent missing facts. Report a failure if the requested answer is unsupported.',
                  schema_constraints={'local': local, 'document': case['schema']},
                  generation_limits={'document_bytes': case['max_output_bytes'],
                                     'remaining_value_bytes': result.get('max_value_bytes')},
                  response_codec={'CHOICE': 'index', 'PRESENCE': 'presence_index', 'VALUE': 'json_value', 'COUNT': 'count'}[result['kind']])
    if result.get('role'):
        packet['hole_role'] = result['role']
    if 'selected_contains_constraint' in result:
        packet['domain_restrictions']=[dict(
            instruction='Respect the matching/nonmatching branch already selected for this value.',
            selected_contains_constraint=result['selected_contains_constraint'])]
    if result['path']+'/@type' in result['committed'] and 'schema_constraints' in result:
        packet['schema_constraints']['local']=result['schema_constraints']
    if result.get('role')=='json_type':
        packet['description']='Choose the JSON type of the value required by the request. The engine will ask for its contents separately.'
        packet['generation_limits']['max_unconstrained_nesting']=result['max_unconstrained_nesting']
        packet['generation_limits']['unconstrained_nesting']=result['unconstrained_nesting']
    if case.get('numeric_profile') is not None:
        packet['generation_limits']['numeric_profile']=case['numeric_profile']
    if result.get('role') == 'additional_properties':
        packet['domain_restrictions'] = [{'instruction': 'Return only additional fields explicitly supported by the task. Return {} when none are requested. Never repeat declared keys.', 'excluded_keys': result['excluded_keys']}]
        packet['schema_constraints'] = {'local': result['schema_constraints'], 'document': case['schema']}
    if result.get('role') in {'additional_field_presence','additional_field_key'}:
        packet['description']=('Choose whether the request requires another field in this object.' if result['role']=='additional_field_presence' else 'Supply the name of the next additional field as a canonical JSON string. The generator will ask for its value separately.')
        packet['domain_restrictions']=[dict(instruction=packet['description'],blocked_keys=result['blocked_keys'])]
        if result['role']=='additional_field_key':packet['schema_constraints']['local']=result['schema_constraints']
    if result.get('role') in {'contains_partition','contains_count'}:
        evidence = ({'matching_schema':result['matching_schema']} if 'matching_schema' in result
                    else {'matching_values':result['matching_values']})
        restriction = dict(evidence, instruction=(
            'Choose whether this item should satisfy the matching condition. Its value is requested next.'
            if result['role']=='contains_partition' else
            'Choose how many final items should satisfy the matching condition.'))
        if result['role']=='contains_count':restriction['total_items']=result['total_items']
        if 'matching_field' in result:
            restriction['matching_field']=result['matching_field']
            restriction['instruction']=(
                'Choose whether this record should have its named field satisfy the matching condition. The engine will ask for its fields next.'
                if result['role']=='contains_partition' else
                'Choose how many final records should have their named field satisfy the matching condition.')
        packet['domain_restrictions']=[restriction]
    if result['kind'] == 'COUNT':
        packet['domain_restrictions'] = [{'min_count': result['min_count'], 'max_count': result['max_count']}]
    if 'excluded_wires' in result:
        packet.setdefault('domain_restrictions',[]).append(dict(instruction='Choose a distinct JSON value. These canonical JSON values are unavailable for this hole. Use compact JSON, raw Unicode, and lexicographically sorted object keys. If the source requires a duplicate, report !FAIL SOURCE_SCHEMA_CONFLICT.',excluded_json_wires=result['excluded_wires']))
    if 'options' in result:
        packet['options'] = [{'value': parse_json(v['serialized_json']) if result.get('role') in {'literal_choice','conditional_choice'} and isinstance(v,dict) and 'serialized_json' in v else v} for v in result['options']]
    return packet


def run(case, wire_filter=None):
    trace = []
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        schema_file, artifact_file, answers_file = [directory / n for n in ('schema.json', 'artifact.json', 'answers.json')]
        schema_file.write_text(exact_json(case['schema']))
        compiled = compile_schema(schema_file,case['max_output_bytes'],case.get('numeric_profile'),case.get('generation_limits'))
        if compiled['status'] == 'error':
            result = compiled
        else:
            artifact_file.write_text(exact_json(compiled['artifact']))
            answers = []
            while True:
                answers_file.write_text(exact_json(answers))
                result = invoke(RUNTIME, artifact_file, answers_file)
                if result['status'] != 'need_input':
                    break
                step = len(answers)
                if step >= len(case['script']):
                    raise AssertionError(f"{case['id']}: missing script for {result}")
                script = case['script'][step]
                assert (result['path'], result['kind']) == (script['path'], script['kind']), (case['id'], result, script)
                packet = prompt_packet(case, result, step)
                response = copy.deepcopy(script['response'])
                wire = '\n!FAIL ' + response['failure'] if isinstance(response, dict) and 'failure' in response else json.dumps(response, ensure_ascii=False)
                if wire_filter is not None:
                    wire = wire_filter(result, wire)
                trace.append({'packet': packet, 'prompt': render(packet, encoder=exact_json), 'scripted_final_answer': wire,
                              'backend_completion_event': 'simulated'})
                parsed = parse_final(wire)
                if result.get('response_codec') in ('json_object_text', 'json_number_text', 'json_value_text') and not (isinstance(response, dict) and 'failure' in response):
                    if result['response_codec'] == 'json_object_text' and not isinstance(parsed, dict):
                        raise ValueError('Expected object response')
                    answers.append(wire)
                else:
                    answers.append(parsed)
            assert len(answers) == len(case['script']), f"{case['id']}: unused script"
    expected = case['expected']
    assert result['status'] == expected['status'], (case['id'], result)
    schema_valid = None
    semantic_match = None
    if result['status'] == 'success':
        schema_valid = validator_for(case['schema']).is_valid(result['value'])
        assert schema_valid, (case['id'], result)
        reference = json.loads(json.dumps(expected['value']), parse_float=Decimal)
        assert result['value'] == reference, (case['id'], result)
        semantic_reference = json.loads(json.dumps(case.get('semantic_reference', expected['value'])), parse_float=Decimal)
        semantic_match = result['value'] == semantic_reference
        assert semantic_match == expected.get('semantic_match', True)
    else:
        assert result['code'] == expected['code'], (case['id'], result)
        assert 'value' not in result
    return {'id': case['id'], 'execution': 'scripted_cpu_integration', 'origin': case['origin'],
            'result': result, 'schema_valid': schema_valid, 'semantic_match_to_fixture': semantic_match,
            'trace': trace, 'checks_passed': True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    tasks = json.loads((ROOT / 'implementation/tasks/semantic_tasks.json').read_text())
    results = [run(c) for c in tasks['cases']]
    args.output.write_text(exact_json({'note': 'No LLM calls. Fixture matches test the handoff, not learned semantic accuracy.', 'cases': results}) + '\n')
    for r in results:
        print(r['id'], r['result']['status'], 'schema_valid=', r['schema_valid'], 'semantic_fixture_match=', r['semantic_match_to_fixture'])

if __name__ == '__main__':
    main()
