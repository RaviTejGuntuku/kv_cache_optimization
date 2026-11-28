"""Reference reachability, not model accuracy: the filler deliberately sees fixtures."""
import unittest
from decimal import Decimal
from implementation.live_pilot import execute
from implementation.run_semantic_tasks import ROOT, parse_json, exact_json
from implementation.schema_validation import validator_for


MISSING=object()


def at_pointer(value,pointer):
    for key in pointer.split('/')[1:]:
        key=key.replace('~1','/').replace('~0','~')
        if isinstance(value,list):value=value[int(key)]
        elif isinstance(value,dict):value=value.get(key,MISSING)
        else:return MISSING
    return value


def reference_answer(reference,decision):
    value=at_pointer(reference,decision['path'])
    if decision.get('role') in {'additional_field_presence','additional_field_key'}:
        keys=[key for key in value if key not in decision['blocked_keys']]
        return int(bool(keys)) if decision['role']=='additional_field_presence' else keys[0]
    if decision['kind']=='PRESENCE':
        return decision['options'].index('omit' if value is MISSING else 'include')
    if decision['kind']=='COUNT':return len(value)
    if decision['kind']=='CHOICE':
        for index,option in enumerate(decision['options']):
            if decision.get('role')=='conditional_choice' and isinstance(option,dict) and 'serialized_json' in option:
                option=parse_json(option['serialized_json'])
            if decision.get('role')=='literal_choice':
                matches=validator_for({'const':parse_json(option['serialized_json'])}).is_valid(value)
            elif isinstance(option,dict) and 'schema_json' in option:
                matches=validator_for(parse_json(option['schema_json'])).is_valid(value)
            elif isinstance(option,dict) and 'type' in option:
                matches=validator_for(option).is_valid(value)
            elif isinstance(option,dict) and 'present' in option:
                matches=(value is MISSING if not option['present'] else value==option['value'])
            else:matches=value==option
            if matches:return index
        raise AssertionError(('Reference has no choice',decision,value))
    if decision.get('role')=='additional_properties':
        return {key:v for key,v in value.items() if key not in decision['excluded_keys']}
    if value is MISSING:raise AssertionError(('Missing fixture field',decision))
    return value


def canonical_reference(value):
    """Fixture serialization only; never repairs a live model response."""
    from implementation.grouped_filler import scalar_wire
    if isinstance(value,dict):
        return '{'+','.join(exact_json(key)+':'+canonical_reference(value[key]) for key in sorted(value))+'}'
    if isinstance(value,list):return '['+','.join(map(canonical_reference,value))+']'
    return scalar_wire(value)


class ProfileBenchmarkReachability(unittest.TestCase):
    def test_eighteen_original_references_remain_reachable(self):
        manifest=parse_json((ROOT/'docs/benchmark_contract_tasks/tasks.json').read_text())
        ids={'T01','T02','T03','T05','T06','T07','T08','T09','T10','T11','T12','T13','T14','T15','T16','T17','T18','T19'}
        for task in manifest['tasks']:
            if task['id'] not in ids:continue
            with self.subTest(task=task['id']):
                case=dict(id=task['id'],schema=task['schema'],task='',source='',max_output_bytes=8192,
                          numeric_profile=dict(significant_digits=16,min_order=-12,max_order=12))
                def provider(packet,decision):
                    answer=reference_answer(task['reference'],decision)
                    if 'excluded_wires' in decision:
                        wire=canonical_reference(answer)
                    else:wire=format(answer.normalize(),'f') if isinstance(answer,Decimal) else exact_json(answer)
                    return dict(wire=wire)
                result=execute(case,provider)
                self.assertEqual(result['result']['status'],'success',result['result'])
                self.assertTrue(result['schema_valid'])
                self.assertEqual(result['result']['value'],task['reference'])
