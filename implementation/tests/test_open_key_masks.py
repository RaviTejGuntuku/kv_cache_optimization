"""Native open-object construction excludes keys before value generation."""
import json
import unittest
from implementation.tests import test_finite as finite
from implementation.live_pilot import execute
from implementation.mask_client import MaskClient


class OpenKeyTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_key_mask_prevents_declared_and_previous_keys_without_retry(self):
        schema={'type':'object','properties':{'fixed':{'const':'x'},'forbidden':False},'required':['fixed']}
        case=dict(id='fresh-keys',schema=schema,task='Add two fields.',source='',max_output_bytes=100)
        vocabulary=['"fixed"','"forbidden"','"new"','"next"','EOS']
        path=self.path/'keys.json';path.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=4)))
        generated=[]
        with MaskClient(path) as client:
            def provider(packet,decision):
                if decision.get('role')=='additional_field_presence':return dict(wire='1' if len(generated)<2 else '0')
                if decision.get('role')!='additional_field_key':return dict(wire='0')
                if not generated:
                    client.command(op='compile',id='keys',spec=dict(kind='dfa',byte_dfa=decision['byte_dfa'],max_value_bytes=100))
                identity=str(len(generated))
                state=client.command(op='start',id=identity,domain='keys',max_tokens=2,
                    max_value_bytes=decision['max_value_bytes'],excluded_wires=decision['excluded_wires'])
                self.assertNotIn(0,state['allowed']);self.assertNotIn(1,state['allowed'])
                if generated:self.assertNotIn(2,state['allowed'])
                while state['status']=='pending':
                    state=client.command(op='accept',id=identity,token=min(state['allowed']),
                        position=state['position'],generation=state['generation'])
                self.assertEqual(state['status'],'complete')
                generated.append(state['wire']);return dict(wire=state['wire'])
            result=execute(case,provider)
        self.assertEqual(result['result']['value'],{'fixed':'x','new':0,'next':0})
        self.assertTrue(result['schema_valid'])
        self.assertEqual(generated,['"new"','"next"'])

    def test_fresh_key_minimum_accounts_for_exhausted_short_strings(self):
        # Every canonical string fitting three bytes is excluded, including DEL.
        keys=['']+[chr(c) for c in range(0x20,0x80) if c not in (34,92)]
        schema={'type':'object','properties':dict.fromkeys(keys,False)}
        artifact=self.compile(schema,7)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['value'],{})
        artifact=self.compile(schema,8)['artifact']
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'"xx"','0'])['value'],{'xx':0})

    def test_pattern_keys_ignore_literal_exclusions_and_still_block_duplicates(self):
        from implementation.probe_generation import steer
        from implementation.run_semantic_tasks import exact_json
        schema={'type':'object','required':['image'],'properties':{'image':{'type':'string'}},
                'patternProperties':{'^(createoptions|createOptions)[0-9]*$':{'type':'string'}},
                'additionalProperties':False}
        target={'image':'container:1','createOptions':'{}','createOptions1':'{}'}
        vocabulary=['"image"','"createOptions"','"createOptions1"','"unrelated"','EOS']
        path=self.path/'keys.json';path.write_text(json.dumps(dict(vocabulary=vocabulary,eos_id=4)))
        generated=[]
        with MaskClient(path) as client:
            def provider(packet,decision):
                wire=exact_json(steer(target,decision))
                if decision.get('role')!='additional_field_key':return dict(wire=wire)
                identity=str(len(generated))
                client.command(op='compile',id=identity,spec=dict(kind='dfa',byte_dfa=decision['byte_dfa'],
                    max_value_bytes=decision.get('domain_max_bytes',200)))
                state=client.command(op='start',id=identity,domain=identity,max_tokens=2,
                    max_value_bytes=decision['max_value_bytes'],excluded_wires=decision['excluded_wires'])
                self.assertEqual(state.get('allowed'),[1,2] if not generated else [2],state)
                for token in [vocabulary.index(wire),4]:
                    state=client.command(op='accept',id=identity,token=token,
                        position=state['position'],generation=state['generation'])
                self.assertEqual(state['status'],'complete')
                generated.append(state['wire'])
                return dict(wire=state['wire'])
            result=execute(dict(id='azure-pattern-key-regression',schema=schema,task='',source='',max_output_bytes=200),provider)
        self.assertEqual(result['result'].get('value'),target,result['result'])
        self.assertTrue(result['schema_valid'])
        self.assertEqual(generated,['"createOptions"','"createOptions1"'])
