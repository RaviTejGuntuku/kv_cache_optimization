"""Native prefixes expose committed bytes and preserve accepted string spelling."""
import json
import subprocess
import tempfile
from pathlib import Path
import unittest
from implementation.runtime_session import RuntimeSession
from implementation.tests.test_finite import COMPILER
from implementation.tests import test_finite as finite
from implementation.run_semantic_tasks import exact_json


class RuntimePrefixTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def artifact(self, schema, budget=256):
        source=self.root/'schema.json';source.write_text(json.dumps(schema))
        result=subprocess.run([str(COMPILER),str(source),str(budget)],capture_output=True,text=True)
        compiled=json.loads(result.stdout)
        self.assertEqual(compiled['status'],'compiled',compiled)
        path=self.root/'plan.json';path.write_text(json.dumps(compiled['artifact']))
        return path

    def test_nested_prefix_and_unicode_escape_are_preserved(self):
        schema={'type':'object','properties':{
            'a':{'const':1},'m':{'type':'array','minItems':2,'maxItems':2,
                'items':{'type':'string','minLength':1,'maxLength':2}},'z':{'const':True}},
                'required':['a','m','z'],'additionalProperties':False}
        with RuntimeSession(self.artifact(schema),expose_prefix=True) as runtime:
            first=runtime.receive()
            self.assertEqual(first['json_prefix'],'{"a":1,"m":[')
            self.assertEqual(first['response_codec'],'json_value_text')
            runtime.send('"\\u0061"')
            second=runtime.receive()
            self.assertEqual(second['json_prefix'],'{"a":1,"m":["\\u0061",')
            runtime.send('"b"')
            final=runtime.receive()
            self.assertEqual(final['status'],'success',final)
            self.assertEqual(final['json_text'],'{"a":1,"m":["\\u0061","b"],"z":true}')
            self.assertEqual(final['value'],{'a':1,'m':['a','b'],'z':True})
            self.assertEqual(final['output_bytes'],len(final['json_text'].encode()))

    def test_legacy_decoded_string_protocol_unchanged(self):
        with RuntimeSession(self.artifact({'type':'string'})) as runtime:
            request=runtime.receive();self.assertNotIn('json_prefix',request)
            self.assertNotIn('response_codec',request)
            runtime.send('a')
            final=runtime.receive();self.assertEqual(final['value'],'a')
            self.assertNotIn('json_text',final)

    def test_regex_string_and_ready_handshake(self):
        ready=[]
        with RuntimeSession(self.artifact({'type':'string','pattern':'^[a-z]+$'}),
                expose_prefix=True,on_ready=lambda:ready.append(True)) as runtime:
            request=runtime.receive();self.assertEqual(request['json_prefix'],'')
            self.assertEqual(request['response_codec'],'json_value_text')
            runtime.send('"abc"');final=runtime.receive()
            self.assertEqual(final['json_text'],'"abc"')
            self.assertEqual(ready,[True])

    def test_bad_wire_and_decoded_length_still_rejected(self):
        for wire in ('[]','"ab"','"\\u0061\\u0062"','"unterminated'):
            with self.subTest(wire=wire),RuntimeSession(self.artifact(
                    {'type':'string','maxLength':1}),expose_prefix=True) as runtime:
                runtime.receive();runtime.send(wire);final=runtime.receive()
                self.assertEqual(final['status'],'error',final)
                self.assertEqual(final['code'],'MODEL_OUTPUT_INVALID',final)


class NativeStreamFrontierTests(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def stream(self, schema, wire, chunk=1, budget=4096, rejected=(), artifact_mutator=None):
        import subprocess
        compiled=self.compile(schema,budget)
        self.assertEqual(compiled['status'],'compiled',compiled)
        if artifact_mutator is not None:artifact_mutator(compiled['artifact'])
        path=self.path/'stream.json';path.write_text(exact_json(compiled['artifact']))
        process=subprocess.Popen([str(finite.RUNTIME),str(path),'--interactive-stream'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        def receive():
            line=process.stdout.readline()
            self.assertTrue(line,process.stderr.read() if process.poll() is not None else '')
            return json.loads(line)
        def send(command):
            process.stdin.write(json.dumps(command)+'\n');process.stdin.flush()
            return receive()
        desired=wire.encode();events=[]
        try:
            event=receive()
            self.assertEqual(event['status'],'need_stream_input',event)
            initial=bytes(event['prefix_bytes'])
            bad=[candidate.encode()[len(initial):] for candidate in rejected if candidate.encode().startswith(initial)]
            if bad:
                mask=send({'op':'mask','vocabulary':[list(token) for token in bad]})
                self.assertEqual(mask['allowed'],[False]*len(bad),mask)
            if desired.startswith(initial) and len(initial)<len(desired):
                remainder=desired[len(initial):]
                registered=send({'op':'register_vocabulary','vocabulary':[list(remainder),[],[255]]})
                self.assertEqual(registered['status'],'stream_vocabulary')
                self.assertEqual(registered['size'],3)
                self.assertIsNone(registered['completion_token_upper_bound'])
                mask=send({'op':'mask'})
                self.assertEqual(mask['allowed'],[True,False,False])
            while True:
                self.assertEqual(event['status'],'need_stream_input',event)
                prefix=bytes(event['prefix_bytes']);events.append(event)
                self.assertTrue(desired.startswith(prefix),(prefix,desired))
                if len(prefix)==len(desired):
                    self.assertTrue(event['can_finish'],event)
                    final=send({'op':'finish'})
                    self.assertEqual(final['status'],'success',final)
                    self.assertEqual(final['json_text'],wire)
                    self.assertEqual(final['value'],json.loads(wire))
                    break
                token=desired[len(prefix):len(prefix)+chunk]
                mask=send({'op':'mask','vocabulary':[list(token),[],[0xff]]})
                self.assertEqual(mask['status'],'stream_mask')
                self.assertEqual(mask['allowed'],[True,False,False],(prefix,token,mask))
                event=send({'op':'accept','bytes':list(token)})
            process.wait(timeout=5)
            self.assertEqual(process.returncode,0)
            return events
        finally:
            process.stdin.close()
            if process.poll() is None:process.terminate();process.wait(timeout=5)
            process.stdout.close();process.stderr.close()

    def test_complete_value_lexemes_and_boundary_whitespace(self):
        schema={'type':'object','properties':{'id':{'type':'string','pattern':'^INSP-[A-Z0-9]{4}$'},
                    'count':{'type':['string','null']}},'required':['id','count'],'additionalProperties':False}
        wire='{"id":"INSP-A1B2" , "count": "42"}'
        events=self.stream(schema,wire,chunk=1000)
        self.assertEqual(bytes(events[0]['prefix_bytes']),b'{"id":')
        # The string opening and the whole regex prefix remain in the sampled token.
        self.assertIn(32,events[0]['allowed_bytes'])
        self.assertIn(34,events[0]['allowed_bytes'])

    def test_enum_prefix_is_not_forced(self):
        events=self.stream({'enum':['prefixA','prefixB']},'"prefixA"')
        self.assertEqual(events[0]['prefix_bytes'],[])

    def test_whitespace_does_not_split_keywords_or_numbers(self):
        self.stream({'enum':[True,False]},' true',chunk=1000,rejected=('tr ue','tru e','fa lse'))
        self.stream({'type':'integer','minimum':10,'maximum':20},' 12',chunk=1000,rejected=('1 2','- 12'))

    def test_whitespace_does_not_bypass_string_uniqueness(self):
        schema={'type':'array','items':{'type':'string','pattern':'^[ab]$'},
                'uniqueItems':True,'minItems':2,'maxItems':2}
        self.stream(schema,'[ "a" , "b" ]',chunk=1000,rejected=('[ "a", "a"]',))

    def test_finite_overlapping_numeric_prefixes(self):
        for wire in ('1','10'):
            self.stream({'enum':[1,10]},wire)

    def test_optional_fields_and_incremental_array(self):
        schema={'type':'object','additionalProperties':False,
            'properties':{'a':{'type':'array','minItems':0,'maxItems':3,
                             'items':{'enum':['x','y']}},'b':{'type':'boolean'}},
            'required':['a']}
        for wire in ('{"a":[]}','{"a":["x"]}','{"a":["x","y"],"b":true}'):
            for chunk in (1,7,1000):self.stream(schema,wire,chunk)

    def test_partial_utf8_and_token_crossing_boundaries(self):
        schema={'type':'object','properties':{'name':{'type':'string'},'tail':{'const':True}},
                'required':['name','tail'],'additionalProperties':False}
        for chunk in (1,2,1000):self.stream(schema,'{"name":"é🦊","tail":true}',chunk)

    def test_required_suffix_reservation(self):
        schema={'type':'array','items':{'type':'string','minLength':2},'minItems':2,'maxItems':3}
        self.stream(schema,'["ab","cd"]',budget=11)

    def test_dispatch_and_independent_object_fragments(self):
        from implementation.tests.test_mvp_constructor_gaps import MvpConstructorGaps
        schema=MvpConstructorGaps.independent(self)
        self.stream(schema,'{"a":true,"x":"x","b":true,"y":"long"}',chunk=1000)
        self.stream(schema,'{"a":false,"b":false}',chunk=1)

    def test_nested_objects_under_tight_budget(self):
        schema={'type':'object','additionalProperties':False,
                'properties':{'a':{'type':'object','additionalProperties':False,
                                   'properties':{'x':{'type':'string','minLength':1}},'required':['x']},
                              'z':{'const':0}},'required':['a','z']}
        wire='{"a":{"x":"b"},"z":0}'
        self.stream(schema,wire,budget=len(wire),rejected=('["a"]','["b","b"]'))

    def test_literal_objects_are_not_mistaken_for_plan_nodes(self):
        self.stream({'const':{'op':'not-a-plan','min_bytes':2}},'{"min_bytes":2,"op":"not-a-plan"}')

    def test_optional_dependencies_preserve_valid_choices(self):
        schema={'type':'object','properties':{'a':{'type':'boolean'},'b':{'type':'boolean'}},
                'additionalProperties':False,'dependentRequired':{'a':['b']}}
        for wire in ('{}','{"b":true}','{"a":true,"b":false}'):
            self.stream(schema,wire)

    def test_counted_objects(self):
        schema={'type':'object','properties':{'a':{'type':'boolean'},'b':{'type':'boolean'}},
                'additionalProperties':False,'minProperties':1,'maxProperties':1}
        self.stream(schema,'{"a":true}',rejected=('{}','{"a":true,"b":false}'));self.stream(schema,'{"b":false}')

    def test_finite_matching_and_unique_arrays(self):
        for unique in (False,True):
            schema={'type':'array','items':{'enum':['a','b','c']},'minItems':1,'maxItems':3,
                    'contains':{'const':'b'},'minContains':1,'maxContains':1,'uniqueItems':unique}
            for wire in ('["b"]','["a","b"]','["b","c","a"]'):
                self.stream(schema,wire,budget=len(wire),rejected=('["a"]','["b","b"]'))

    def test_open_objects_and_key_exclusions(self):
        schema={'type':'object','properties':{'a':{'const':1}},
                'additionalProperties':{'type':'string'}}
        for wire in ('{}','{"a":1}','{"k":"v"}','{"a":1,"k":"v","z":"é"}'):
            self.stream(schema,wire,chunk=1,budget=max(24,len(wire)),rejected=('{"a":"x"}','{"k":"v","k":"w"}'))

    def test_dictionary_patterns_counts_and_required_keys(self):
        schema={'type':'object','patternProperties':{'^(a|long)$':{'const':0}},
                'additionalProperties':False,'minProperties':2,'maxProperties':2}
        for wire in ('{"a":0,"long":0}','{"long":0,"a":0}'):
            self.stream(schema,wire,budget=len(wire),rejected=('{"a":0,"a":0}','{"a":0}'))
        schema={'type':'object','patternProperties':{'^x_[a-z]+$':{'type':'string'}},
                'additionalProperties':False,'required':['x_a'],'minProperties':2,'maxProperties':3}
        self.stream(schema,'{"x_a":"one","x_b":"two"}',budget=40)

    def test_unconstrained_json_and_open_nested_values(self):
        for wire in ('null','42','[true,{"x":false}]','{"a":["b",2]}'):
            self.stream({},wire,chunk=3,budget=40)

    def test_integer_wire_domain(self):
        self.stream({'type':'integer'},'1e3',budget=10,rejected=('1.5',))

    def test_distinct_dfa_arrays_and_matching_partitions(self):
        schema={'type':'array','items':{'type':'string','pattern':'^(a|bb|ccc)$'},
                'uniqueItems':True,'minItems':2,'maxItems':3}
        self.stream(schema,'["bb","a"]',budget=10,rejected=('["a","a"]',))
        schema.update(contains={'const':'a'},minContains=1,maxContains=1)
        self.stream(schema,'["ccc","a","bb"]',budget=16,rejected=('["bb","ccc"]','["a","bb","a"]'))
        self.stream(schema,'["a","bb"]',budget=10)

    def test_nonfinite_partitioned_arrays(self):
        schema={'type':'array','items':{'type':'string','pattern':'^[abc]+$'},
                'contains':{'pattern':'^a'},'minContains':1,'maxContains':1,'minItems':2,'maxItems':3}
        self.stream(schema,'["bc","abc"]',budget=12,rejected=('["bc","bc"]','["a","abc"]'))

    def test_finite_frontier_masks_match_independent_validator(self):
        import itertools
        from jsonschema import Draft202012Validator
        schemas=[
            {'type':'array','items':{'enum':['a','b','c']},'minItems':1,'maxItems':3,
             'uniqueItems':True,'contains':{'const':'b'},'minContains':1,'maxContains':1},
            {'type':'object','properties':{'a':{'type':'boolean'},'b':{'type':'boolean'}},
             'additionalProperties':False,'minProperties':1,'maxProperties':1},
        ]
        schemas.append({'type':'array','items':{'type':'string','pattern':'^(a|bb|ccc)$'},
                        'uniqueItems':True,'contains':{'pattern':'^[ab]'},'minContains':1,'maxContains':2,'maxItems':3})
        populations=[
            [list(items) for n in range(4) for items in itertools.product(['a','b','c'],repeat=n)],
            [dict((name,value) for name,value in zip(('a','b'),values) if value is not None)
             for values in itertools.product((None,False,True),repeat=2)],
        ]
        populations.append([list(items) for n in range(4) for items in itertools.product(['a','bb','ccc'],repeat=n)])
        for schema,population in zip(schemas,populations):
            compiled=self.compile(schema,100);self.assertEqual(compiled['status'],'compiled',compiled)
            path=self.path/'exhaustive-stream.json';path.write_text(exact_json(compiled['artifact']))
            process=subprocess.Popen([str(finite.RUNTIME),str(path),'--interactive-stream'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                event=json.loads(process.stdout.readline());prefix=bytes(event['prefix_bytes'])
                wires=[exact_json(value).encode() for value in population]
                tokens=[list(wire[len(prefix):]) if wire.startswith(prefix) else [255] for wire in wires]
                process.stdin.write(json.dumps({'op':'mask','vocabulary':tokens})+'\n');process.stdin.flush()
                mask=json.loads(process.stdout.readline())['allowed']
                self.assertEqual(mask,[Draft202012Validator(schema).is_valid(value) for value in population])
            finally:
                process.stdin.close();process.terminate();process.wait(timeout=5)
                process.stdout.close();process.stderr.close()

    def test_scalar_preparation_uses_local_not_document_byte_allowance(self):
        def large_document(artifact):
            artifact['max_output_bytes']=200000000
            artifact['plan']['completion_max_bytes']=4
        self.stream({'type':'string'},'"x"',artifact_mutator=large_document,rejected=('"xxx"',))

    def test_trie_masks_and_byte_fallback_completion_bound(self):
        from jsonschema import Draft202012Validator
        schemas=[{'type':'string'},
            {'type':'array','items':{'type':'string','pattern':'^[abc]+$'},'uniqueItems':True,
             'contains':{'pattern':'^a'},'minContains':1,'maxContains':1,'minItems':2,'maxItems':3},
            {'type':'object','patternProperties':{'^[abc]+$':{'type':'boolean'}},
             'additionalProperties':False,'minProperties':2,'maxProperties':3}]
        vocabulary=[[byte] for byte in range(256)]+[[],list(b'abc'),list(b'"a","b"]'),list(b'abc')]
        for schema in schemas:
            compiled=self.compile(schema,40);self.assertEqual(compiled['status'],'compiled',compiled)
            path=self.path/'adversarial-stream.json';path.write_text(exact_json(compiled['artifact']))
            process=subprocess.Popen([str(finite.RUNTIME),str(path),'--interactive-stream'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            def send(command):
                process.stdin.write(json.dumps(command)+'\n');process.stdin.flush()
                return json.loads(process.stdout.readline())
            try:
                event=json.loads(process.stdout.readline())
                registry=send({'op':'register_vocabulary','vocabulary':vocabulary,'eos_id':256})
                bound=registry['completion_token_upper_bound']
                self.assertEqual(registry['single_byte_coverage'],256)
                self.assertEqual(bound,41-len(event['prefix_bytes']))
                steps=0
                while True:
                    trie=send({'op':'mask'});direct=send({'op':'mask','vocabulary':vocabulary})
                    self.assertEqual(trie['allowed'],direct['allowed'])
                    self.assertLessEqual(trie['completion_token_upper_bound'],bound-steps)
                    candidates=[i for i,allowed in enumerate(trie['allowed']) if allowed]
                    if not candidates:
                        self.assertTrue(trie['can_finish'],trie)
                        result=send({'op':'finish'});steps+=1
                        self.assertEqual(result['status'],'success',result)
                        self.assertTrue(Draft202012Validator(schema).is_valid(result['value']))
                        break
                    # Deliberately avoid completion while another legal token exists.
                    preferred=[i for i in candidates if vocabulary[i] not in ([34],[93],[125])]
                    token=max(preferred or candidates)
                    event=send({'op':'accept','bytes':vocabulary[token]});steps+=1
                    self.assertEqual(event['status'],'need_stream_input',event)
                    self.assertLess(steps,bound)
                self.assertLessEqual(steps,bound)
            finally:
                process.stdin.close()
                if process.poll() is None:process.terminate()
                process.wait(timeout=5);process.stdout.close();process.stderr.close()

    def test_ambiguous_union_retains_alternatives(self):
        schema={'anyOf':[{'type':'string','pattern':'^ab$'},
                         {'type':'string','pattern':'^ac$'}]}
        self.stream(schema,'"ab"');self.stream(schema,'"ac"')


if __name__=='__main__':unittest.main()
