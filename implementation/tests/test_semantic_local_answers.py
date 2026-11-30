"""Atomic semantic answers use local constructor masks and commit exactly once."""
import json
import subprocess
import unittest
from jsonschema import Draft202012Validator
from implementation.tests import test_finite as finite
from implementation.run_semantic_tasks import exact_json

class SemanticLocalAnswers(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def start(self,schema,budget=256):
        compiled=self.compile(schema,budget);self.assertEqual(compiled['status'],'compiled',compiled)
        path=self.path/'semantic.json';path.write_text(exact_json(compiled['artifact']))
        process=subprocess.Popen([str(finite.RUNTIME),str(path),'--interactive-semantic-ready'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        def cleanup():
            process.stdin.close()
            if process.poll() is None:process.terminate()
            process.wait(timeout=5);process.stdout.close();process.stderr.close()
        self.addCleanup(cleanup)
        self.assertEqual(json.loads(process.stdout.readline()),{'status':'ready'})
        self.process=process
        return self.send({'op':'start'})

    def send(self,value):
        self.process.stdin.write(json.dumps(value)+'\n');self.process.stdin.flush()
        line=self.process.stdout.readline();self.assertTrue(line)
        return json.loads(line)

    def mask(self,*wires):
        return self.send({'op':'mask','vocabulary':[list(w.encode()) for w in wires]})['allowed']

    def test_optional_scalar_null_and_missing_are_distinct(self):
        schema={'type':'object','properties':{'answer':{'type':['string','null']}},'additionalProperties':False}
        request=self.start(schema);self.assertEqual(request['kind'],'OPTIONAL_VALUE')
        self.assertTrue(request['allow_missing']);self.assertEqual(request['value_max_bytes'],245)
        self.assertEqual(self.mask('null','"MISSING"','{"missing":true}','false'),[True,True,True,False])
        event=self.send({'op':'accept','bytes':list(b'null')})
        self.assertEqual(event['status'],'need_local_input');self.assertTrue(event['can_finish'])
        final=self.send({'op':'finish'});self.assertEqual(final['value'],{'answer':None})
        Draft202012Validator(schema).validate(final['value'])

    def test_optional_list_is_one_answer_and_can_be_missing(self):
        schema={'type':'object','properties':{'tags':{'type':'array','items':{'enum':['a','b']},
            'minItems':1,'maxItems':2,'uniqueItems':True}},'additionalProperties':False}
        request=self.start(schema);self.assertEqual(request['kind'],'OPTIONAL_VALUE')
        self.assertEqual(self.mask('["a","b"]','["a","a"]','[]','{"missing":true}'),[True,False,False,True])
        result=self.send('{"missing":true}');self.assertEqual(result['value'],{})

    def test_complete_list_retains_contains_and_bounds(self):
        schema={'type':'array','items':{'enum':['a','b','c']},'uniqueItems':True,
            'contains':{'const':'a'},'minContains':1,'maxContains':1,'minItems':2,'maxItems':3}
        request=self.start(schema);self.assertEqual(request['kind'],'LIST_VALUE')
        self.assertEqual(self.mask('["a","b"]','["b","c"]','["a","a"]','["a"]'),[True,False,False,False])
        final=self.send('["a","b"]');self.assertEqual(final['status'],'success')
        Draft202012Validator(schema).validate(final['value'])

    def test_vocabulary_reused_and_no_forced_local_prefix(self):
        schema={'type':'object','properties':{'a':{'type':'string','pattern':'^X[AB]$'},
            'b':{'type':'array','items':{'type':'boolean'},'minItems':1,'maxItems':2}},
            'additionalProperties':False}
        request=self.start(schema);self.assertEqual(request['path'],'/a')
        registry=self.send({'op':'register_vocabulary','vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256})
        self.assertEqual(registry['single_byte_coverage'],256)
        self.assertEqual(registry['completion_token_upper_bound'],request['max_value_bytes']+1)
        event=self.send({'op':'accept','bytes':[34]});self.assertEqual(event['prefix_bytes'],[34])
        self.send({'op':'accept','bytes':list(b'XA"')});request=self.send({'op':'finish'})
        self.assertEqual(request['kind'],'OPTIONAL_VALUE');self.assertEqual(request['path'],'/b')
        mask=self.send({'op':'mask'});self.assertEqual(len(mask['allowed']),257)
        final=self.send('[true,false]');self.assertEqual(final['value'],{'a':'XA','b':[True,False]})

    def test_distinct_matching_strings_are_one_list(self):
        schema={'type':'array','items':{'type':'string','pattern':'^[abc]+$'},
                'uniqueItems':True,'contains':{'pattern':'^a'},'minContains':1,
                'maxContains':1,'minItems':2,'maxItems':3}
        request=self.start(schema);self.assertEqual(request['kind'],'LIST_VALUE')
        self.assertEqual(self.mask('["a","b"]','["a","a"]','["a","ab"]','["b","c"]'),
                         [True,False,False,False])
        result=self.send('["a","b"]');Draft202012Validator(schema).validate(result['value'])

    def test_simple_tuple_is_one_list(self):
        schema={'type':'array','prefixItems':[{'type':'string'},{'type':'boolean'}],
                'items':False,'minItems':2,'maxItems':2}
        request=self.start(schema);self.assertEqual(request['kind'],'LIST_VALUE')
        self.assertEqual(self.mask('["x",true]','[true,"x"]','["x"]'),[True,False,False])
        result=self.send('["x",true]');Draft202012Validator(schema).validate(result['value'])

    def test_invalid_answer_fails_without_retry(self):
        self.start({'type':'array','items':{'type':'boolean'},'minItems':1,'maxItems':1})
        failure=self.send('[]');self.assertEqual(failure['code'],'MODEL_OUTPUT_INVALID')

    def test_completion_bound_survives_uncooperative_whitespace(self):
        request=self.start({'type':'array','items':{'enum':['a','b']},'minItems':1,'maxItems':2},budget=12)
        self.send({'op':'register_vocabulary','vocabulary':[[i] for i in range(256)]+[[]],'eos_id':256})
        count=0
        while True:
            mask=self.send({'op':'mask'});allowed=[i for i,v in enumerate(mask['allowed']) if v]
            if not allowed:
                self.assertTrue(mask['can_finish']);final=self.send({'op':'finish'});break
            token=32 if 32 in allowed else allowed[0]
            event=self.send({'op':'accept','bytes':[token]});count+=1
            self.assertLess(count,request['max_value_bytes']+1)
        self.assertEqual(final['status'],'success')
        self.assertLessEqual(count+1,request['max_value_bytes']+1)

if __name__=='__main__':unittest.main()
