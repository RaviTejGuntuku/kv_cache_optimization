"""Native prefixes expose committed bytes and preserve accepted string spelling."""
import json
import subprocess
import tempfile
from pathlib import Path
import unittest
from implementation.runtime_session import RuntimeSession
from implementation.tests.test_finite import COMPILER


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


if __name__=='__main__':unittest.main()
