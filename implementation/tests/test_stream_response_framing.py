"""JSON-lines transport must not rewrite numeric or quoted-string lexemes."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from implementation.run_semantic_tasks import COMPILER, RUNTIME, parse_final


class StreamResponseFramingTests(unittest.TestCase):
    def test_multiline_finish_is_one_line_with_exact_wire_and_number(self):
        schema = {'type':'object', 'properties':{
            'text':{'type':'string'}, 'number':{'type':'number'}},
            'required':['text','number'], 'additionalProperties':False}
        # Whitespace and escaped quotes inside strings must remain untouched;
        # trailing decimal zeros must also survive without a float round trip.
        string_wire = r'"line\n\t quote\" slash\\ literal space"'
        wire = '{"text":\n  ' + string_wire + ',\r\n "number": 1.2300\n}'
        compact = '{"text":' + string_wire + ',"number":1.2300}'
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'schema.json'
            source.write_text(json.dumps(schema))
            compiled = subprocess.run([str(COMPILER),str(source),'4096'],
                                      capture_output=True,text=True,check=True)
            artifact = Path(tmp)/'plan.json'
            artifact.write_text(json.dumps(json.loads(compiled.stdout)['artifact']))
            process = subprocess.Popen([str(RUNTIME),str(artifact),'--interactive-stream'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                text=True,encoding='utf-8')
            try:
                initial = json.loads(process.stdout.readline())
                prefix = bytes(initial['prefix_bytes']).decode()
                self.assertTrue(wire.startswith(prefix), (prefix,wire))
                process.stdin.write(json.dumps({'op':'accept','bytes':list(wire[len(prefix):].encode())})+'\n')
                process.stdin.flush()
                accepted = json.loads(process.stdout.readline())
                self.assertTrue(accepted.get('can_finish'), accepted)
                process.stdin.write('{"op":"finish"}\n')
                process.stdin.flush()
                line = process.stdout.readline()
                response = parse_final(line)
                self.assertEqual(response['status'],'success')
                self.assertEqual(response['json_text'],wire)
                self.assertEqual(response['output_bytes'],len(wire.encode()))
                self.assertIn('"value":'+compact+',"json_text":',line)
                self.assertEqual(json.loads(response['json_text'])['text'],response['value']['text'])
                self.assertEqual(process.stdout.read(),'')
                self.assertEqual(process.wait(),0)
            finally:
                process.stdin.close()
                if process.poll() is None:
                    process.terminate()
                process.wait()
                process.stdout.close()
                process.stderr.close()


if __name__=='__main__':unittest.main()
