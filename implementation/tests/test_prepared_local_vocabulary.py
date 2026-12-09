import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from implementation.prepared_local_vocabulary import PreparedLocalVocabulary
from implementation.prepared_schema import PreparedSchema
from implementation.run_semantic_tasks import exact_json
from implementation.runtime_session import RuntimeSession
from implementation.tests.test_literal_choice_prompt import BUNDLE
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.context_admission import ByteChatTokenizer


class PreparedVocabularyTests(unittest.TestCase):
    def test_exact_wire_and_fresh_eos_overrides(self):
        vocab=[b'a',b'\xff',b'special',b'',b'\n"']
        tok=SimpleNamespace(all_special_ids=[2,99,-1])
        prepared=PreparedLocalVocabulary(vocab,tok)
        for eos in ({3},{0,3},{2,3},{99,-1},{3}):
            expected=list(vocab)
            for token in set(tok.all_special_ids)|eos:
                if 0 <= token < len(expected):expected[token]=b''
            pieces,payload=prepared.registration(eos)
            self.assertEqual(tuple(expected),pieces)
            wire=exact_json(dict(op='register_vocabulary',vocabulary=[list(v) for v in expected],eos_ids=sorted(eos)))
            self.assertEqual(payload,wire)
            runtime=RuntimeSession.__new__(RuntimeSession)
            runtime.process=SimpleNamespace(stdin=io.StringIO())
            runtime._send_serialized(payload)
            self.assertEqual(runtime.process.stdin.getvalue(),wire+'\n')
        self.assertEqual(prepared.pieces[0],b'a')

    def test_native_traces_match_on_resident_and_loaded_handles(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);vocab=root/'v.json'
            vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]],eos_id=256)))
            tok=ByteChatTokenizer()
            schema=dict(type='array',items=dict(type='string',maxLength=5),maxItems=3)
            with PreparedSchema.prepare(schema,vocab,tok,257,measure_mass=True,
                    completion_policy=dict(max_value_bytes=24,max_items=3)) as resident:
                resident.save(root/'prepared.json')
                with PreparedSchema.load(root/'prepared.json',vocab,tok,257) as loaded:
                    traces=[]
                    for handle in (resident,loaded):
                        cache=handle._local_vocabulary
                        for prepared in (None,cache,cache):
                            handle._local_vocabulary=prepared
                            session=ScriptedAnswers(tok,['["雪","a"]'])
                            session.context=10**15
                            result=handle.generate_semantic(session,'Extract the supplied values.',
                                schema_context='omit',template_bundle=BUNDLE,context_mode='preserve')
                            self.assertTrue(result['schema_valid'])
                            self.assertEqual(result['result']['value'],['雪','a'])
                            self.assertTrue(any(t['decision'].get('local_frontier') for t in result['trace']))
                            traces.append([(c['input_ids'],c['output_ids'],c['mask_metrics']) for c in session.calls])
                        handle._local_vocabulary=cache
                    self.assertTrue(all(t==traces[0] for t in traces))


if __name__=='__main__':unittest.main()
