"""Per-hole native reasoning preserves raw KV prefix and never reaches masks."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from implementation import sequential_holes as adapter
from implementation.tests.test_sequential_holes import Tokenizer, prepared, packet
from implementation.tests.test_headroom_replay_ours import Runtime


class ThinkingTokenizer(Tokenizer):
    def convert_tokens_to_ids(self, token):
        return 300 if token == '</think>' else None

    def encode(self, text, **kwargs):
        pieces=text.split('</think>')
        result=[]
        for i,p in enumerate(pieces):
            if i:result.append(300)
            result.extend(p.encode())
        return result

    def decode(self, ids, **kwargs):
        return ''.join('</think>' if i == 300 else chr(i) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((deepcopy(messages),kwargs))
        text=''.join(m['role']+':'+m['content']+'\n' for m in messages)+'assistant:<think>\n'
        if not kwargs.get('enable_thinking'):
            text+='</think>\n'
        return self.encode(text) if kwargs.get('tokenize',True) else text


class ThinkingSession:
    def __init__(self, finish='reasoning_boundary'):
        self.tokenizer=ThinkingTokenizer()
        self.context=100000
        self.ids=[]
        self.calls=[]
        self.budgets=[]
        self.config={}
        self.finish=finish

    def generate(self, ids, budget, *, phase, engine=None, boundary=None):
        self.budgets.append((phase,budget))
        if phase == 'reasoning':
            assert engine is None
            assert boundary == 300
            output=self.tokenizer.encode('scratchpad')+[300 if self.finish=='reasoning_boundary' else 0]
            finish=self.finish
        else:
            assert engine is not None
            output=self.tokenizer.encode('"x"')+[0]
            finish='eos'
        call=dict(input_ids=list(ids),output_ids=output,finish_reason=finish,phase=phase,seconds=0.5)
        self.calls.append(call)
        self.ids=list(ids)+output[:-1]
        return call


class SequentialReasoningTests(unittest.TestCase):
    def run_fake(self, session=None, **kwargs):
        session=session or ThinkingSession()
        runtime=Runtime([dict(status='need_input'),dict(status='need_input'),
                         dict(status='success',value=['x','x'])])
        engine=SimpleNamespace(kind='test',metrics={},close=Mock())
        with patch.object(adapter,'RuntimeSession',return_value=runtime), \
             patch.object(adapter,'prompt_packet',side_effect=packet), \
             patch.object(adapter,'make_engine',return_value=engine) as maker:
            result=adapter.generate_sequential(session,prepared(),Mock(),100,**kwargs)
        return result,session,runtime,maker

    def test_reasoning_unmasked_budget_separate_and_kv_prefix_preserved(self):
        result,session,runtime,maker=self.run_fake(reasoning=True,reasoning_budget=17)
        self.assertEqual(session.budgets,[('reasoning',17),('final',100),('reasoning',17),('final',96)])
        self.assertEqual(runtime.sent,['x','x'])
        first_reason,first_final,second_reason,second_final=session.calls
        self.assertEqual(first_final['input_ids'],first_reason['input_ids']+first_reason['output_ids'])
        actual_prefix=first_final['input_ids']+first_final['output_ids'][:-1]
        self.assertEqual(second_reason['input_ids'][:len(actual_prefix)],actual_prefix)
        self.assertEqual(result['reasoning_tokens'],22)
        self.assertEqual(result['answer_tokens'],8)
        self.assertEqual(result['generated_tokens'],30)
        self.assertEqual(result['reasoning_seconds'],1)
        self.assertEqual(result['final_answer_seconds'],1)
        self.assertEqual(maker.call_count,2)
        self.assertTrue(all('scratchpad' not in m['content'] for m in result['messages']))
        self.assertTrue(all(kw['enable_thinking'] for _,kw in session.tokenizer.templates))

    def test_reasoning_boundary_failure_never_starts_answer(self):
        result,session,runtime,maker=self.run_fake(ThinkingSession('eos'),reasoning=True)
        self.assertEqual(result['result']['code'],'REASONING_INCOMPLETE')
        self.assertEqual(session.budgets,[('reasoning',None)])
        self.assertFalse(runtime.sent)
        maker.assert_not_called()
        self.assertEqual(result['answer_tokens'],0)
        self.assertEqual(result['generated_tokens'],result['reasoning_tokens'])

    def test_disabled_reasoning_unchanged(self):
        result,session,_,_=self.run_fake()
        self.assertEqual([phase for phase,_ in session.budgets],['final','final'])
        self.assertEqual(result['reasoning_tokens'],0)
        self.assertFalse(result['reasoning_enabled'])
        self.assertTrue(all(not kw['enable_thinking'] for _,kw in session.tokenizer.templates))

    def test_bad_boundary_and_budget_rejected(self):
        session=ThinkingSession()
        session.tokenizer.convert_tokens_to_ids=lambda token: 9
        with self.assertRaisesRegex(ValueError,'BOUNDARY_UNAVAILABLE'):
            self.run_fake(session,reasoning=True)
        with self.assertRaisesRegex(ValueError,'requires reasoning'):
            self.run_fake(reasoning_budget=5)

    def test_real_local_qwen_native_boundary_and_prefix(self):
        from pathlib import Path
        from transformers import AutoTokenizer
        directory=Path(__file__).resolve().parents[1]/'build/tokenizers/qwen3-4b'
        if not directory.exists():
            self.skipTest('Local Qwen tokenizer fixture unavailable; no network download')
        tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
        boundary=adapter.native_reasoning_boundary(tokenizer)
        self.assertEqual(boundary,151668)
        messages=[dict(role='user',content='Choose an option index.')]
        first=adapter.append_prompt_ids(tokenizer,messages,reasoning=True)
        self.assertTrue(tokenizer.decode(first).endswith('<|im_start|>assistant\n'))
        reasoning=tokenizer.encode('I choose option ten.',add_special_tokens=False)+[boundary]
        final=tokenizer.encode('10',add_special_tokens=False)
        prefix=first+reasoning+final
        messages.extend([dict(role='assistant',content='10'),dict(role='user',content='Next value?')])
        second=adapter.append_prompt_ids(tokenizer,messages,prefix,reasoning=True)
        self.assertEqual(second[:len(prefix)],prefix)
        self.assertTrue(tokenizer.decode(second).endswith('<|im_start|>assistant\n'))
        self.assertEqual(tokenizer.decode(second).count('I choose option ten.'),1)
