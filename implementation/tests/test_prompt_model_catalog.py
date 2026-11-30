import unittest
from types import SimpleNamespace
from implementation.prompt_model_catalog import adapt_context, require_text_causal_config, PINS


class ModelCatalogTests(unittest.TestCase):
    def test_original_four_models_and_no_implicit_vlm_adapter(self):
        self.assertEqual(len(PINS),4)
        self.assertIn('mistralai/Mistral-Small-24B-Instruct-2501',PINS)
        with self.assertRaisesRegex(ValueError,'MULTIMODAL_MODEL_ADAPTER'):
            require_text_causal_config(SimpleNamespace(text_config=object()))

    def test_native_context_unchanged(self):
        messages=[{'role':'system','content':'protocol'},{'role':'user','content':'source'}]
        self.assertIs(adapt_context(messages,'Qwen/Qwen3-14B'),messages)

    def test_mistral7_real_template_keeps_protocol_at_stable_prefix(self):
        from transformers import AutoTokenizer
        model='mistralai/Mistral-7B-Instruct-v0.3'
        tokenizer=AutoTokenizer.from_pretrained(model,revision=PINS[model],local_files_only=True)
        messages=adapt_context([{'role':'system','content':'PROTOCOL_SENTINEL'},
                               {'role':'user','content':'SOURCE_SENTINEL question1'}],model)
        first=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        messages += [{'role':'assistant','content':'1'},{'role':'user','content':'question2'}]
        second=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
        # Mistral adds an assistant-leading space. Compare actual template tokens,
        # then ensure later user turns do not rewrite the protocol/source prefix.
        answered=tokenizer.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=False)
        self.assertEqual(second[:len(answered)],answered)
        self.assertEqual(second[:len(first)],first)
        from implementation.sequential_holes import append_prompt_ids
        actual = first + tokenizer.encode('1',add_special_tokens=False)
        appended = append_prompt_ids(tokenizer,messages,actual,reasoning=False)
        self.assertEqual(appended[:len(actual)],actual)
        rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        self.assertEqual(rendered.count('PROTOCOL_SENTINEL'),1)
        self.assertEqual(rendered.count('SOURCE_SENTINEL'),1)
        self.assertLess(rendered.index('PROTOCOL_SENTINEL'),rendered.index('question1'))


if __name__=='__main__':unittest.main()
