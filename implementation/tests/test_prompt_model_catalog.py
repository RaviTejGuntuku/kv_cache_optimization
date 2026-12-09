import unittest
from types import SimpleNamespace
from implementation.prompt_model_catalog import adapt_context, require_text_causal_config, PINS


class ModelCatalogTests(unittest.TestCase):
    def test_original_four_models_and_no_implicit_vlm_adapter(self):
        self.assertTrue({'Qwen/Qwen3-8B','Qwen/Qwen3-14B','mistralai/Mistral-7B-Instruct-v0.3','mistralai/Mistral-Nemo-Instruct-2407'} <= PINS.keys())
        self.assertEqual(PINS['Qwen/Qwen3-4B'],'1cfa9a7208912126459214e8b04321603b3df60c')
        self.assertEqual(PINS['mistralai/Mistral-Nemo-Instruct-2407'],'04d8a90549d23fc6bd7f642064003592df51e9b3')
        self.assertIn('mistralai/Mistral-Small-24B-Instruct-2501',PINS)
        with self.assertRaisesRegex(ValueError,'MULTIMODAL_MODEL_ADAPTER'):
            require_text_causal_config(SimpleNamespace(text_config=object()))

    def test_nf4_loader_configuration_is_explicit_and_defaults_unchanged(self):
        import torch
        from unittest.mock import patch
        from implementation.prompt_model_catalog import weight_loading_options, precision_settings
        self.assertEqual(weight_loading_options(), {'dtype':torch.bfloat16})
        with patch('transformers.BitsAndBytesConfig') as config:
            result = weight_loading_options('nf4')
            config.assert_called_once_with(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
            self.assertIs(result['quantization_config'],config.return_value)
        self.assertEqual(precision_settings('nf4')['quantization']['bnb_4bit_quant_type'],'nf4')
        with self.assertRaisesRegex(ValueError,'UNKNOWN_WEIGHT_PRECISION'):
            weight_loading_options('int8')

    def test_native_context_unchanged(self):
        messages=[{'role':'system','content':'protocol'},{'role':'user','content':'source'}]
        self.assertIs(adapt_context(messages,'Qwen/Qwen3-14B'),messages)

    def test_mistral7_real_template_keeps_protocol_at_stable_prefix(self):
        self.assert_stable_chat('mistralai/Mistral-7B-Instruct-v0.3')

    def test_nemo_real_template_keeps_protocol_at_stable_prefix(self):
        self.assert_stable_chat('mistralai/Mistral-Nemo-Instruct-2407')

    def assert_stable_chat(self, model):
        from transformers import AutoTokenizer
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
