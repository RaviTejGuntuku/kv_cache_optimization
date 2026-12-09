"""Pinned text-generation model identities; no weight download or auto-upgrade."""
import re

PINS = {
    'Qwen/Qwen3-4B': '1cfa9a7208912126459214e8b04321603b3df60c',
    'mistralai/Ministral-8B-Instruct-2410': '2f494a194c5b980dfb9772cb92d26cbb671fce5a',
    'mistralai/Mistral-Nemo-Instruct-2407': '04d8a90549d23fc6bd7f642064003592df51e9b3',
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3-14B': '40c069824f4251a91eefaf281ebe4c544efd3e18',
    'mistralai/Mistral-7B-Instruct-v0.3': 'c170c708c41dac9275d15a8fff4eca08d52bab71',
    'mistralai/Mistral-Small-24B-Instruct-2501': '9527884be6e5616bdd54de542f9ae13384489724',
}


def pinned_revision(model, revision=None):
    revision = revision or PINS.get(model)
    if not isinstance(revision, str) or re.fullmatch('[0-9a-f]{40}', revision) is None:
        raise ValueError('PINNED_MODEL_REVISION_REQUIRED: provide an immutable 40-character commit')
    return revision


def require_text_causal_config(config):
    # The resident session consumes a causal LM with flat context/vocabulary
    # metadata. A VLM cannot silently substitute for that interface.
    if getattr(config, 'text_config', None) is not None:
        raise ValueError('MULTIMODAL_MODEL_ADAPTER_REQUIRED: text backbone, cache, EOS and context must be explicitly audited')
    if not hasattr(config, 'max_position_embeddings') or not hasattr(config, 'vocab_size'):
        raise ValueError('TEXT_MODEL_METADATA_REQUIRED')


def chat_policy(model):
    return 'system_in_first_user' if model in {'mistralai/Ministral-8B-Instruct-2410', 'mistralai/Mistral-7B-Instruct-v0.3', 'mistralai/Mistral-Nemo-Instruct-2407'} else 'native'


def adapt_context(messages, model):
    """Mistral7's template relocates system text each turn; anchor it once."""
    if chat_policy(model) != 'system_in_first_user':
        return messages
    if len(messages) < 2 or messages[0]['role'] != 'system' or messages[1]['role'] != 'user':
        raise ValueError('SYSTEM_FIRST_USER_CONTEXT_REQUIRED')
    return [dict(messages[1],content=messages[0]['content']+'\n\n'+messages[1]['content'])] + messages[2:]


def precision_settings(precision='bf16'):
    if precision == 'bf16':
        return dict(weight_precision='bf16', compute_dtype='bfloat16', quantization=None)
    if precision == 'nf4':
        return dict(weight_precision='nf4', compute_dtype='bfloat16', quantization=dict(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype='bfloat16',
            bnb_4bit_use_double_quant=True))
    raise ValueError('UNKNOWN_WEIGHT_PRECISION: ' + str(precision))


def weight_loading_options(precision='bf16'):
    import torch
    settings = precision_settings(precision)
    options = dict(dtype=torch.bfloat16)
    if settings['quantization'] is not None:
        from transformers import BitsAndBytesConfig
        options['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    return options
