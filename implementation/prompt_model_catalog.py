"""Pinned text-generation model identities; no weight download or auto-upgrade."""
import re

PINS = {
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3-14B': '40c069824f4251a91eefaf281ebe4c544efd3e18',
    'mistralai/Mistral-7B-Instruct-v0.3': 'c170c708c41dac9275d15a8fff4eca08d52bab71',
    'mistralai/Ministral-3-14B-Instruct-2512-BF16': 'e4cc03482199411cf0051723b3303e2c6a93c8b6',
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


def model_layout(config):
    if getattr(config, 'model_type', '') == 'mistral3' and getattr(config.text_config, 'model_type', '') == 'ministral3':
        return config.text_config, 'AutoModelForImageTextToText'
    require_text_causal_config(config)
    return config, 'AutoModelForCausalLM'


def chat_policy(model):
    return 'system_in_first_user' if model == 'mistralai/Mistral-7B-Instruct-v0.3' else 'native'


def adapt_context(messages, model):
    """Mistral7's template relocates system text each turn; anchor it once."""
    if chat_policy(model) != 'system_in_first_user':
        return messages
    if len(messages) < 2 or messages[0]['role'] != 'system' or messages[1]['role'] != 'user':
        raise ValueError('SYSTEM_FIRST_USER_CONTEXT_REQUIRED')
    return [dict(messages[1],content=messages[0]['content']+'\n\n'+messages[1]['content'])] + messages[2:]
