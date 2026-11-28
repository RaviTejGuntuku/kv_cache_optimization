"""Synthetic integration smoke, disjoint from all 880 measured benchmark cells."""
import argparse
import json
from pathlib import Path
import time


def main():
    import torch
    import xgrammar
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from implementation.headroom_replay import MODEL_REGISTRY, load_inputs, frozen_module, export_vocabulary, prompt_for
    from implementation.headroom_replay_ours import prepare_ours, generate_ours
    from implementation.live_comparison import HoleMasks
    from implementation.run_semantic_tasks import exact_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--hole-prompt-interface', choices=['full', 'concise-v1'], default='full')
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    snapshot, _, _, _ = load_inputs()
    session_module = frozen_module(snapshot['implementation']['session.py'], 'smoke_frozen_session')
    revision = dict(MODEL_REGISTRY)[args.model]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision,
        torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda:0'}).eval()
    schema = {'type':'object', 'properties':{'mode':{'enum':['red','blue']},
        'count':{'type':'integer','minimum':0,'maximum':3},
        'labels':{'type':'array','items':{'type':'string','maxLength':8},'minItems':1,'maxItems':2}},
        'required':['mode','count','labels'], 'additionalProperties':False}
    prepared = prepare_ours(schema, prompt_for(schema), 'synthetic-integration-only')
    assert prepared['compiled']['status'] == 'compiled', prepared['compiled']
    if args.hole_prompt_interface == 'concise-v1':
        assert prepared['compiled'].get('prompt_contract'), 'Compiler prompt contract missing'
    session = session_module.Session(model, tokenizer, args.model, time.monotonic()+600, instrument=True)
    session.config.update(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)
    info = xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size,
                                                  stop_token_ids=sorted(session.eos))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    vocabulary = args.output.with_suffix('.vocabulary.json')
    export_vocabulary(info, tokenizer, session.eos, vocabulary)
    holes = HoleMasks(vocabulary, tokenizer, model.config.vocab_size, max_value_bytes=32768)
    try:
        holes.prewarm()
        session_module.seed_phase(1234)
        with torch.inference_mode():
            reasoning = session.reason(prompt_for(schema), 4096)
            result = generate_ours(session, prepared, holes, reasoning, final_budget=4096, prompt_interface=args.hole_prompt_interface)
        args.output.write_text(exact_json(dict(model=args.model, revision=revision,
            scope='synthetic integration only; not a benchmark attempt', result=result))+'\n')
        assert result['result']['status'] == 'success' and result['schema_valid'], result['result']
        print('SMOKE_PASS', args.model, result['generated_tokens'], flush=True)
    finally:
        holes.close()


if __name__ == '__main__':
    main()
