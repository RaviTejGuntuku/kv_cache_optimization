"""CPU reconstruction of decoder masks; never reruns model generation."""
import argparse
import base64
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from benchmarking.grammar_headroom.structured_generation_session import XGrammarEngine, LLGuidanceEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.cohort / 'manifest.json').read_text())
    versions = {p: version(p) for p in ('xgrammar', 'llguidance', 'transformers')}
    if versions != {'xgrammar': '0.2.8', 'llguidance': '1.9.1', 'transformers': '4.57.1'}:
        raise RuntimeError(f'Replay requires measured decoder versions: {versions}')
    kw = dict(revision=manifest['revision'])
    tokenizer = AutoTokenizer.from_pretrained(manifest['model'], **kw)
    config = AutoConfig.from_pretrained(manifest['model'], **kw)
    eos = GenerationConfig.from_pretrained(manifest['model'], **kw).eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    torch.set_num_threads(1)
    out = args.cohort / 'report' / 'traces'
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted((args.cohort / 'attempts').glob('*.json')):
        row = json.loads(path.read_text())
        if row['reasoning'] or row['system'] not in ('xgrammar', 'llguidance') or row['status'] != 'generation_deadline':
            continue
        print(f'Replaying {path.stem}', flush=True)
        engine = (XGrammarEngine(row['schema'], tokenizer, config.vocab_size, eos)
                  if row['system'] == 'xgrammar' else
                  LLGuidanceEngine(row['schema'], tokenizer, config.vocab_size, eos, relaxed=False))
        calls = [c for c in row['calls'] if c['phase'] == 'final']
        assert len(calls) == 1
        call = calls[0]
        masks, steps = {}, []
        for i, token in enumerate(call['output_ids']):
            logits = torch.zeros(config.vocab_size)
            engine.mask(logits)
            allowed = torch.isfinite(logits).numpy()
            packed = np.packbits(allowed, bitorder='little').tobytes()
            key = hashlib.sha256(packed).hexdigest()
            if key not in masks:
                masks[key] = dict(bits=base64.b64encode(packed).decode(), allowed_count=int(allowed.sum()),
                                  eos_allowed=sorted(t for t in eos if allowed[t]))
            permitted = bool(allowed[token])
            steps.append(dict(step=i+1, token_id=token, text=tokenizer.decode([token], skip_special_tokens=False),
                              mask=key, selected_allowed=permitted))
            if not permitted:
                raise RuntimeError(f'Reconstruction disagreement at {path.stem} step {i+1}')
            engine.accept(token)
        result = dict(kind='CPU mask reconstruction, not historical mask capture', versions=versions,
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      model=manifest['model'], revision=manifest['revision'], vocab_size=config.vocab_size,
                      mask_encoding='base64 packed bits, little bit order; bit i means token i allowed',
                      probability_note='Model logits and removed probability mass were not recorded for these baselines.',
                      text=call['text'], seconds=call['seconds'], steps=steps, masks=masks)
        identity = (row['id'], row['system'], bool(row['reasoning']), row['seed'])
        report_key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
        (out / (report_key + '.json')).write_text(json.dumps(result, ensure_ascii=False))
        print(f'Verified {len(steps)} selected tokens; {len(masks)} distinct masks', flush=True)


if __name__ == '__main__':
    main()
