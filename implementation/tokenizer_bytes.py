"""Exact bytes for a Hugging Face ByteLevel BPE tokenizer; no model loading."""
import argparse
import hashlib
import json
from pathlib import Path


def byte_vocabulary(tokenizer, config):
    if tokenizer.get('model', {}).get('type') != 'BPE' or tokenizer.get('decoder', {}).get('type') != 'ByteLevel':
        raise ValueError('Only ByteLevel BPE is implemented; never guess decoded token bytes')
    ordinary = list(range(33,127)) + list(range(161,173)) + list(range(174,256))
    inverse = {chr(b): b for b in ordinary}
    for n,b in enumerate(b for b in range(256) if b not in ordinary):
        inverse[chr(256+n)] = b
    vocab = tokenizer['model']['vocab']
    ids = list(vocab.values()) + [t['id'] for t in tokenizer['added_tokens']]
    if not ids or any(type(i) is not int or i<0 for i in ids): raise ValueError('Invalid token ID')
    result = [b''] * (max(ids)+1)
    for token, index in vocab.items():
        result[index] = bytes(inverse[c] for c in token)
    # Added tokens bypass the BPE byte alphabet. Special tokens are disabled.
    for token in tokenizer['added_tokens']:
        result[token['id']] = b'' if token['special'] else token['content'].encode('utf-8')
    eos = config['eos_token']
    if isinstance(eos, dict): eos = eos['content']
    matches = [t['id'] for t in tokenizer['added_tokens'] if t['content']==eos and t['special']]
    if len(matches)!=1: raise ValueError('Expected one explicit special EOS token')
    return result, matches[0]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    files={name:(args.directory/name).read_bytes() for name in ['tokenizer.json','tokenizer_config.json']}
    vocabulary,eos=byte_vocabulary(json.loads(files['tokenizer.json']),json.loads(files['tokenizer_config.json']))
    args.output.write_text(json.dumps(dict(vocabulary=[list(v) for v in vocabulary],eos_id=eos,
        source_sha256={name:hashlib.sha256(data).hexdigest() for name,data in files.items()})))
    print(f'Exported {len(vocabulary)} byte tokens; EOS={eos}')


if __name__=='__main__': main()
