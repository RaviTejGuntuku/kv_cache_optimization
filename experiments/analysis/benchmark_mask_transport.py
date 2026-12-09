"""CPU-only mask decode/hash microbenchmark; no model or GPU speedup claim."""
import argparse
import hashlib
import json
import platform
import statistics
import timeit
from pathlib import Path

import numpy as np
import torch


def benchmark():
    rows = []
    for size in (32768, 131072, 151936):
        bits = np.arange(size) % 7 == 0
        legacy = json.dumps(dict(allowed=bits.tolist()), separators=(',', ':'))
        packed = json.dumps(dict(allowed_bitset_hex=np.packbits(bits, bitorder='little').tobytes().hex(),
                                 vocabulary_size=size), separators=(',', ':'))
        def decode_legacy():
            host = torch.tensor(json.loads(legacy)['allowed'], dtype=torch.bool, device='cpu')
            return hashlib.sha256(host.numpy().tobytes()).hexdigest()
        def decode_packed():
            response = json.loads(packed)
            raw = bytes.fromhex(response['allowed_bitset_hex'])
            host = torch.from_numpy(np.unpackbits(np.frombuffer(raw, dtype=np.uint8),
                bitorder='little', count=response['vocabulary_size']).view(np.bool_))
            return hashlib.sha256(host.numpy().tobytes()).hexdigest()
        assert decode_legacy() == decode_packed()
        timings = {name: statistics.median(timeit.repeat(fn, repeat=5, number=20))/20
                   for name, fn in [('legacy', decode_legacy), ('packed', decode_packed)]}
        rows.append(dict(vocabulary_size=size, legacy_bytes=len(legacy), packed_bytes=len(packed),
                         median_decode_hash_seconds=timings, exact_fingerprint_match=True))
    return dict(scope='Synthetic CPU JSON decode, host mask construction and hashing only; '
                      'excludes native mask computation, native encoding, IPC and GPU execution.',
                machine=platform.machine(), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, repeats=5, iterations_per_repeat=20,
                rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = benchmark()
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
