"""Fail closed on runtime pins, eight MI355X devices, and native GPU operations."""
import importlib.metadata as metadata
import json
import os
import torch
import xgrammar
import llguidance


def main():
    from .session import LLGuidanceEngine
    assert torch.version.hip and torch.__version__.startswith('2.8.0'), torch.__version__
    versions = {p:metadata.version(p) for p in ('torch','transformers','xgrammar','llguidance','jsonschema')}
    for p,v in [('transformers','4.57.1'),('xgrammar','0.2.8'),('llguidance','1.9.1'),('jsonschema','4.25.1')]:
        assert versions[p] == v, (p, versions[p])
    assert torch.cuda.is_available() and torch.cuda.device_count() == 8
    assert len(os.sched_getaffinity(0)) >= 64
    schema = '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'
    llguidance.LLMatcher.grammar_from_json_schema(schema, defaults='{"lenient":false,"coerce_one_of":false}')
    devices = []
    for i in range(8):
        device = f'cuda:{i}'  # PyTorch uses the cuda namespace on HIP too.
        name = torch.cuda.get_device_name(i)
        assert 'MI355X' in name and torch.cuda.get_device_properties(i).total_memory >= 200_000_000_000
        with torch.cuda.device(i), torch.inference_mode():
            q = torch.randn(1,2,16,64, device=device, dtype=torch.bfloat16)
            assert torch.isfinite(q @ q.transpose(-1,-2)).all()
            assert torch.isfinite(torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)).all()
            for size in (33, 151936):
                bits = torch.randint(-(2**31), 2**31-1, (1,(size+31)//32), dtype=torch.int32)
                ids = torch.arange(size)
                expected = ((bits[0,ids//32] >> (ids%32)) & 1).bool()
                logits = torch.zeros(1,size, device=device)
                xgrammar.apply_token_bitmask_inplace(logits, bits.to(device), backend='torch_compile')
                assert torch.equal(torch.isfinite(logits[0]).cpu(), expected)
            # Exercise llguidance's exact bias-transfer/masking path, including EOS aliases.
            class Matcher:
                def compute_logit_bias(self): return bytes([0,200,0,200])
                def is_error(self): return False
            engine = LLGuidanceEngine.__new__(LLGuidanceEngine)
            engine.matcher, engine.primary_eos, engine.eos = Matcher(), 1, {1,2}
            logits = torch.zeros(4, device=device)
            engine.mask(logits)
            assert torch.isfinite(logits).tolist() == [False,True,True,True]
            torch.cuda.synchronize(i)
        devices.append(name)
        print('SMOKE_DEVICE_PASS', i, name, flush=True)
    print(json.dumps(dict(passed=True, devices=devices, versions=versions, rocm=torch.version.hip)), flush=True)


if __name__ == '__main__':
    main()
