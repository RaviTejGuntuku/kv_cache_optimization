"""Runtime contract for the HF schema study, independent of unused vLLM patches."""
import importlib.metadata
import json
import argparse
import torch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--platform',choices=['vista','runpod'],default='vista')
    args=parser.parse_args()
    versions={k:importlib.metadata.version(k) for k in ['torch','transformers','llguidance','jsonschema']}
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    checks=dict(cuda_available=torch.cuda.is_available(),
                gpu_matches_platform=gpu is not None and ('GH200' in gpu if args.platform=='vista' else any(name in gpu for name in ['H100','A100'])),
                torch_cuda128=torch.version.cuda=='12.8',
                torch_pinned=versions['torch']==('2.9.0+cu128' if args.platform=='vista' else '2.8.0.dev20250319+cu128'),
                transformers_pinned=versions['transformers']=='4.57.1',
                llguidance_pinned=versions['llguidance']=='1.9.1',
                validator_pinned=versions['jsonschema']=='4.25.1')
    if checks['cuda_available']:
        checks['bf16_supported']=torch.cuda.is_bf16_supported()
        if args.platform=='runpod':
            checks['gpu_memory_80gb']=torch.cuda.get_device_properties(0).total_memory>=79_000_000_000
        q=torch.randn(1,2,4,8,device='cuda',dtype=torch.bfloat16)
        a=torch.nn.functional.scaled_dot_product_attention(q,q,q,is_causal=True)
        checks['sdpa_finite']=bool(torch.isfinite(a).all().item())
    import_error=None
    try:
        from transformers import AutoTokenizer, Qwen3ForCausalLM, MistralForCausalLM
        import llguidance.hf
        from benchmarking.grammar_headroom.schema_complexity import measure
        checks['complete_generation_stack_imports']=True
    except Exception as exc:
        checks['complete_generation_stack_imports']=False
        import_error=str(exc)
    report=dict(passed=all(checks.values()),platform=args.platform,checks=checks,versions=versions,gpu=gpu,cuda=torch.version.cuda,import_error=import_error)
    print(json.dumps(report,indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
