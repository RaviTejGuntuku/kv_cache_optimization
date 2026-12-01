"""Explicit same-stack reproducibility controls, applied before model loading."""
import os


def configure(seed=0):
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('DETERMINISM_MUST_BE_CONFIGURED_BEFORE_CUDA_INIT')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    from benchmarking.grammar_headroom.structured_generation_session import seed_phase
    seed_phase(seed)
    return dict(version='strict-same-stack-v1', seed=seed,
                cublas_workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                threads=torch.get_num_threads(), attention_backend='math_sdpa',
                tf32=False, reduced_precision_reductions=False,
                scope='same hardware, software, inputs and execution shapes')


def signature(row):
    """Exact generation comparison, deliberately excluding clock measurements."""
    return dict(status=row.get('status'), output=row.get('output'),
                schema_valid=row.get('schema_valid'),
                calls=[dict(input_ids=c.get('input_ids'), output_ids=c.get('output_ids'),
                            finish_reason=c.get('finish_reason'),
                            masks=[s.get('mask_sha256') for s in c.get('mask_metrics', {}).get('per_step', [])])
                       for c in row.get('calls', [])])
