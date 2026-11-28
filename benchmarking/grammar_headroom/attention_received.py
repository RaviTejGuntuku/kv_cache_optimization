"""Per-layer incoming attention for one query; no averaging across layers or time.

Call on actual generation outputs, before discarding attention tensors. The caller
must retain query/key positions and context identity. This does not run a model
or implement the study's generation harness.
"""
import torch


def received_attention(attentions, query_index=-1):
    """Return float32 [layers, keys] head sums and per-layer query-head counts.

    Requires batch-one, post-softmax evaluation attention [1, heads, queries, keys].
    This supports last-prefill queries and individual rows of forced-token chunks.
    Missing backend output and failed normalization are capture failures.
    """
    if not attentions or any(weights is None for weights in attentions):
        raise ValueError('Attention backend did not return every layer')
    rows, heads, checks = [], [], []
    key_count = attentions[0].shape[-1]
    for weights in attentions:
        if weights.ndim != 4 or weights.shape[0] != 1 or weights.shape[1] == 0:
            raise ValueError('Expected batch-one [1, query_heads, queries, keys]')
        if weights.shape[-1] != key_count:
            raise ValueError('Layers must use a shared key-position mapping')
        row = weights[0, :, query_index, :].detach().float()
        checks.append(torch.isfinite(row).all() & (row >= 0).all()
                      & ((row.sum(-1) - 1).abs() <= .02).all())
        rows.append(row.sum(0))
        heads.append(weights.shape[1])
    if not bool(torch.stack(checks).all().item()):
        raise ValueError('Nonfinite, negative, or unnormalized attention')
    return torch.stack(rows), heads
