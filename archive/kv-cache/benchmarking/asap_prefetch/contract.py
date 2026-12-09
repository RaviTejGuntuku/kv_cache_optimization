"""Resolved runtime contract for the two-arm HiCache residency experiment."""

CONTRACT_ID = "hicache_residency_pair.v2"
MATCHED_SETTINGS = {
    "dtype": "bfloat16",
    "kv_cache_dtype": "auto",
    "attention_backend": "fa3",
    "prefill_attention_backend": "fa3",
    "decode_attention_backend": "flashinfer",
    "enable_hierarchical_cache": True,
    "enable_lmcache": False,
    "hicache_size": 80,
    "hicache_write_policy": "write_through",
    "hicache_io_backend": "kernel",
    "hicache_mem_layout": "layer_first",
}


def validate_runtime_settings(info: dict) -> None:
    internal = next(
        (row for row in info.get("internal_states", []) if isinstance(row, dict)),
        {},
    )
    mismatches = {
        field: {"expected": expected, "observed": internal.get(field, info.get(field))}
        for field, expected in MATCHED_SETTINGS.items()
        if internal.get(field, info.get(field)) != expected
    }
    if mismatches:
        raise ValueError(f"{CONTRACT_ID} runtime settings mismatch: {mismatches}")
