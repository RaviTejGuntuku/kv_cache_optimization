"""Primary latency uses host admission and host-observed CUDA completion."""


def prefill_latency_ms(events: list[dict]) -> float:
    admissions = {(e["timestamp_ns"], e.get("clock")) for e in events
                  if e.get("event") == "prefill_admitted"}
    completions = {(e["timestamp_ns"], e.get("clock"), e.get("timing_scope"))
                   for e in events if e.get("event") == "prefill_completed"}
    if len(admissions) != 1 or len(completions) != 1:
        raise ValueError("expected one admission and one observed completion")
    start, clock = next(iter(admissions))
    end, end_clock, scope = next(iter(completions))
    if clock != "cpu_monotonic" or end_clock != clock:
        raise ValueError("primary latency requires a single CPU monotonic clock")
    if scope != "host_observed_cuda_completion" or end <= start:
        raise ValueError("invalid prefill completion boundary")
    return (end - start) / 1_000_000


def validate_completion(events: list[dict], *, batch_size: int, fresh_tokens: int) -> None:
    prefill_latency_ms(events)
    completed = [e for e in events if e.get("event") == "prefill_completed"]
    expected_class = "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend"
    for event in completed:
        if (event.get("attention_backend_class") != expected_class
                or event.get("attention_backend_version") != 3):
            raise ValueError("actual prefill backend must be FlashAttention version 3")
        if event.get("batch_size") != batch_size:
            raise ValueError("prefill batch size differs from the intended cohort")
        if event.get("extend_num_tokens") != fresh_tokens:
            raise ValueError("prefill fresh-token computation differs from workload")
