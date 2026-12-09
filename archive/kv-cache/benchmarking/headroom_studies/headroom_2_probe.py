"""Layer-boundary CUDA instrumentation for Headroom Study 2."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


LAYER_SLICE_BYTES = 32 * 1024
DEFAULT_BOUNDARY_LAYER = 14


def validate_transfer_config(config: dict[str, Any], max_bytes: int) -> None:
    mode = config.get("mode", "off")
    if mode not in {"off", "control", "dma"}:
        raise ValueError(f"Unsupported probe mode: {mode}")
    if mode == "dma":
        if config.get("direction") not in {"h2d", "d2h"}:
            raise ValueError("DMA direction must be h2d or d2h")
        byte_count = int(config.get("bytes", 0))
        if byte_count <= 0 or byte_count > max_bytes:
            raise ValueError(f"DMA bytes must be in [1, {max_bytes}]")


def _find_layers(model: Any) -> Any:
    candidates = []
    for name, module in model.named_modules():
        layers = getattr(module, "layers", None)
        if layers is not None and hasattr(layers, "__len__") and len(layers) >= 15:
            candidates.append((name, layers))
    if not candidates:
        raise RuntimeError("Could not locate Qwen decoder layers")
    return max(candidates, key=lambda item: len(item[1]))[1]


def _base_probe_result(record: dict[str, Any], window_ms: float) -> dict[str, Any]:
    active_query_tokens = record.get("active_query_tokens")
    if active_query_tokens is None:
        raise RuntimeError("Layer-entry hook did not capture active query tokens")
    return {
        **record["config"],
        "overlap_window_ms": window_ms,
        "active_query_tokens": int(active_query_tokens),
    }


class InstallHeadroomTwoProbe:
    def __init__(
        self,
        control_path: str,
        max_bytes: int,
        boundary_layer: int = DEFAULT_BOUNDARY_LAYER,
    ) -> None:
        self.control_path = control_path
        self.max_bytes = max_bytes
        self.boundary_layer = boundary_layer

    def __call__(self, model: Any) -> dict[str, Any]:
        import torch

        if hasattr(model, "_headroom_two_probe"):
            return {"installed": True, "already_installed": True}
        layers = _find_layers(model)
        first_index = self.boundary_layer - 1
        second_index = self.boundary_layer
        if first_index < 0 or second_index >= len(layers):
            raise ValueError("Boundary layer is outside the loaded model")
        deadline_module = layers[second_index].self_attn.attn
        state = {
            "control_path": self.control_path,
            "max_bytes": self.max_bytes,
            "host": torch.empty(self.max_bytes, dtype=torch.uint8, pin_memory=True),
            "device": torch.empty(self.max_bytes, dtype=torch.uint8, device="cuda"),
            "copy_stream": torch.cuda.Stream(),
            "pending": [],
            "fired_sample_ids": set(),
        }
        state["host"].fill_(73)
        state["device"].fill_(41)
        torch.cuda.synchronize()

        def layer_entry(_module, _args, _kwargs):
            config_path = Path(state["control_path"])
            config = (
                json.loads(config_path.read_text(encoding="utf-8"))
                if config_path.exists()
                else {"mode": "off"}
            )
            validate_transfer_config(config, state["max_bytes"])
            if config["mode"] == "off":
                return
            sample_id = str(config.get("sample_id", "unspecified"))
            if sample_id in state["fired_sample_ids"]:
                return
            state["fired_sample_ids"].add(sample_id)
            compute_stream = torch.cuda.current_stream()
            torch.cuda.nvtx.range_push(
                f"headroom_2:{config['mode']}:{config.get('direction', 'none')}:"
                f"K={config.get('blocks', 0)}:sample={sample_id}"
            )
            start = torch.cuda.Event(enable_timing=True)
            deadline = torch.cuda.Event(enable_timing=True)
            start.record(compute_stream)
            record = {
                "config": config,
                "start": start,
                "deadline": deadline,
                "copy_start": None,
                "copy_end": None,
                "deadline_recorded": False,
                "active_query_tokens": None,
            }
            hidden_states = _kwargs.get("hidden_states")
            if hidden_states is None and len(_args) >= 2:
                hidden_states = _args[1]
            if hidden_states is not None:
                record["active_query_tokens"] = int(hidden_states.shape[0])
            if config["mode"] == "dma":
                byte_count = int(config["bytes"])
                copy_start = torch.cuda.Event(enable_timing=True)
                copy_end = torch.cuda.Event(enable_timing=True)
                enqueue_start = time.perf_counter_ns()
                with torch.cuda.stream(state["copy_stream"]):
                    state["copy_stream"].wait_event(start)
                    copy_start.record(state["copy_stream"])
                    if config["direction"] == "h2d":
                        state["device"][:byte_count].copy_(
                            state["host"][:byte_count], non_blocking=True
                        )
                    else:
                        state["host"][:byte_count].copy_(
                            state["device"][:byte_count], non_blocking=True
                        )
                    copy_end.record(state["copy_stream"])
                record["cpu_enqueue_us"] = (
                    time.perf_counter_ns() - enqueue_start
                ) / 1000.0
                record["copy_start"] = copy_start
                record["copy_end"] = copy_end
            state["pending"].append(record)

        def attention_deadline(_module, _args, _kwargs):
            if state["pending"] and not state["pending"][-1]["deadline_recorded"]:
                state["pending"][-1]["deadline"].record(torch.cuda.current_stream())
                state["pending"][-1]["deadline_recorded"] = True
                torch.cuda.nvtx.range_pop()

        layers[first_index].register_forward_pre_hook(layer_entry, with_kwargs=True)
        deadline_module.register_forward_pre_hook(attention_deadline, with_kwargs=True)
        model._headroom_two_probe = state
        return {
            "installed": True,
            "already_installed": False,
            "boundary_layer_one_based": self.boundary_layer,
            "deadline": f"layer_{self.boundary_layer + 1}_attention_kernel_entry",
            "max_bytes": self.max_bytes,
        }


class PrepareHeadroomTwoTransfer:
    def __init__(self, direction: str, byte_count: int, pattern: int) -> None:
        self.direction = direction
        self.byte_count = byte_count
        self.pattern = pattern

    def __call__(self, model: Any) -> dict[str, Any]:
        import torch

        state = model._headroom_two_probe
        if self.direction == "h2d":
            state["host"][: self.byte_count].fill_(self.pattern)
            state["device"][: self.byte_count].zero_()
        elif self.direction == "d2h":
            state["device"][: self.byte_count].fill_(self.pattern)
            state["host"][: self.byte_count].zero_()
        else:
            raise ValueError(self.direction)
        torch.cuda.synchronize()
        return {"prepared": True}


class CollectHeadroomTwoProbe:
    def __init__(self, clear: bool = True) -> None:
        self.clear = clear

    def __call__(self, model: Any) -> list[dict[str, Any]]:
        import torch

        state = model._headroom_two_probe
        results = []
        for record in state["pending"]:
            if not record["deadline_recorded"]:
                raise RuntimeError("Layer-15 attention deadline hook did not fire")
            deadline = record["deadline"]
            deadline.synchronize()
            window_ms = float(record["start"].elapsed_time(deadline))
            result = _base_probe_result(record, window_ms)
            if record["copy_end"] is not None:
                record["copy_end"].synchronize()
                copy_ms = float(record["copy_start"].elapsed_time(record["copy_end"]))
                copy_from_window_start_ms = float(record["start"].elapsed_time(record["copy_end"]))
                byte_count = int(record["config"]["bytes"])
                direction = record["config"]["direction"]
                expected = int(record["config"]["pattern"])
                sample_count = min(4096, byte_count)
                destination = state["device"] if direction == "h2d" else state["host"]
                sample = destination[:sample_count].cpu()
                result.update(
                    {
                        "copy_ms": copy_ms,
                        "copy_from_window_start_ms": copy_from_window_start_ms,
                        "deadline_met": copy_from_window_start_ms <= window_ms,
                        "window_to_copy_time_ratio": min(
                            1.0, window_ms / copy_from_window_start_ms
                        ) if copy_from_window_start_ms > 0 else 1.0,
                        "copy_valid": bool(torch.all(sample == expected).item()),
                    }
                )
            results.append(result)
        if self.clear:
            state["pending"].clear()
            state["fired_sample_ids"].clear()
        return results


class RunIdleHeadroomTwoTransfer:
    def __init__(
        self,
        direction: str,
        byte_count: int,
        blocks: int,
        repetition: int,
        pattern: int,
    ) -> None:
        self.direction = direction
        self.byte_count = byte_count
        self.blocks = blocks
        self.repetition = repetition
        self.pattern = pattern

    def __call__(self, model: Any) -> dict[str, Any]:
        import torch

        state = model._headroom_two_probe
        stream = state["copy_stream"]
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        enqueue_start = __import__("time").perf_counter_ns()
        with torch.cuda.stream(stream):
            start.record(stream)
            if self.direction == "h2d":
                state["device"][: self.byte_count].copy_(
                    state["host"][: self.byte_count], non_blocking=True
                )
            else:
                state["host"][: self.byte_count].copy_(
                    state["device"][: self.byte_count], non_blocking=True
                )
            end.record(stream)
        enqueue_us = (__import__("time").perf_counter_ns() - enqueue_start) / 1000.0
        end.synchronize()
        copy_ms = float(start.elapsed_time(end))
        destination = state["device"] if self.direction == "h2d" else state["host"]
        sample = destination[: min(4096, self.byte_count)].cpu()
        return {
            "activity": "idle",
            "direction": self.direction,
            "blocks": self.blocks,
            "bytes": self.byte_count,
            "repetition": self.repetition,
            "cpu_enqueue_us": enqueue_us,
            "copy_ms": copy_ms,
            "effective_gib_per_s": self.byte_count / 1024**3 / (copy_ms / 1000.0),
            "blocks_per_second": self.blocks / (copy_ms / 1000.0),
            "copy_valid": bool(torch.all(sample == self.pattern).item()),
        }
