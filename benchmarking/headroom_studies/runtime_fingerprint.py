from __future__ import annotations

import importlib.metadata
import os
import subprocess
from pathlib import Path
from typing import Any


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def runtime_fingerprint(repository_root: Path) -> dict[str, Any]:
    import torch

    cuda = torch.cuda.is_available()
    payload: dict[str, Any] = {
        "repository_commit": _git_commit(repository_root),
        "packages": {
            name: _package_version(name)
            for name in ("torch", "vllm", "lmcache", "transformers")
        },
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda,
        "attention_backend_env": os.getenv("VLLM_ATTENTION_BACKEND"),
        "allow_long_max_model_len_env": os.getenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN"),
    }
    if cuda:
        properties = torch.cuda.get_device_properties(0)
        payload["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "total_memory_bytes": int(properties.total_memory),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
        }
    return payload
