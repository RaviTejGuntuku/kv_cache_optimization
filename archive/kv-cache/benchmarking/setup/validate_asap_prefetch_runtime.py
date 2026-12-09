#!/usr/bin/env python3
from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

PINNED_UPSTREAM = "454228e071aa906fe3cbf56deb40e52986bce08a"
PINNED_LMCACHE = "cfb5c52ae12bc9df39c77422c46212c46fa2d332"
PINNED_SGLANG_PATCH_IDS = (
    "de9724212cd28356373e0fce830ca01d018396c4",
    "fc3d2fb891b39f9dbbcaa6c76276c8249f858299",
    "549b27a1b9809bbdbde13bffe3c289fe79b77aac",
    "cb641ad2722d977853a27dc69209f733eb42c24e",
    "4026656d3b6aa2c47451a276228cff9fe042d4be",
    "ca695d72e465cf9e6cf823466b06c6eb310fcfb9",
    "d9bf970ffc5854697e6e81db0eb61fbb18008d20",
    "7140a7e01495f8c70936e066d32245acdfa53763",
)
PINNED_LMCACHE_PATCH_IDS = (
    "c47c1606aa71cb40335c26c47f99a0000ebb75ea",
)
PINNED_TORCH = "2.9.1+cu129"
PINNED_CUDA = "12.9"
PINNED_TRANSFORMERS = "5.3.0"
PINNED_GRPC_SERVICER = "0.5.0"
PINNED_KERNELS = "0.14.1"
PINNED_HOST_CACHE_GB = 80
MINIMUM_HOST_HEADROOM_GIB = 16
PINNED_COMPILERS = {
    "CC": "/usr/bin/gcc",
    "CXX": "/usr/bin/g++",
}


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def git_output(repository: Path, *args: str) -> str:
    return command(
        "git",
        "-c",
        f"safe.directory={repository}",
        "-C",
        str(repository),
        *args,
    )


def git_revision(repository: Path, revision: str) -> str:
    return git_output(repository, "rev-parse", revision)


def stable_patch_ids(patch: str) -> tuple[str, ...]:
    completed = subprocess.run(
        ["git", "patch-id", "--stable"],
        input=patch,
        text=True,
        capture_output=True,
        check=True,
    )
    return tuple(line.split()[0] for line in completed.stdout.splitlines())


def validate_compilers() -> dict[str, str]:
    observed = {name: os.environ.get(name, "") for name in PINNED_COMPILERS}
    if observed != PINNED_COMPILERS:
        raise SystemExit(
            f"container compiler mismatch: expected {PINNED_COMPILERS}, found {observed}"
        )
    unavailable = [
        path
        for path in PINNED_COMPILERS.values()
        if not Path(path).is_file() or not os.access(path, os.X_OK)
    ]
    if unavailable:
        raise SystemExit(f"container compilers are unavailable: {unavailable}")
    return observed


def read_mem_available_gib(meminfo: Path = Path("/proc/meminfo")) -> float:
    fields = {
        line.split(":", 1)[0]: line.split()[1]
        for line in meminfo.read_text(encoding="utf-8").splitlines()
        if ":" in line
    }
    if "MemAvailable" not in fields:
        raise SystemExit(f"MemAvailable is missing from {meminfo}")
    return int(fields["MemAvailable"]) / (1024 * 1024)


def validate_host_memory(available_gib: float) -> dict[str, float | int]:
    required_gib = PINNED_HOST_CACHE_GB + MINIMUM_HOST_HEADROOM_GIB
    if available_gib < required_gib:
        raise SystemExit(
            "insufficient host memory: "
            f"{available_gib:.2f} GiB available, {required_gib} GiB required "
            f"for an {PINNED_HOST_CACHE_GB} GB cache plus safety headroom"
        )
    return {
        "available_gib": round(available_gib, 2),
        "cache_budget_gb": PINNED_HOST_CACHE_GB,
        "minimum_headroom_gib": MINIMUM_HOST_HEADROOM_GIB,
    }


def gpu_operating_state() -> dict[str, object]:
    fields = (
        "name,uuid,pci.bus_id,pstate,clocks.current.sm,clocks.max.sm,"
        "power.draw,power.limit"
    )
    rows = command(
        "nvidia-smi",
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ).splitlines()
    return {
        "query_fields": fields.split(","),
        "rows": [row.split(", ") for row in rows],
        "topology": command("nvidia-smi", "topo", "-m"),
    }


def main() -> None:
    import sglang
    import torch
    import yaml

    compilers = validate_compilers()
    host_memory = validate_host_memory(read_mem_available_gib())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    gpu_name = torch.cuda.get_device_name(0)
    if "GH200" not in gpu_name and "H100" not in gpu_name:
        raise SystemExit(f"expected an H100 or GH200 GPU, found {gpu_name}")
    if torch.__version__ != PINNED_TORCH:
        raise SystemExit(
            f"Torch mismatch: expected {PINNED_TORCH}, found {torch.__version__}"
        )
    if torch.version.cuda != PINNED_CUDA:
        raise SystemExit(
            f"CUDA runtime mismatch: expected {PINNED_CUDA}, found {torch.version.cuda}"
        )
    if importlib.metadata.version("transformers") != PINNED_TRANSFORMERS:
        raise SystemExit("transformers version mismatch")
    if importlib.metadata.version("smg-grpc-servicer") != PINNED_GRPC_SERVICER:
        raise SystemExit("smg-grpc-servicer version mismatch")
    if importlib.metadata.version("kernels") != PINNED_KERNELS:
        raise SystemExit("kernels version mismatch")
    import sgl_kernel  # noqa: F401
    import sglang.srt.server_args  # noqa: F401
    from sglang.srt.managers.io_struct import ASAPEvictDeviceCacheReqInput  # noqa: F401
    sglang_root = Path("/opt/sglang")
    if not sglang_root.is_dir():
        raise SystemExit("instrumented /opt/sglang checkout is missing")
    upstream = git_revision(sglang_root, "HEAD~8")
    if upstream != PINNED_UPSTREAM:
        raise SystemExit(f"SGLang upstream mismatch: {upstream}")
    patch_head = git_revision(sglang_root, "HEAD")
    instrumentation_patch_ids = stable_patch_ids(
        git_output(sglang_root, "format-patch", "--stdout", f"{PINNED_UPSTREAM}..HEAD")
    )
    if instrumentation_patch_ids != PINNED_SGLANG_PATCH_IDS:
        raise SystemExit(
            "instrumentation patch mismatch: "
            f"expected {PINNED_SGLANG_PATCH_IDS}, found {instrumentation_patch_ids}"
        )
    lmcache_root = Path("/opt/lmcache")
    if not lmcache_root.is_dir():
        raise SystemExit("pinned /opt/lmcache checkout is missing")
    lmcache_revision = git_revision(lmcache_root, "HEAD")
    if lmcache_revision != PINNED_LMCACHE:
        raise SystemExit(f"LMCache revision mismatch: {lmcache_revision}")
    lmcache_patch_ids = stable_patch_ids(
        git_output(lmcache_root, "diff", "--binary", "HEAD")
    )
    if lmcache_patch_ids != PINNED_LMCACHE_PATCH_IDS:
        raise SystemExit(
            "LMCache compatibility patch mismatch: "
            f"expected {PINNED_LMCACHE_PATCH_IDS}, found {lmcache_patch_ids}"
        )
    import lmcache
    import lmcache.c_ops  # noqa: F401

    workspace_root = Path(os.environ.get("WORKSPACE_ROOT", "/workspace"))
    lmcache_config_path = workspace_root / "containers/lmcache_asap_prefetch.yaml"
    lmcache_config = yaml.safe_load(lmcache_config_path.read_text())
    expected_lmcache_config = {
        "chunk_size": 256,
        "local_cpu": True,
        "max_local_cpu_size": PINNED_HOST_CACHE_GB,
        "use_layerwise": True,
        "local_disk": None,
        "max_local_disk_size": 0,
        "remote_url": None,
        "enable_blending": False,
    }
    mismatches = {
        key: lmcache_config.get(key)
        for key, expected in expected_lmcache_config.items()
        if lmcache_config.get(key) != expected
    }
    if mismatches:
        raise SystemExit(f"LMCache baseline config mismatch: {mismatches}")

    report = {
        "valid": True,
        "gpu": gpu_name,
        "gpu_count": torch.cuda.device_count(),
        "gpu_operating_state": gpu_operating_state(),
        "host_memory": host_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "compilers": compilers,
        "sglang": sglang.__version__,
        "kernels": PINNED_KERNELS,
        "sglang_upstream": upstream,
        "instrumentation_head": patch_head,
        "instrumentation_patch_ids": instrumentation_patch_ids,
        "asap_device_demotion_control": True,
        "lmcache_revision": lmcache_revision,
        "lmcache_patch_ids": lmcache_patch_ids,
        "lmcache_version": getattr(lmcache, "__version__", "unknown"),
        "lmcache_config": expected_lmcache_config,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
