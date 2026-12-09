from __future__ import annotations

import subprocess
import threading
import json
import unittest
from unittest import mock
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarking.setup import validate_asap_prefetch_runtime as runtime


REPO_ROOT = Path(__file__).resolve().parents[2]


class ValidateAsapPrefetchRuntimeTest(unittest.TestCase):
    def test_compiler_contract_rejects_vista_host_compiler(self) -> None:
        with mock.patch.dict(
            "os.environ",
            {"CC": "/home1/apps/nvidia/bin/nvc", "CXX": "/home1/apps/nvidia/bin/nvc++"},
        ):
            with self.assertRaisesRegex(SystemExit, "container compiler mismatch"):
                runtime.validate_compilers()

    def test_compiler_contract_accepts_pinned_container_compilers(self) -> None:
        with (
            mock.patch.dict("os.environ", runtime.PINNED_COMPILERS),
            mock.patch.object(Path, "is_file", return_value=True),
            mock.patch("os.access", return_value=True),
        ):
            self.assertEqual(runtime.validate_compilers(), runtime.PINNED_COMPILERS)

    def test_host_memory_contract_requires_safety_headroom(self) -> None:
        with self.assertRaisesRegex(SystemExit, "insufficient host memory"):
            runtime.validate_host_memory(95.99)
        self.assertEqual(
            runtime.validate_host_memory(102.87),
            {
                "available_gib": 102.87,
                "cache_budget_gb": 80,
                "minimum_headroom_gib": 16,
            },
        )

    def test_reads_mem_available(self) -> None:
        with TemporaryDirectory(prefix="asap-meminfo-") as directory:
            meminfo = Path(directory) / "meminfo"
            meminfo.write_text(
                "MemTotal:       121634816 kB\nMemAvailable:  107866112 kB\n",
                encoding="utf-8",
            )
            self.assertEqual(runtime.read_mem_available_gib(meminfo), 102.869140625)

    def test_gpu_operating_state_records_clocks_power_and_topology(self) -> None:
        with mock.patch.object(
            runtime,
            "command",
            side_effect=[
                "NVIDIA H100, GPU-1, 00000000:01:00.0, P0, 1200, 1980, 250, 700",
                "GPU0 CPU Affinity\nGPU0 X",
            ],
        ):
            state = runtime.gpu_operating_state()
        self.assertIn("clocks.current.sm", state["query_fields"])
        self.assertIn("power.limit", state["query_fields"])
        self.assertEqual(state["rows"][0][1], "GPU-1")
        self.assertIn("GPU0 X", state["topology"])

    def test_pinned_patch_ids_match_clean_applied_sources(self) -> None:
        with TemporaryDirectory(prefix="asap-runtime-contract-") as directory:
            checkout = Path(directory) / "sglang"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--no-checkout",
                    str(REPO_ROOT / "sglang"),
                    str(checkout),
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--quiet", runtime.PINNED_UPSTREAM],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "config", "user.name", "Runtime Contract Test"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "config", "user.email", "test@localhost"],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "am",
                    "--quiet",
                    str(REPO_ROOT / "containers" / "patches" / "sglang_asap_prefetch.patch"),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "am",
                    "--quiet",
                    str(
                        REPO_ROOT
                        / "containers"
                        / "patches"
                        / "0001-Trace-exact-prefill-and-KV-demand-state.patch"
                    ),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "am",
                    "--quiet",
                    str(
                        REPO_ROOT
                        / "containers"
                        / "patches"
                        / "0001-Trace-HiCache-write-buffer-occupancy.patch"
                    ),
                ],
                check=True,
            )
            for patch_name in (
                "0001-Add-research-only-device-KV-demotion-control.patch",
                "0001-Evict-LMCache-KV-after-synchronizing-stores.patch",
            ):
                subprocess.run(
                    [
                        "git",
                        "-C",
                        str(checkout),
                        "am",
                        "--quiet",
                        str(REPO_ROOT / "containers" / "patches" / patch_name),
                    ],
                    check=True,
                )
            patch_ids = runtime.stable_patch_ids(
                runtime.git_output(
                    checkout,
                    "format-patch",
                    "--stdout",
                    f"{runtime.PINNED_UPSTREAM}..HEAD",
                )
            )

            for relative in ("managers/cache_controller.py", "managers/scheduler.py", "models/qwen2.py",
                             "observability/asap_prefetch_trace.py"):
                source = checkout / "python/sglang/srt" / relative
                compile(source.read_text(), str(source), "exec")
            namespace = {}
            trace_source = checkout / "python/sglang/srt/observability/asap_prefetch_trace.py"
            exec(compile(trace_source.read_text(), str(trace_source), "exec"), namespace)
            trace_file = Path(directory) / "observer.jsonl"
            trace = namespace["AsapPrefetchTrace"](str(trace_file))
            observed_threads = []
            marker = mock.Mock()
            marker.synchronize.side_effect = lambda: observed_threads.append(threading.get_ident())
            trace.set_context(["cohort"])
            trace.observe_completion("prefill_completed", marker)
            trace.clear_context()
            trace.close()
            self.assertEqual(len(observed_threads), 1)
            self.assertNotEqual(observed_threads[0], threading.get_ident())
            trace_rows = [json.loads(line) for line in trace_file.read_text().splitlines()]
            self.assertEqual(trace_rows[0]["request_ids"], ["cohort"])
            self.assertEqual(trace_rows[-1]["event"], "trace_finalized")
            self.assertEqual(trace_rows[-1]["pending_cuda_events"], 0)
        self.assertEqual(patch_ids, runtime.PINNED_SGLANG_PATCH_IDS)
        lmcache_patch = (
            REPO_ROOT / "containers" / "patches" / "lmcache_sglang_nested_kv.patch"
        ).read_text(encoding="utf-8")
        self.assertEqual(
            runtime.stable_patch_ids(lmcache_patch),
            runtime.PINNED_LMCACHE_PATCH_IDS,
        )


if __name__ == "__main__":
    unittest.main()
