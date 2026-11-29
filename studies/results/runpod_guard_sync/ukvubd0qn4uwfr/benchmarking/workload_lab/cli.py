from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarking.workload_lab.empirical import import_empirical_bundle
from benchmarking.workload_lab.exporters import export_workload
from benchmarking.workload_lab.generator import generate_synthetic
from benchmarking.workload_lab.policies import simulate_many
from benchmarking.workload_lab.run_db import DEFAULT_DB_PATH, list_runs, register_existing, register_run, to_dict
from benchmarking.workload_lab.sampler import sample_trace
from benchmarking.workload_lab.schema import MemoryTierSpec, WorkloadSpec, gib, model_profile, read_jsonl
from benchmarking.workload_lab.server import serve


def _tiers(args: argparse.Namespace) -> list[MemoryTierSpec]:
    return [
        MemoryTierSpec("HBM", gib(args.hbm_gib), args.hbm_kv_fraction),
        MemoryTierSpec("DRAM", gib(args.dram_gib), args.dram_kv_fraction),
        MemoryTierSpec("SSD", gib(args.ssd_gib), args.ssd_kv_fraction),
    ]


def _spec(args: argparse.Namespace, source_mode: str) -> WorkloadSpec:
    return WorkloadSpec(
        workload_id=args.workload_id,
        source_mode=source_mode,
        model=model_profile(args.model),
        page_tokens=args.page_tokens,
        tiers=_tiers(args),
        request_count=args.request_count,
        tenant_count=args.tenants,
        arrival_rate_rps=args.arrival_rate,
        concurrency=args.concurrency,
        seed=args.seed,
        output_len=args.output_len,
        target_reuse_distance_pages=args.target_reuse_distance_pages,
        max_reuse_distance_pages=args.max_reuse_distance_pages,
        object_pages=args.object_pages,
        objects_per_request=args.objects_per_request,
        unique_pages_per_request=args.unique_pages_per_request,
        policies=[item.strip().upper() for item in args.policies.split(",") if item.strip()],
        metadata={"lmcache_chunk_tokens": args.page_tokens, "vllm_block_tokens": args.page_tokens},
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--db", default=DEFAULT_DB_PATH, type=Path)
    parser.add_argument("--no-register", action="store_true")
    parser.add_argument("--workload-id", default="workload_lab_demo")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--page-tokens", type=int, default=256)
    parser.add_argument("--hbm-gib", type=float, default=24.0)
    parser.add_argument("--dram-gib", type=float, default=128.0)
    parser.add_argument("--ssd-gib", type=float, default=512.0)
    parser.add_argument("--hbm-kv-fraction", type=float, default=0.70)
    parser.add_argument("--dram-kv-fraction", type=float, default=0.60)
    parser.add_argument("--ssd-kv-fraction", type=float, default=0.50)
    parser.add_argument("--request-count", type=int, default=64)
    parser.add_argument("--tenants", type=int, default=4)
    parser.add_argument("--arrival-rate", type=float, default=8.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-len", type=int, default=1)
    parser.add_argument("--target-reuse-distance-pages", type=int)
    parser.add_argument("--max-reuse-distance-pages", type=int)
    parser.add_argument("--object-pages", type=int, default=4)
    parser.add_argument("--objects-per-request", type=int, default=3)
    parser.add_argument("--unique-pages-per-request", type=int, default=1)
    parser.add_argument("--policies", default="OPT,LRU,FIFO,RRIP")
    parser.add_argument("--no-simulate", action="store_true")


def _cmd_generate(args: argparse.Namespace) -> None:
    workload = generate_synthetic(_spec(args, "synthetic"))
    manifest = export_workload(workload, args.output_root, simulate=not args.no_simulate)
    run = None if args.no_register else register_run(args.db, args.output_root, manifest, metadata={"command": "generate-synthetic"})
    print(json.dumps({"output_root": str(args.output_root), "manifest": manifest, "run": to_dict(run) if run else None}, indent=2))


def _cmd_sample(args: argparse.Namespace) -> None:
    workload = sample_trace(args.source, _spec(args, "trace_sample"), reorder=not args.no_reorder)
    manifest = export_workload(workload, args.output_root, simulate=not args.no_simulate)
    run = None if args.no_register else register_run(
        args.db,
        args.output_root,
        manifest,
        metadata={"command": "sample-trace", "source": str(args.source), "reordered": not args.no_reorder},
    )
    print(json.dumps({"output_root": str(args.output_root), "manifest": manifest, "run": to_dict(run) if run else None}, indent=2))


def _cmd_import(args: argparse.Namespace) -> None:
    workload = import_empirical_bundle(args.bundle_root, _spec(args, "empirical_bundle"), request_limit=args.request_limit)
    manifest = export_workload(workload, args.output_root, simulate=not args.no_simulate)
    run = None if args.no_register else register_run(
        args.db,
        args.output_root,
        manifest,
        metadata={"command": "import-empirical", "bundle_root": str(args.bundle_root), "request_limit": args.request_limit},
    )
    print(json.dumps({"output_root": str(args.output_root), "manifest": manifest, "run": to_dict(run) if run else None}, indent=2))


def _cmd_simulate(args: argparse.Namespace) -> None:
    manifest = json.loads((args.workload_root / "manifest.json").read_text(encoding="utf-8"))
    trace = read_jsonl(args.workload_root / "page_trace.jsonl")
    spec = WorkloadSpec(
        workload_id=manifest["workload_id"],
        source_mode=manifest.get("source_mode", "exported"),
        model=model_profile(manifest["model"]["model_id"]),
        page_tokens=int(manifest["page_tokens"]),
        tiers=[
            MemoryTierSpec(tier["name"], int(tier["total_bytes"]), float(tier["kv_fraction"]))
            for tier in manifest.get("tiers", [])
        ],
        request_count=int(manifest["num_requests"]),
        tenant_count=1,
        arrival_rate_rps=float(manifest.get("arrival_rate_rps", 0.0)),
        concurrency=int(manifest.get("concurrency", 1)),
        policies=[item.strip().upper() for item in args.policies.split(",") if item.strip()],
    )
    from benchmarking.workload_lab.schema import PageAccess, Workload

    workload = Workload(spec=spec, objects=[], requests=[], page_trace=[PageAccess(**row) for row in trace])
    print(json.dumps(simulate_many(workload, spec.policies), indent=2, sort_keys=True))


def _cmd_inspect(args: argparse.Namespace) -> None:
    manifest = json.loads((args.workload_root / "manifest.json").read_text(encoding="utf-8"))
    requests = read_jsonl(args.workload_root / "requests.jsonl")
    objects = read_jsonl(args.workload_root / "objects.jsonl")
    trace = read_jsonl(args.workload_root / "page_trace.jsonl")
    row = requests[min(args.request_index, max(0, len(requests) - 1))] if requests else {}
    print(json.dumps({
        "manifest": manifest,
        "object_sample": objects[: min(3, len(objects))],
        "request_sample": row,
        "page_trace_sample": trace[: min(args.trace_rows, len(trace))],
    }, indent=2, sort_keys=True))


def _cmd_register(args: argparse.Namespace) -> None:
    record = register_existing(args.db, args.workload_root, metadata={"command": "register-run"})
    print(json.dumps(to_dict(record), indent=2, sort_keys=True))


def _cmd_list_runs(args: argparse.Namespace) -> None:
    print(json.dumps([to_dict(record) for record in list_runs(args.db, limit=args.limit)], indent=2, sort_keys=True))


def _cmd_serve(args: argparse.Namespace) -> None:
    httpd = serve(args.db, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Serving KV Workload Lab at {url}")
    print(f"Run DB: {args.db}")
    httpd.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fabricate, import, simulate, and inspect KV-page reuse workloads.")
    sub = parser.add_subparsers(required=True)

    gen = sub.add_parser("generate-synthetic")
    _add_common(gen)
    gen.set_defaults(func=_cmd_generate)

    sample = sub.add_parser("sample-trace")
    _add_common(sample)
    sample.add_argument("--source", required=True, type=Path)
    sample.add_argument("--no-reorder", action="store_true")
    sample.set_defaults(func=_cmd_sample)

    imp = sub.add_parser("import-empirical")
    _add_common(imp)
    imp.add_argument("--bundle-root", required=True, type=Path)
    imp.add_argument("--request-limit", type=int)
    imp.set_defaults(func=_cmd_import)

    sim = sub.add_parser("simulate")
    sim.add_argument("--workload-root", required=True, type=Path)
    sim.add_argument("--policies", default="OPT,LRU,FIFO,RRIP")
    sim.set_defaults(func=_cmd_simulate)

    inspect = sub.add_parser("inspect")
    inspect.add_argument("--workload-root", required=True, type=Path)
    inspect.add_argument("--request-index", type=int, default=0)
    inspect.add_argument("--trace-rows", type=int, default=8)
    inspect.set_defaults(func=_cmd_inspect)

    register = sub.add_parser("register-run")
    register.add_argument("--workload-root", required=True, type=Path)
    register.add_argument("--db", default=DEFAULT_DB_PATH, type=Path)
    register.set_defaults(func=_cmd_register)

    runs = sub.add_parser("list-runs")
    runs.add_argument("--db", default=DEFAULT_DB_PATH, type=Path)
    runs.add_argument("--limit", type=int, default=50)
    runs.set_defaults(func=_cmd_list_runs)

    server = sub.add_parser("serve-dashboard")
    server.add_argument("--db", default=DEFAULT_DB_PATH, type=Path)
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8765)
    server.set_defaults(func=_cmd_serve)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
