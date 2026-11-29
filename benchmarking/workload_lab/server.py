from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from re import sub
from urllib.parse import unquote, urlparse

from benchmarking.workload_lab.empirical import import_empirical_bundle
from benchmarking.workload_lab.exporters import export_workload
from benchmarking.workload_lab.generator import generate_synthetic
from benchmarking.workload_lab.run_db import DEFAULT_DB_PATH, get_run, list_runs, register_run, to_dict
from benchmarking.workload_lab.sampler import sample_trace
from benchmarking.workload_lab.schema import MemoryTierSpec, WorkloadSpec, gib, model_profile, read_jsonl


DASHBOARD_PATH = Path("tools/workload_lab_dashboard/index.html")
DEFAULT_OUTPUT_ROOT = Path("generated/workload_lab")
UPLOAD_ROOT = DEFAULT_OUTPUT_ROOT / "uploads"


def _load_workload(root: Path) -> dict:
    return {
        "manifest": json.loads((root / "manifest.json").read_text(encoding="utf-8")),
        "objects": read_jsonl(root / "objects.jsonl"),
        "requests": read_jsonl(root / "requests.jsonl"),
        "trace": read_jsonl(root / "page_trace.jsonl"),
        "audit": json.loads((root / "audit_report.json").read_text(encoding="utf-8")),
    }


def _float(payload: dict, key: str, default: float) -> float:
    value = payload.get(key, default)
    return float(default if value in {None, ""} else value)


def _int(payload: dict, key: str, default: int) -> int:
    value = payload.get(key, default)
    return int(default if value in {None, ""} else value)


def _optional_int(payload: dict, key: str) -> int | None:
    value = payload.get(key)
    return None if value in {None, ""} else int(value)


def _spec_from_payload(payload: dict, source_mode: str) -> WorkloadSpec:
    page_tokens = _int(payload, "page_tokens", 256)
    policies = payload.get("policies", "OPT,LRU,FIFO,RRIP")
    if isinstance(policies, str):
        policies = [item.strip().upper() for item in policies.split(",") if item.strip()]
    return WorkloadSpec(
        workload_id=str(payload.get("workload_id") or f"workload_{int(time.time())}"),
        source_mode=source_mode,
        model=model_profile(str(payload.get("model", "Qwen/Qwen2.5-7B-Instruct"))),
        page_tokens=page_tokens,
        tiers=[
            MemoryTierSpec("HBM", gib(_float(payload, "hbm_gib", 24.0)), _float(payload, "hbm_kv_fraction", 0.70)),
            MemoryTierSpec("DRAM", gib(_float(payload, "dram_gib", 128.0)), _float(payload, "dram_kv_fraction", 0.60)),
            MemoryTierSpec("SSD", gib(_float(payload, "ssd_gib", 512.0)), _float(payload, "ssd_kv_fraction", 0.50)),
        ],
        request_count=_int(payload, "request_count", 64),
        tenant_count=_int(payload, "tenants", 4),
        arrival_rate_rps=_float(payload, "arrival_rate", 8.0),
        concurrency=_int(payload, "concurrency", 8),
        seed=_int(payload, "seed", 7),
        output_len=_int(payload, "output_len", 1),
        target_reuse_distance_pages=_optional_int(payload, "target_reuse_distance_pages"),
        max_reuse_distance_pages=_optional_int(payload, "max_reuse_distance_pages"),
        object_pages=_int(payload, "object_pages", 4),
        objects_per_request=_int(payload, "objects_per_request", 3),
        unique_pages_per_request=_int(payload, "unique_pages_per_request", 1),
        policies=policies,
        metadata={"lmcache_chunk_tokens": page_tokens, "vllm_block_tokens": page_tokens},
    )


def _create_workload(payload: dict, db_path: Path) -> dict:
    source_mode = str(payload.get("source_mode", "synthetic"))
    spec = _spec_from_payload(payload, source_mode)
    if source_mode == "synthetic":
        workload = generate_synthetic(spec)
    elif source_mode == "trace_sample":
        source = _trace_source_from_payload(payload)
        if not source.exists():
            raise FileNotFoundError(f"trace source not found: {source}")
        workload = sample_trace(source, spec, reorder=bool(payload.get("reorder", True)))
    elif source_mode == "empirical_bundle":
        bundle_root = Path(str(payload.get("bundle_root") or ""))
        if not bundle_root.exists():
            raise FileNotFoundError(f"bundle root not found: {bundle_root}")
        workload = import_empirical_bundle(bundle_root, spec, request_limit=_optional_int(payload, "request_limit"))
    else:
        raise ValueError(f"unsupported source_mode: {source_mode}")

    output_root = payload.get("output_root")
    if output_root:
        root = Path(str(output_root))
    else:
        root = DEFAULT_OUTPUT_ROOT / f"{spec.workload_id}__{int(time.time() * 1000)}"
    manifest = export_workload(workload, root, simulate=not bool(payload.get("no_simulate", False)))
    run = register_run(db_path, root, manifest, metadata={"command": "ui-create", "criteria": payload})
    return {"run": to_dict(run), "workload": _load_workload(root)}


def _trace_source_from_payload(payload: dict) -> Path:
    content = payload.get("trace_content")
    if content not in {None, ""}:
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        raw_name = str(payload.get("trace_filename") or "uploaded_trace.json")
        safe_name = sub(r"[^A-Za-z0-9_.-]+", "_", Path(raw_name).name)
        suffix = Path(safe_name).suffix or ".json"
        path = UPLOAD_ROOT / f"{int(time.time() * 1000)}__{Path(safe_name).stem}{suffix}"
        path.write_text(str(content), encoding="utf-8")
        payload["source_path"] = str(path)
        payload.pop("trace_content", None)
        return path
    return Path(str(payload.get("source_path") or ""))


class WorkloadLabHandler(BaseHTTPRequestHandler):
    db_path = DEFAULT_DB_PATH
    dashboard_path = DASHBOARD_PATH

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, payload: dict | list, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, text: str, *, content_type: str = "text/html") -> None:
        body = text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in {"/", "/index.html"}:
            self._send_text(self.dashboard_path.read_text(encoding="utf-8"))
            return
        if path == "/api/runs":
            self._send_json([to_dict(record) for record in list_runs(self.db_path)])
            return
        if path.startswith("/api/runs/"):
            run_id = path.removeprefix("/api/runs/")
            record = get_run(self.db_path, run_id)
            if record is None:
                self._send_json({"error": "run not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                payload = _load_workload(Path(record.output_root))
            except FileNotFoundError as exc:
                self._send_json({"error": f"artifact file missing: {exc.filename}"}, HTTPStatus.NOT_FOUND)
                return
            payload["run"] = to_dict(record)
            self._send_json(payload)
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path != "/api/workloads":
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            self._send_json(_create_workload(payload, self.db_path), HTTPStatus.CREATED)
        except (FileNotFoundError, ValueError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": f"workload creation failed: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def serve(db_path: Path = DEFAULT_DB_PATH, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    class Handler(WorkloadLabHandler):
        pass

    Handler.db_path = db_path
    Handler.dashboard_path = DASHBOARD_PATH
    httpd = ThreadingHTTPServer((host, port), Handler)
    return httpd
