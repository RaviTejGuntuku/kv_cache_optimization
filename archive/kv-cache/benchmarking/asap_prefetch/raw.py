from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


CONTEXT_FIELDS = (
    ("server", "server"),
    ("sweep", "sweep"),
    ("b", "B"),
    ("k", "K"),
    ("f", "F"),
    ("rep", "repetition"),
    ("phase", "phase"),
    ("position", "sequence_position"),
    ("lane", "lane"),
)

TRIAL_CONTEXT_FIELDS = tuple(
    target for _, target in CONTEXT_FIELDS if target != "lane"
)


def request_context(request_id: str) -> dict:
    """Recover trace identity fields encoded by the ASAP runner in a request ID."""
    if not request_id.startswith("asap|"):
        return {}
    encoded = {}
    for part in request_id.split("|")[1:]:
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        encoded[key] = value
    required = {"server", "sweep", "b", "k", "rep", "phase"}
    if not required <= encoded.keys():
        return {}
    context = {
        "server": encoded["server"],
        "sweep": encoded["sweep"],
        "b": int(encoded["b"]),
        "k": int(encoded["k"]),
        "rep": int(encoded["rep"]),
        "phase": encoded["phase"],
    }
    if "f" in encoded:
        context["f"] = int(encoded["f"])
    for field in ("position", "lane"):
        if field in encoded:
            context[field] = int(encoded[field])
    return context


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def attach_node_contexts(rows: list[dict]) -> list[dict]:
    """Link context-free D2H events to the request that later reuses each node."""
    contexts_by_node: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        for item in row.get("node_contexts") or []:
            context = dict(item)
            node_id = int(context.pop("node_id"))
            if context not in contexts_by_node[node_id]:
                contexts_by_node[node_id].append(context)
    output = []
    for row in rows:
        result = dict(row)
        if not result.get("contexts") and result.get("node_ids"):
            result["contexts"] = [
                context
                for node_id in result["node_ids"]
                for context in contexts_by_node.get(int(node_id), [])
            ]
        output.append(result)
    return output


def expand_event_contexts(row: dict) -> list[dict]:
    """Make one analyzable event per distinct request context in a merged transfer."""
    contexts = row.get("contexts") or []
    if not contexts:
        contexts = [
            context
            for request_id in row.get("request_ids") or []
            if (context := request_context(str(request_id)))
        ]
    if not contexts:
        return [dict(row)]
    expanded = []
    seen = set()
    total_trace_bytes = sum(int(context.get("trace_bytes", 0)) for context in contexts)
    trial_context_counts: dict[tuple, int] = {}
    identities = []
    for context in contexts:
        values = {
            target: context[source]
            for source, target in CONTEXT_FIELDS
            if source in context
        }
        identity = tuple(values.get(target) for _, target in CONTEXT_FIELDS)
        trial_identity = tuple(values.get(target) for target in TRIAL_CONTEXT_FIELDS)
        identities.append((identity, trial_identity))
    for identity, trial_identity in set(identities):
        trial_context_counts[trial_identity] = (
            trial_context_counts.get(trial_identity, 0) + 1
        )
    for context in contexts:
        result = dict(row)
        for source, target in CONTEXT_FIELDS:
            if source in context:
                result[target] = context[source]
        if "transfer_id" in context:
            result["transfer_id"] = int(context["transfer_id"])
        identity = tuple(result.get(target) for _, target in CONTEXT_FIELDS)
        if identity not in seen:
            trial_identity = tuple(
                result.get(target) for target in TRIAL_CONTEXT_FIELDS
            )
            result["_duration_weight"] = 1 / trial_context_counts[trial_identity]
            for field in (
                "bytes",
                "delta_bytes",
                "requested_bytes",
                "required_bytes",
            ):
                if field in result and len(contexts) > 1:
                    if total_trace_bytes:
                        result[field] = round(
                            int(result[field])
                            * int(context.get("trace_bytes", 0))
                            / total_trace_bytes
                        )
                    else:
                        result[field] = int(result[field]) // len(contexts)
            expanded.append(result)
            seen.add(identity)
    return expanded or [dict(row)]


def load_raw(root: Path) -> tuple[list[dict], list[dict]]:
    clients = []
    events = []
    for path in root.rglob("client_measurements.jsonl"):
        clients.extend(read_jsonl(path))
    for path in root.rglob("server_events.jsonl"):
        for row in attach_node_contexts(read_jsonl(path)):
            events.extend(expand_event_contexts(row))
    return clients, events
