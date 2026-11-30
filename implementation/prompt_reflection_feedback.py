"""Bounded, source-addressable diagnostics for reflection only, never generation.

The character bound covers the serialized JSON, not model tokens. The caller must
check the complete reflection prompt with its tokenizer before invoking a model.
"""
import hashlib
import json
import re
from decimal import Decimal


def serialize_feedback(pack):
    def diagnostic_value(value):
        if isinstance(value, Decimal):
            # Reflection evidence only: retain exact digits and numeric type,
            # rather than round through a binary float or change the scorer.
            return {'decimal': str(value)}
        raise TypeError('Unsupported reflection diagnostic type: ' + type(value).__name__)
    return json.dumps(pack, ensure_ascii=True, sort_keys=True, separators=(',', ':'),
                      default=diagnostic_value)


def _digest(value):
    return hashlib.sha256(serialize_feedback(value).encode()).hexdigest()


def _excerpt(text, limit, start=0):
    text = str(text)
    end = min(len(text), start + limit)
    return dict(text=text[start:end], start=start, end=end,
                original_chars=len(text), sha256=hashlib.sha256(text.encode()).hexdigest(),
                truncated=start != 0 or end != len(text))


def _related(left, right):
    return left == right or left.startswith(right + '/') or right.startswith(left + '/')


def build_reflection_feedback(task, row, *, raw_path=None, max_chars=16000):
    """Return JSON-serializable evidence with exact excerpts and explicit omissions.

    Prioritize failed/review paths; match ancestor decisions as well as exact
    paths (presence/branch/count choices can explain a downstream missing fact).
    Text retrieval is lexical and not a claim that all relevant evidence was found.
    """
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 2048:
        raise ValueError('REFLECTION_DIAGNOSTIC_BUDGET_MUST_BE_AT_LEAST_2048_CHARS')
    semantic = row.get('optimizer_semantic', {})
    issues = semantic.get('issues', [])
    failed = [i for i in issues if i.get('disposition') != 'pass']
    traces = row.get('generation', {}).get('trace', [])
    calls = row.get('calls', [])
    candidates = []
    for n, trace in enumerate(traces or calls):
        decision = trace.get('decision', trace.get('hole', {}))
        path = decision.get('path', decision.get('target', ''))
        matches = [i.get('path', '') for i in failed if _related(path, i.get('path', ''))]
        if failed and not matches:
            continue
        call = trace.get('call', trace)
        question = trace.get('question')
        location = 'generation.trace.question'
        if question is None:
            # Fallback is the actual user message; it may include initial context.
            messages = call.get('conversation_messages', [])
            question = next((m.get('content', '') for m in reversed(messages)
                             if m.get('role') == 'user'), '')
            location = 'calls.conversation_messages.last_user'
        candidates.append((len(matches), n, path, matches, trace, call, question, location))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    sources = {key: value for key, value in task.get('input', {}).items()
               if isinstance(value, str) and key != 'kind'}
    # Failed field names and scalar expected facts help locate evidence in prose.
    # Expected facts are explicitly scorer feedback, not source truth or generation input.
    terms = set()
    for issue in failed:
        terms.update(re.findall(r'[A-Za-z][A-Za-z0-9]{2,}', issue.get('path', '').replace('_', ' ')))
        if isinstance(issue.get('expected'), (str, int, float)):
            terms.update(re.findall(r'[A-Za-z0-9]{3,}', str(issue['expected'])))
    source_offsets = []
    for field, source in sources.items():
        positions = {0}
        for term in sorted(terms):
            match = re.search(re.escape(term), source, re.IGNORECASE)
            if match:
                positions.add(max(0, match.start() - 100))
        source_offsets.extend((field, source, p) for p in sorted(positions)[:4])
    limit, records = 1200, 4
    while True:
        selected = candidates[:records]
        pack = dict(version='reflection-diagnostics-v1', purpose='reflection_only',
                    task_id=task.get('id'), raw_path=raw_path,
                    input_sha256=_digest(task.get('input')), schema_sha256=_digest(task.get('schema')),
                    output_sha256=hashlib.sha256(str(row.get('output', '')).encode()).hexdigest(),
                    status=row.get('status'), schema_valid=row.get('schema_valid'),
                    semantic_status=semantic.get('status'), semantic_pass=semantic.get('passed'),
                    error=_excerpt(row.get('error') or '', limit),
                    evidence_policy='Excerpts only; source offsets are Unicode characters. Lexical retrieval may miss evidence. Scorer expected values are hypotheses to check against source, not source truth. Raw files remain complete.',
                    budget=dict(max_serialized_chars=max_chars, tokenizer_checked=False),
                    omitted=dict(issues=max(0, len(failed)-records),
                                 matched_calls=max(0, len(candidates)-records),
                                 source_excerpts=max(0, len(source_offsets)-records)),
                    issues=[], calls=[], source_excerpts=[])
        for issue in failed[:records]:
            pack['issues'].append({key: _excerpt(value if isinstance(value, str) else serialize_feedback(value), limit)
                                   for key, value in issue.items()})
        for _, n, path, matches, trace, call, question, location in selected:
            mask = trace.get('mask_metrics', call.get('mask_metrics', {})) or {}
            headroom = trace.get('context_budget', call.get('context_budget', {})) or {}
            pack['calls'].append(dict(index=n, path=_excerpt(path, limit),
                kind=trace.get('decision', trace.get('hole', {})).get('kind'),
                matched_issue_paths=[_excerpt(p, limit) for p in matches[:records]],
                question_location=location, question=_excerpt(question, limit),
                answer=_excerpt(trace.get('wire', call.get('text', '')), limit),
                finish_reason=call.get('finish_reason'),
                mask={k: mask[k] for k in ('distribution', 'steps', 'removed_mass_mean',
                      'removed_mass_max', 'argmax_blocked_steps') if k in mask},
                headroom={k: headroom[k] for k in ('model_context_tokens', 'input_tokens',
                    'remaining_answer_tokens', 'certified_hole_allowance', 'source_truncated') if k in headroom}))
        for field, source, start in source_offsets[:records]:
            pack['source_excerpts'].append(dict(field=field, excerpt=_excerpt(source, limit, start)))
        if len(serialize_feedback(pack)) <= max_chars:
            return pack
        if limit > 64:
            limit //= 2
        elif records:
            records -= 1
        else:
            raise ValueError('REFLECTION_METADATA_EXCEEDS_DIAGNOSTIC_BUDGET')
