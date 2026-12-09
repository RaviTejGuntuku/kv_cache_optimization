"""Selectable hole masks and same-prefix probability-mass diagnostics.

The runtime still checks every answer in every mode. This module never repairs
an answer or changes a compiled plan. Diagnostics precede top-k/top-p sampling.
"""
import math
import hashlib


def syntax_schema(schema):
    """Project resolved local JSON Schema onto types, not value assertions."""
    if isinstance(schema, bool):
        return {}
    if not isinstance(schema, dict):
        raise ValueError('INVALID_LOCAL_SCHEMA')
    if '$ref' in schema or '$dynamicRef' in schema:
        raise ValueError('SYNTAX_MASK_REQUIRES_RESOLVED_SCHEMA')
    result = {}
    if 'type' in schema:
        result['type'] = schema['type']
    for key in ('items', 'additionalProperties'):
        if isinstance(schema.get(key), dict):
            result[key] = syntax_schema(schema[key])
    if 'properties' in schema:
        result['properties'] = {k: syntax_schema(v) for k, v in schema['properties'].items()}
    if 'prefixItems' in schema:
        result['prefixItems'] = [syntax_schema(v) for v in schema['prefixItems']]
    # Intersection/alternatives may carry type constraints. oneOf becomes anyOf:
    # exclusivity is a value restriction, not basic JSON typing.
    if 'allOf' in schema:
        result['allOf'] = [syntax_schema(v) for v in schema['allOf']]
    alternatives = []
    for key in ('anyOf', 'oneOf'):
        if key in schema:
            alternatives.append({'anyOf': [syntax_schema(v) for v in schema[key]]})
    if alternatives:
        result.setdefault('allOf', []).extend(alternatives)
    return result


def _syntax_mask(holes, decision, budget):
    if hasattr(holes, 'syntax_mask'):
        return holes.syntax_mask(decision, budget)
    from implementation.live_comparison import BaselineMask
    kind = decision['kind']
    maximum = decision.get('max_value_bytes', holes.max_value_bytes)
    common = dict(max_value_bytes=maximum)
    if kind in ('CHOICE', 'PRESENCE', 'COUNT'):
        # An arbitrary integer, not the current finite choice/count domain.
        spec = dict(kind='number', integer=True, max_value_bytes=holes.max_value_bytes)
        return holes.make_native(spec, budget, common), 'syntax_integer'
    schema = decision.get('schema_constraints', {})
    shape = decision.get('canonical_shape')
    typ = schema.get('type') if isinstance(schema, dict) else None
    typ = typ or (shape if shape != 'json' else None)
    if typ == 'string':
        return holes.make_native(dict(kind='string', max_value_bytes=holes.max_value_bytes),
                                 budget, common), 'syntax_string'
    if typ in ('number', 'integer'):
        return holes.make_native(dict(kind='number', integer=typ == 'integer',
                                      max_value_bytes=holes.max_value_bytes),
                                 budget, common), 'syntax_' + typ
    projected = syntax_schema(schema)
    if typ is not None:
        projected['type'] = typ
    if decision.get('role') == 'additional_properties' or decision.get('response_codec') == 'json_object_text':
        projected['type'] = 'object'
    # Object order is not a type constraint. strict_mode=False in BaselineMask
    # also preserves optional and additional keys in this projected schema.
    return BaselineMask('xgrammar_any_order', projected, holes.tokenizer, holes.vocab_size), 'syntax_json'


class MaskEngine:
    """Session engine API; owned mask sessions are released by close()."""
    def __init__(self, active, kind, *, mode, temperature, measure, shadow=None):
        self.active, self.shadow, self.kind = active, shadow, kind
        self.mode, self.temperature, self.measure = mode, temperature, measure
        self.tokens = []
        self.steps = []
        self.closed = False
        self.completion_control = None
        self.eos_ids = None

    def mask(self, logits):
        import torch
        if self.closed:
            raise RuntimeError('MASK_ENGINE_CLOSED')
        original = logits
        # Zero probes recover the actual token mask even if an original logit is
        # already -inf. Hard masks are required to preserve all allowed logits.
        def allowed(mask):
            if mask is None:
                return torch.ones_like(original, dtype=torch.bool)
            probe = mask(torch.zeros_like(original).unsqueeze(0), self.tokens)[0]
            if ((probe != 0) & torch.isfinite(probe)).any():
                raise RuntimeError('MASK_MODIFIED_ALLOWED_LOGITS')
            return torch.isfinite(probe)
        active_allowed = allowed(self.active)
        syntax_allowed = allowed(self.shadow) if self.shadow is not None else None
        if syntax_allowed is not None and (active_allowed & ~syntax_allowed).any():
            raise RuntimeError('FULL_MASK_NOT_SUBSET_OF_SYNTAX_MASK')
        if self.measure:
            scale = self.temperature if self.temperature > 0 else 1.0
            probabilities = torch.softmax(original.float() / scale, dim=-1)
            if not torch.isfinite(probabilities).all():
                raise RuntimeError('NONFINITE_PREMASK_DISTRIBUTION')
            def removed(bits):
                return max(0.0, min(1.0, float(probabilities[~bits].sum().item())))
            host_allowed = active_allowed.detach().cpu()
            argmax_token = int(original.argmax())
            row = dict(removed_mass=removed(active_allowed),
                       mask_sha256=hashlib.sha256(host_allowed.numpy().tobytes()).hexdigest(),
                       argmax_blocked=not bool(host_allowed[argmax_token]),
                       argmax_token=argmax_token, allowed_tokens=int(host_allowed.sum()))
            if self.eos_ids is not None:
                row['eos_allowed'] = any(bool(host_allowed[t]) for t in self.eos_ids)
            if syntax_allowed is not None:
                row['syntax_removed_mass'] = removed(syntax_allowed)
                row['additional_constraint_mass'] = max(0.0, row['removed_mass'] - row['syntax_removed_mass'])
            self.steps.append(row)
        logits.masked_fill_(~active_allowed, -float('inf'))
        if self.completion_control is not None:
            self.completion_control.apply(logits, active_allowed)

    def accept(self, token):
        if self.completion_control is not None:
            self.completion_control.accept(token)
        self.tokens.append(token)
        if self.measure and self.steps:
            self.steps[-1]['token'] = int(token)

    @property
    def metrics(self):
        masses = [s['removed_mass'] for s in self.steps]
        total = sum(masses)
        result = dict(mask_mode=self.mode, mask_kind=self.kind, enabled=self.measure,
                      distribution='temperature_before_mask_and_top_k_top_p' if self.temperature > 0
                      else 'raw_logit_softmax_for_greedy',
                      steps=len(masses), removed_mass_sum=total,
                      removed_mass_mean=total / len(masses) if masses else 0.0,
                      removed_mass_max=max(masses, default=0.0),
                      argmax_blocked_steps=sum(s['argmax_blocked'] for s in self.steps),
                      per_step=[dict(s) for s in self.steps])
        if self.completion_control is not None:
            result['completion_control'] = self.completion_control.metrics
        if self.shadow is not None:
            result['syntax_removed_mass_sum'] = sum(s['syntax_removed_mass'] for s in self.steps)
            result['additional_constraint_mass_sum'] = sum(s['additional_constraint_mass'] for s in self.steps)
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            for mask in (self.active, self.shadow):
                if mask is not None and hasattr(mask, 'cancel'):
                    mask.cancel()


def make_engine(holes, decision, budget, mode, temperature=1.0, measure=True):
    """Return an engine for 0=unmasked, 1=syntax/type, 2=full local mask.

    Full mode rejects legacy syntax-only fallbacks rather than presenting them
    as exact local-domain enforcement in the constraint ablation.
    """
    if type(mode) is not int or mode not in (0, 1, 2):
        raise ValueError('mask mode must be 0, 1, or 2')
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('temperature must be finite and nonnegative')
    active = shadow = None
    try:
        if mode == 0:
            kind = 'unmasked'
        elif mode == 1:
            active, kind = _syntax_mask(holes, decision, budget)
        else:
            active, kind = holes.make(decision, budget, allow_semantic_failure=False)
            if kind == 'syntax_only_json':
                raise ValueError('FULL_HOLE_MASK_UNAVAILABLE')
            if measure:
                shadow, _ = _syntax_mask(holes, decision, budget)
        return MaskEngine(active, kind, mode=mode, temperature=temperature,
                          measure=measure, shadow=shadow)
    except BaseException:
        for mask in (active, shadow):
            if mask is not None and hasattr(mask, 'cancel'):
                mask.cancel()
        raise
