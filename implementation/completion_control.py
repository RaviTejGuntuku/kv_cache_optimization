"""Shared completion signals and certified-mask handoff, without output repair.

The native mask owns budget reachability. This module never invents a suffix or
admits a masked token. Live generation retains model choice whenever two or more
transitions are permitted; only a singleton mask is deterministically forced.
"""
import json


def terminates(wire, token, token_bytes, eos, decision):
    """Classify a whole token transition, including content-plus-closure tokens."""
    if token == eos:
        return True
    # An accepting index/count/number prefix still needs explicit EOS.
    if decision['kind'] in ('CHOICE', 'PRESENCE', 'COUNT'):
        return False
    candidate = wire + token_bytes
    if not candidate.lstrip().startswith((b'"', b'[', b'{')):
        return False
    try:
        json.loads(candidate)
        return True
    except (ValueError, UnicodeDecodeError):
        return False


def select_refusing(allowed, wire, vocabulary, eos, decision, rng):
    """CPU adversary refuses termination; controller handles forced handoff.

    The deterministic tiebreak among closing tokens is a diagnostic policy, not
    the live-model policy. The live model retains choice among those tokens.
    """
    if not allowed:
        raise RuntimeError('COMPLETION_DEAD_END')
    candidates = [t for t in allowed if not terminates(wire, t, vocabulary[t], eos, decision)]
    return dict(token=rng.choice(candidates) if candidates else min(allowed),
                actor='selector' if candidates else 'runtime',
                nonterminating_count=len(candidates))


class CompletionControl:
    """Live-path singleton forcing over a budget-aware full constraint mask."""
    def __init__(self, vocabulary, eos, decision):
        self.vocabulary, self.eos, self.decision = vocabulary, eos, decision
        self.wire = b''
        self.position = 0
        self.events = []
        self.pending = None

    def apply(self, logits, allowed):
        # Only inspect token bytes when no semantic choice remains. This avoids
        # parsing every allowed continuation in the live decoding hot path.
        ids = allowed.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            raise RuntimeError('COMPLETION_INVARIANT_VIOLATION: empty admitted mask')
        if ids.numel() == 1:
            token = int(ids[0])
            logits.fill_(-float('inf'))
            logits[token] = 0
            self.pending = token
            self.events.append(dict(position=self.position, token=token,
                termination=terminates(self.wire, token, self.vocabulary[token], self.eos, self.decision)))

    def accept(self, token):
        if self.pending is not None and token != self.pending:
            raise RuntimeError('COMPLETION_FORCED_TOKEN_IGNORED')
        self.pending = None
        if token != self.eos:
            self.wire += self.vocabulary[token]
        self.position += 1

    @property
    def metrics(self):
        return dict(policy='certified-singleton-v1', forced_tokens=len(self.events),
                    forced_termination_tokens=sum(e['termination'] for e in self.events),
                    events=list(self.events))
