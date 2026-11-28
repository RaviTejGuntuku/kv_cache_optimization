"""Exhaustive token-path oracle for byte/token Pareto completion distances."""
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import unittest
from implementation.mask_client import MaskClient


class DfaBudgetDistances(unittest.TestCase):
    def test_shortest_token_path_can_require_more_bytes(self):
        words = ['bb', 'aaaa', 'abbbbb']
        rows = [[-1] * 128]
        accepting = [False]
        for word in words:
            state = 0
            for byte in word.encode():
                if rows[state][byte] < 0:
                    rows[state][byte] = len(rows)
                    rows.append([-1] * 128)
                    accepting.append(False)
                state = rows[state][byte]
            accepting[state] = True
        vocabulary = ['a', 'aaaa', 'b', 'bbb', 'ab']
        eos = len(vocabulary)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vocab.json'
            path.write_text(json.dumps(dict(vocabulary=vocabulary + ['EOS'], eos_id=eos)))
            with MaskClient(path) as client:
                result = client.command(op='compile', id='d', spec=dict(kind='dfa',
                    byte_dfa=dict(transitions=rows, accepting=accepting), max_value_bytes=8192))
                self.assertEqual(result['status'], 'compiled')
                serial = 0
                for byte_limit in [1, 2, 3, 4, 6, 8192]:
                    allowed_words = {word for word in words if len(word) <= byte_limit}
                    @lru_cache(None)
                    def viable(prefix, tokens):
                        if tokens < 1:
                            return False
                        if prefix in allowed_words:
                            return True
                        if tokens == 1 or not any(word.startswith(prefix) for word in allowed_words):
                            return False
                        return any(viable(prefix + token, tokens - 1) for token in vocabulary)
                    for budget in [1, 2, 3, 4, 5]:
                        pending = [()]
                        while pending:
                            prefix_tokens = pending.pop()
                            serial += 1
                            identity = str(serial)
                            state = client.command(op='start', id=identity, domain='d',
                                max_tokens=budget, max_value_bytes=byte_limit)
                            for token in prefix_tokens:
                                state = client.command(op='accept', id=identity, token=token,
                                    position=state['position'], generation=state['generation'])
                            prefix = ''.join(vocabulary[token] for token in prefix_tokens)
                            remaining = budget - len(prefix_tokens)
                            expected = [i for i, token in enumerate(vocabulary)
                                if viable(prefix + token, remaining - 1)]
                            if remaining > 0 and prefix in allowed_words:
                                expected.append(eos)
                            self.assertEqual(state['allowed'], expected,
                                (byte_limit, budget, prefix_tokens, state))
                            pending.extend(prefix_tokens + (token,) for token in expected if token != eos)
                            client.command(op='cancel', id=identity, generation=state['generation'])
