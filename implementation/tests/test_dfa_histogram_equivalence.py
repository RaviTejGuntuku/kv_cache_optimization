"""Compare optimized capacity counting against the original byte recurrence."""
import random
import unittest

from implementation.completion_certificate import _dfa_histogram, CompletionUncertified


def original_histogram(graph, maximum, saturation):
    current = [0] * len(graph['transitions'])
    current[0] = 1
    counts = []
    for _ in range(maximum + 1):
        counts.append(min(saturation, sum(n for n, yes in zip(current, graph['accepting']) if yes)))
        following = [0] * len(current)
        for state, count in enumerate(current):
            if count:
                for target in graph['transitions'][state]:
                    if target >= 0:
                        following[target] = min(saturation, following[target] + count)
        current = following
    return counts


class HistogramEquivalenceTests(unittest.TestCase):
    def test_seeded_automata_match_original_at_every_length(self):
        rng = random.Random(0)
        for case in range(100):
            states = rng.randrange(1, 9)
            graph = dict(transitions=[[rng.randrange(-1, states) for _ in range(16)] for _ in range(states)],
                         accepting=[bool(rng.randrange(2)) for _ in range(states)])
            for saturation in (0, 1, 2, 7, 100):
                with self.subTest(case=case, saturation=saturation):
                    self.assertEqual(_dfa_histogram(graph, 40, saturation),
                                     original_histogram(graph, 40, saturation))

    def test_periodic_language_does_not_become_a_constant_tail(self):
        graph = dict(transitions=[[1], [0]], accepting=[True, False])
        self.assertEqual(_dfa_histogram(graph, 12, 5), [1, 0] * 6 + [1])

    def test_equal_accepted_totals_are_not_a_state_fixed_point(self):
        graph = dict(transitions=[[1], [2], [3], [3]], accepting=[False, False, False, True])
        self.assertEqual(_dfa_histogram(graph, 8, 5), [0, 0, 0, 1, 1, 1, 1, 1, 1])

    def test_multiplicity_and_saturated_tail(self):
        graph = dict(transitions=[[0] * 256], accepting=[True])
        actual = _dfa_histogram(graph, 524160, 1000)
        self.assertEqual(len(actual), 524161)
        self.assertEqual(actual[:4], [1, 256, 1000, 1000])
        self.assertTrue(all(count == 1000 for count in actual[2:]))

    def test_reachable_invalid_transition_is_still_rejected(self):
        with self.assertRaises(CompletionUncertified):
            _dfa_histogram(dict(transitions=[[1]], accepting=[False]), 2, 3)


if __name__ == '__main__':
    unittest.main()
