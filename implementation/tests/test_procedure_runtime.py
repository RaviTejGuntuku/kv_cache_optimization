"""Native shared procedure execution, budgets, and hostile artifact checks."""
import copy
import unittest
from implementation.tests import test_finite as finite
from implementation.runtime_session import RuntimeSession
from implementation.run_semantic_tasks import exact_json


def call(index, cost):
    return dict(op='call', procedure=index, min_bytes=cost)


def array(item):
    return dict(op='array', item=item, min_items=0, max_items=2, min_bytes=2)


class ProcedureRuntime(unittest.TestCase):
    setUp = finite.Pipeline.setUp
    call = finite.Pipeline.call
    compile = finite.Pipeline.compile

    def artifact(self, budget=100):
        artifact = self.compile({'enum': ['x', 'y']}, budget)['artifact']
        leaf = artifact['plan']
        artifact['procedures'] = [leaf, array(call(0, 3)), array(call(1, 2))]
        artifact['plan'] = call(2, 2)
        return artifact

    def test_calls_preserve_values_paths_and_interactive_handoffs(self):
        artifact = self.artifact()
        responses = [2, 1, 0, 0]
        result = self.call(finite.RUNTIME, artifact, responses)
        self.assertEqual(result['value'], [['x'], []])
        path = self.path/'procedures.json'
        path.write_text(exact_json(artifact))
        with RuntimeSession(path, executable=finite.RUNTIME) as session:
            used = []
            for answer in responses:
                request = session.receive()
                self.assertEqual(request, self.call(finite.RUNTIME, artifact, used))
                self.assertEqual(request['status'], 'need_input')
                session.send(answer)
                used.append(answer)
            self.assertEqual(session.receive(), result)

    def test_budget_reservations_filter_choices_before_model_answer(self):
        artifact = self.artifact(5)
        first = self.call(finite.RUNTIME, artifact, [])
        self.assertEqual((first['min_count'], first['max_count']), (0, 1))
        # After selecting one child, only [] fits; no futile value hole is offered.
        self.assertEqual(self.call(finite.RUNTIME, artifact, [1])['value'], [[]])
        self.assertEqual(self.call(finite.RUNTIME, artifact, [2])['code'], 'MODEL_OUTPUT_INVALID')
        artifact['max_output_bytes'] = 2
        self.assertEqual(self.call(finite.RUNTIME, artifact, [])['value'], [])

    def test_malformed_calls_fail_before_any_hole(self):
        original = self.artifact()
        mutations = []
        for index in [-1, 0, 3, 1.5, '0', True]:
            artifact = copy.deepcopy(original)
            artifact['procedures'][0] = call(index, 3)
            mutations.append(artifact)
        artifact = copy.deepcopy(original)
        artifact['plan']['min_bytes'] = 1
        mutations.append(artifact)
        artifact = copy.deepcopy(original)
        artifact['procedures'][1]['item']['min_bytes'] = 1
        mutations.append(artifact)
        artifact = copy.deepcopy(original)
        artifact['procedures'] = {}
        mutations.append(artifact)
        for artifact in mutations:
            with self.subTest(artifact=artifact):
                self.assertEqual(self.call(finite.RUNTIME, artifact, [])['code'], 'INVALID_ARTIFACT')

    def test_long_alias_chain_executes_without_recursive_call_stack(self):
        artifact = self.compile({'const': 'done'})['artifact']
        leaf = artifact['plan']
        cost = leaf['min_bytes']
        artifact['procedures'] = [leaf] + [call(index, cost) for index in range(10000)]
        artifact['plan'] = call(10000, cost)
        self.assertEqual(self.call(finite.RUNTIME, artifact, [])['value'], 'done')
