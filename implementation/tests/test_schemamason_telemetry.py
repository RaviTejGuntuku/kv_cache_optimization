import unittest
from types import SimpleNamespace

from implementation.schemamason_telemetry import finish, session_class


class TelemetryTests(unittest.TestCase):
    def test_forced_positions_do_not_consume_mask_steps_or_model_selected_counts(self):
        session = session_class(object)()
        session.eos = {0}
        call = dict(output_ids=[], input_ids=[8, 9], logical_input_tokens=2,
                    prefix_reused_tokens=1, prefix_processed_tokens=1,
                    model_inputs=[dict(token_ids=[9]), dict(token_ids=[1, 2])],
                    forced_spans=[dict(token_ids=[1, 2])])
        for token, origin in [(1, 'forced'), (2, 'forced'), (3, 'model_selected'), (0, 'model_selected')]:
            call['output_ids'].append(token)
            session.trace_token(call, token, origin=origin, engine=object())
        row = dict(calls=[call], output='{}', mask_metrics={'per_step':[{'token':3}, {'token':0}]})
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: str(ids), encode=lambda text, **kw: [4, 5])
        finish(row, tokenizer)
        events = call['token_events']
        self.assertEqual([e['output_offset'] for e in events], [0, 1, 2, 3])
        self.assertEqual([e.get('mask_step') for e in events], [None, None, 0, 1])
        self.assertIsNone(events[0]['removed_mass'])
        self.assertEqual(events[2]['mask_measurement']['token'], 3)
        self.assertEqual(row['token_accounting']['model_selected_output_tokens'], 1)
        self.assertEqual(row['token_accounting']['eos_tokens'], 1)
        self.assertEqual(row['token_accounting']['actual_model_input_tokens'], 3)
        self.assertEqual(row['token_accounting']['forced_prefill_tokens'], 2)


if __name__ == '__main__':
    unittest.main()
