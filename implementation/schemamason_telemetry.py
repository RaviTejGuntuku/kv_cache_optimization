"""Opt-in comparison traces; all timestamps are process monotonic wall time."""
import time


def session_class(base):
    class TracedSession(base):
        def prefix(self, ids):
            common = 0
            for left, right in zip(ids, self.ids):
                if left != right:
                    break
                common += 1
            call = self.calls[-1]
            call['call_id'] = len(self.calls) - 1
            call['logical_input_tokens'] = len(ids)
            call['prefix_reused_tokens'] = common
            call['prefix_started_at'] = time.monotonic()
            before = self.counters['prefill_input_tokens']
            try:
                return super().prefix(ids)
            finally:
                call['prefix_processed_tokens'] = self.counters['prefill_input_tokens'] - before
                call['prefix_finished_at'] = time.monotonic()

        def forward(self, ids, kind='decode'):
            started = time.monotonic()
            event = dict(kind=kind, token_ids=list(ids), started_at=started,
                         context_offset=len(self.ids))
            if self.calls:
                self.calls[-1].setdefault('model_inputs', []).append(event)
            try:
                result = super().forward(ids, kind=kind)
                self.sync()
                event['completed'] = True
                return result
            finally:
                event['finished_at'] = time.monotonic()

        def trace_token(self, call, token, *, engine=None, origin='model_selected', argmax=None):
            event = dict(output_offset=len(call['output_ids'])-1, token_id=int(token),
                         timestamp=time.monotonic(), origin=origin, eos=token in self.eos)
            if origin == 'forced':
                event['removed_mass'] = None
                event['mask_applicability'] = 'not_applicable_no_logits'
            elif engine is None:
                event.update(removed_mass=0., pre_mask_argmax=argmax, argmax_blocked=False,
                             mask_applicability='no_grammar_mask')
            else:
                # The mask's raw step is retained separately; reference its index.
                event['mask_step'] = sum(e['origin'] == 'model_selected'
                                         for e in call.get('token_events', []))
                event['mask_applicability'] = 'measured'
            call.setdefault('token_events', []).append(event)
    return TracedSession


def finish(row, tokenizer):
    calls = row.get('calls', [])
    for call in calls:
        steps = call.get('mask_metrics', row.get('mask_metrics', {})).get('per_step', [])
        for event in call.get('token_events', []):
            if 'mask_step' in event:
                event['mask_measurement'] = steps[event['mask_step']]
        call['output_text'] = tokenizer.decode(call['output_ids'], skip_special_tokens=False)
        call['actual_model_input_tokens'] = sum(len(e['token_ids']) for e in call.get('model_inputs', []))
        call['forced_prefill_tokens'] = sum(len(s['token_ids']) for s in call.get('forced_spans', []))
        call['model_selected_output_tokens'] = sum(e['origin'] == 'model_selected' and not e['eos'] for e in call.get('token_events', []))
        call['eos_tokens'] = sum(e['eos'] for e in call.get('token_events', []))
    row['token_accounting'] = {key: sum(c.get(key, 0) for c in calls) for key in
        ('logical_input_tokens', 'prefix_reused_tokens', 'prefix_processed_tokens',
         'actual_model_input_tokens', 'forced_prefill_tokens', 'model_selected_output_tokens', 'eos_tokens')}
    row['final_document_token_ids'] = tokenizer.encode(row.get('output', ''), add_special_tokens=False)
    row['token_accounting']['final_document_tokens'] = len(row['final_document_token_ids'])
    if row.get('system') == 'ours':
        row['constructor_emission'] = dict(origin='constructor_serialization',
            token_ids=row['final_document_token_ids'], removed_mass=None,
            mask_applicability='not_applicable_no_logits',
            note='Entire returned document is serialized by constructor; model answers are retained separately by hole.')
    row['telemetry'] = dict(version='schemamason-v1', clock='monotonic_seconds',
                            latency='instrumented', stages_overlap=True,
                            gpu_times='components GPU events; wall timings are not GPU time')
