"""CPU-only real-tokenizer/mask smoke; scripted answers are not model results."""
import argparse
import hashlib
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer
from implementation.prepared_schema import PreparedSchema
from implementation.run_semantic_tasks import exact_json, parse_json
from implementation.resident_experiment import instruction


class ScriptedTokenSession:
    def __init__(self, tokenizer, vocabulary, eos, wires):
        self.tokenizer, self.vocabulary = tokenizer, vocabulary
        self.eos, self.wires = {eos}, iter(wires)
        self.ids, self.calls = [], []
        self.context, self.cache = 32768, None
        self.config = {'do_sample':False}

    def generate(self, ids, budget, *, phase, engine):
        wire = next(self.wires)
        tokens = self.tokenizer.encode(wire, add_special_tokens=False) + [next(iter(self.eos))]
        assert len(tokens) <= budget
        call = dict(input_ids=list(ids), output_ids=[], finish_reason=None, phase=phase)
        self.calls.append(call)
        for token in tokens:
            logits = torch.zeros(self.vocabulary)
            logits[token] = 20.
            engine.mask(logits)
            if not torch.isfinite(logits[token]):
                raise AssertionError(('SCRIPTED_TARGET_TOKEN_BLOCKED', wire, len(call['output_ids']), token))
            engine.accept(token)
            call['output_ids'].append(token)
        call['finish_reason'] = 'eos'
        self.ids = list(ids) + tokens[:-1]
        return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vocabulary', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    task_path = Path('experiments/specs/targeted_semantic60/tasks.json')
    task = next(t for t in parse_json(task_path.read_text())['tasks'] if t['id']=='M-eval-262')
    fixture_path = Path('experiments/results/20261130_semantic_question_cpu_fixtures/M-eval-262.json')
    fixture = parse_json(fixture_path.read_text())
    wires = [t['fixture_answer'] if t['request'].get('response_codec') in
             ('json_number_text','json_object_text','json_value_text') else exact_json(t['fixture_answer'])
             for t in fixture['trace']]
    vocab = parse_json(args.vocabulary.read_text())
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',
        revision='b968826d9c46dd6066d109eabc6255188de91218', local_files_only=True)
    started = time.monotonic()
    print('PREPARING M-eval-262 with real Qwen vocabulary, no model', flush=True)
    handle = PreparedSchema.prepare(task['schema'], args.vocabulary, tokenizer, len(vocab['vocabulary']),
                                    completion_policy={'max_value_bytes':4096}, measure_mass=False)
    try:
        prepared_seconds = time.monotonic()-started
        session = ScriptedTokenSession(tokenizer, len(vocab['vocabulary']), vocab['eos_id'], wires)
        print('CHECKING scripted target tokens against real masks', flush=True)
        result = handle.generate_semantic(session, instruction(task), task_id=task['id'])
        assert result['schema_valid'] and result['result']['value']==task['reference']
        result.update(kind='cpu-scripted-tokenizer-smoke-not-model-accuracy', task_id=task['id'],
                      prepare_seconds=prepared_seconds, total_seconds=time.monotonic()-started,
                      tasks_sha256=hashlib.sha256(task_path.read_bytes()).hexdigest(),
                      fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest())
        (args.output/'result.json').write_text(exact_json(result))
        print(exact_json(dict(schema_valid=True, target_tokens_admitted=True,
                              calls=len(session.calls), total_seconds=result['total_seconds'])), flush=True)
    finally:
        handle.close()


if __name__=='__main__':
    main()
