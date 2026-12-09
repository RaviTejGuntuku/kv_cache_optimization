"""CPU admission comparison; never presented as GPU end-to-end speedup."""
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import types

from transformers import AutoTokenizer, AutoConfig
from implementation.context_admission import ByteChatTokenizer, ContextAdmissionError
from implementation.preserved_context_admission import PreservedPromptAdmission, PreparedPromptEnvelope
from implementation.prepared_schema import PreparedSchema
from implementation.prompt_template_bundle import load_template_bundle
from implementation.prompt_model_catalog import PINS
from implementation.resident_experiment import instruction

BASELINE = 'aedd5f73c'
OUT = Path('experiments/results/schemamason-admission-reuse-20261209')


def certificate(factory, args, kwargs):
    try:
        return factory(*args, **kwargs).certificate
    except ContextAdmissionError as error:
        return error.certificate


def main():
    source = subprocess.check_output(['git', 'show', BASELINE+':implementation/preserved_context_admission.py'], text=True)
    baseline = types.ModuleType('frozen_admission')
    exec(compile(source, '<frozen-admission>', 'exec'), baseline.__dict__)
    bundle = load_template_bundle('experiments/specs/prompt_optimization_tacc/deterministic_local_v3.json')
    selected = json.loads(Path('experiments/specs/schemamason_performance_pilot/selection.json').read_text())['selected']
    tasks = {t['id']:t for t in json.loads(Path('experiments/specs/revised_semantic60/tasks.json').read_text())['tasks']}
    models = ['mistralai/Mistral-Nemo-Instruct-2407', 'mistralai/Mistral-7B-Instruct-v0.3']
    profiles = [(m, AutoTokenizer.from_pretrained(m, revision=PINS[m], local_files_only=True),
                 AutoConfig.from_pretrained(m, revision=PINS[m], local_files_only=True).max_position_embeddings) for m in models]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        vocab = Path(td)/'vocab.json'
        vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]], eos_id=256)))
        for task_id in selected:
            task = tasks[task_id]
            with PreparedSchema.prepare(task['schema'], vocab, ByteChatTokenizer(), 257,
                    completion_policy={'max_value_bytes':4096}, measure_mass=False) as handle:
                artifact = handle._masks.artifact
                capacity = handle._masks.manifest['semantic_index_capacity']
                case = dict(handle._prepared['case'], task=instruction(task), source='')
                for model, tokenizer, limit in profiles:
                    start = time.perf_counter()
                    envelope = PreparedPromptEnvelope(artifact, capacity, case['schema'], tokenizer)
                    prepare_seconds = time.perf_counter()-start
                    args = (artifact, capacity, case, tokenizer, limit)
                    kwargs = dict(model_id=model, schema_context='omit', template_bundle=bundle)
                    expected = certificate(baseline.PreservedPromptAdmission, args, kwargs)
                    observed = certificate(PreservedPromptAdmission, args, dict(kwargs, _envelope=envelope))
                    assert expected == observed, (task_id, model)
                    samples = {'baseline':[], 'prepared':[]}
                    for repetition in range(5):
                        order = ('baseline','prepared') if repetition%2 == 0 else ('prepared','baseline')
                        for variant in order:
                            factory = baseline.PreservedPromptAdmission if variant == 'baseline' else PreservedPromptAdmission
                            options = kwargs if variant == 'baseline' else dict(kwargs, _envelope=envelope)
                            start = time.perf_counter()
                            actual = certificate(factory, args, options)
                            elapsed = time.perf_counter()-start
                            assert actual == expected
                            samples[variant].append(elapsed)
                    rows.append(dict(task=task_id, model=model, revision=PINS[model], status=expected['status'],
                        required_context_tokens=expected['required_context_tokens'], envelope_prepare_seconds=prepare_seconds,
                        seconds=samples, mean_seconds={k:statistics.mean(v) for k,v in samples.items()},
                        median_seconds={k:statistics.median(v) for k,v in samples.items()}, certificates_equal=True))
                    print(task_id, model, rows[-1]['mean_seconds'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(scope='CPU admission only; byte-reference compiled artifact and actual pinned tokenizers; no model/GPU execution',
        baseline_commit=BASELINE, baseline_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        optimized_source_sha256=hashlib.sha256(Path('implementation/preserved_context_admission.py').read_bytes()).hexdigest(),
        repetitions=5, order='alternated; one unmeasured comparison first', rows=rows)
    (OUT/'measurements.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
