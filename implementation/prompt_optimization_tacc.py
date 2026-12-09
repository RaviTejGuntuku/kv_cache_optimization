"""Real GEPA search with a resident local model; no external API or provisioning.

Optimization evaluations are new immutable documents, not answer retries. GPU raw
measurements stay on the remote host until the ordinary verified sync.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from implementation import resident_experiment as resident
from implementation.completion_certificate import policy_values
from implementation.headroom_replay import write_immutable, export_vocabulary
from implementation.optimization_pilot import selected_tasks
from implementation.prompt_model_catalog import pinned_revision, weight_loading_options, adapt_context
from implementation.run_semantic_tasks import parse_json
from implementation.targeted_semantic_scoring import score


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def forbidden_terms(tasks):
    terms = {t['id'] for t in tasks}
    def visit(v):
        if isinstance(v, str) and len(v) >= 24:
            terms.add(v)
        elif isinstance(v, dict):
            for value in v.values(): visit(value)
        elif isinstance(v, list):
            for value in v: visit(value)
    for task in tasks: visit(task.get('reference'))
    return sorted(terms)


def check_split(tasks, split):
    by_id = {t['id']: t for t in tasks}
    groups = [split[k] for k in ('train', 'validation', 'screen')]
    if len(by_id) != len(tasks):
        raise ValueError('DUPLICATE_TASK_IDS')
    if any(len(ids) != len(set(ids)) or set(ids)-by_id.keys() for ids in groups):
        raise ValueError('INVALID_SPLIT_IDS')
    if any(set(groups[i]) & set(groups[j]) for i in range(3) for j in range(i)):
        raise ValueError('SPLIT_OVERLAP')
    families = split.get('family_by_id', {})
    if families:
        if set(families) != set(by_id):
            raise ValueError('SPLIT_FAMILY_COVERAGE')
        family_groups = [{families[i] for i in ids} for ids in groups]
        if any(family_groups[i] & family_groups[j] for i in range(3) for j in range(i)):
            raise ValueError('SPLIT_FAMILY_OVERLAP')
    if not all(groups):
        raise ValueError('EMPTY_SPLIT')
    return by_id


class LocalEvaluator:
    def __init__(self, args):
        import torch
        determinism = None
        if getattr(args, 'strict_determinism', False):
            from implementation.deterministic_runtime import configure
            determinism = configure(args.seed)
        import xgrammar as xgr
        from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, GenerationConfig
        from benchmarking.grammar_headroom import structured_generation_session as backend
        from implementation.prompt_model_catalog import require_text_causal_config
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('ONE_VISIBLE_GPU_REQUIRED')
        self.args, self.backend = args, backend
        self.model_id, self.revision = args.model, pinned_revision(args.model)
        config = AutoConfig.from_pretrained(args.model, revision=self.revision)
        require_text_causal_config(config)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, revision=self.revision)
        gen = GenerationConfig.from_pretrained(args.model, revision=self.revision)
        eos = gen.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        if None in self.eos:
            raise ValueError('EOS_REQUIRED')
        info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=config.vocab_size,
                                                stop_token_ids=sorted(self.eos))
        self.vocabulary = args.output/'vocabulary.json'
        export_vocabulary(info, self.tokenizer, self.eos, self.vocabulary)
        started = time.monotonic()
        self.model = AutoModelForCausalLM.from_pretrained(args.model, revision=self.revision,
            **weight_loading_options(args.weight_precision), attn_implementation='sdpa',
            device_map={'': 'cuda:0'}).eval()
        if bool(getattr(self.model, 'is_loaded_in_4bit', False)) != (args.weight_precision == 'nf4'):
            raise RuntimeError('PRECISION_MISMATCH')
        self.session_type = resident.timed_session_class(backend)
        if args.stage == 'compare':
            from implementation.schemamason_telemetry import session_class
            self.session_type = session_class(self.session_type)
        self.artifacts, self.counter, self.reflections = {}, 0, 0
        import importlib.metadata as md
        write_immutable(args.output/'startup.json', dict(model=args.model, revision=self.revision,
            weight_precision=args.weight_precision, determinism=determinism, load_seconds=time.monotonic()-started,
            gpu=torch.cuda.get_device_name(0), context_tokens=config.max_position_embeddings,
            versions={p: md.version(p) for p in ('torch','transformers','xgrammar','llguidance','jsonschema')},
            template_sha256=hashlib.sha256(self.tokenizer.get_chat_template().encode()).hexdigest()))

    def seconds_remaining(self):
        seconds = self.args.generation_seconds
        if self.args.session_deadline is not None:
            seconds = min(seconds, self.args.session_deadline-time.time())
        if seconds <= 0:
            raise TimeoutError('ADMINISTRATIVE_SESSION_LIMIT')
        return seconds

    def __call__(self, candidate, task):
        from implementation.prompt_template_bundle import TemplateBundle
        bundle = TemplateBundle.from_candidate(candidate)
        self.seconds_remaining()
        self.counter += 1
        cell = self.args.output/'documents'/f'{self.counter:05d}'
        write_immutable(cell/'reservation.json', dict(task=task['id'], template=bundle.to_dict(),
            template_sha256=bundle.sha256, started_at=time.time(), retries=0))
        print(f'STAGE evaluation {self.counter} task={task["id"]} template={bundle.sha256[:12]}', flush=True)
        key = digest(task['schema'])
        if key not in self.artifacts:
            start = time.monotonic()
            try:
                artifact = resident.PreparedSchema.prepare(task['schema'], self.vocabulary,
                    self.tokenizer, self.model.config.vocab_size, mask_mode=2, measure_mass=True,
                    completion_policy=policy_values({'max_value_bytes': 4096}))
            except Exception as error:
                row = dict(resident.preparation_failure(error), id=task['id'], generation_ran=False,
                           error=str(error), retries=0)
                write_immutable(cell/'result.json', row)
                return dict(status=row['status'], semantic_pass=False, schema_valid=None,
                            feedback='Schema preparation failed: '+str(error), evidence=str(cell))
            self.artifacts[key] = artifact
            write_immutable(cell/'preparation.json', dict(seconds=time.monotonic()-start,
                            detail=artifact.timings, schema_sha256=key))
        # reference/upstream_record are not part of instruction(task); only input goes to model.
        row = resident.evaluate(task, 'ours', self.artifacts[key], None, self.model, self.tokenizer,
            self.backend, self.session_type, self.seconds_remaining(), self.args.seed,
            interface='semantic_questions', decoding='greedy', schema_context=self.args.schema_context,
            model_id=self.model_id, model_revision=self.revision, weight_precision=self.args.weight_precision,
            template_bundle=bundle, checkpoint=lambda snap: write_immutable(
                cell/'checkpoints'/f'{time.time_ns()}.json', snap))
        semantic = dict(passed=False, status='no_document')
        if row.get('output'):
            try:
                semantic = score(task, parse_json(row['output']))
            except (ValueError, TypeError) as error:
                semantic = dict(passed=False, status='invalid_json', detail=str(error))
        row['optimizer_semantic'] = semantic
        write_immutable(cell/'result.json', row)
        if (row.get('schema_valid') is False or
                'SCHEMA_VIOLATING_SEMANTIC_SUCCESS' in row.get('error', '') or
                (row['status'] == 'valid_completion' and row.get('schema_valid') is not True)):
            raise RuntimeError('SCHEMA_CONFORMANCE_REGRESSION: '+str(cell))
        # Diagnostic facts are reflection-only. They never enter the generation prompt.
        feedback = dict(status=row['status'], semantic={**semantic, 'issues': semantic.get('issues', [])[:8]},
                        error=row.get('error'))
        if getattr(self.args, 'reflection_feedback', 'scored_issues') == 'traces':
            from implementation.prompt_reflection_feedback import build_reflection_feedback, serialize_feedback
            feedback = build_reflection_feedback(task, row, raw_path=str(cell/'result.json'))
            feedback_text = serialize_feedback(feedback)
        else:
            feedback_text = json.dumps(feedback, default=str)
        print(f'RESULT {task["id"]} {row["status"]} semantic={semantic.get("passed")}', flush=True)
        return dict(status=row['status'], semantic_pass=semantic.get('passed'),
                    schema_valid=row.get('schema_valid'), feedback=feedback_text,
                    evidence=dict(raw_path=str(cell/'result.json'), task=task['id']))

    def reflect(self, messages):
        """Fresh KV; same local weights, no paid API and no reference in task generation."""
        self.reflections += 1
        session = self.session_type(self.model, self.tokenizer, self.model_id,
                                   generation_seconds=self.seconds_remaining(), instrument=True)
        session.config.update(resident.sampling_config('greedy'))
        messages = adapt_context(messages, self.model_id)
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, date_string='09 Nov 2026')
        allowance = 2048
        if len(ids)+allowance > session.context:
            raise ValueError('REFLECTION_CONTEXT_RESERVATION_EXCEEDED')
        path = self.args.output/'reflection'/f'{self.reflections:04d}.json'
        try:
            call = session.generate(ids, allowance, phase='final')
            text = self.tokenizer.decode([i for i in call['output_ids'] if i not in self.eos],
                                         skip_special_tokens=False)
            write_immutable(path, dict(messages=messages, call=call, text=text))
            if call['finish_reason'] != 'eos':
                raise RuntimeError('REFLECTION_INCOMPLETE')
            return text
        finally:
            session.cache = session.logits = None

    def close(self):
        for artifact in self.artifacts.values():
            artifact.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=['optimize','evaluate','compare','local-screen', 'local-revision'], required=True)
    p.add_argument('--schema-context', choices=['include','omit'], default='omit')
    p.add_argument('--model', default='Qwen/Qwen3-8B')
    p.add_argument('--weight-precision', choices=['bf16','nf4'], default='bf16')
    p.add_argument('--budget', type=int, default=12)
    p.add_argument('--reflection-minibatch-size', type=int, default=1)
    p.add_argument('--reflection-feedback', choices=['scored_issues','traces'], default='scored_issues')
    p.add_argument('--split', type=Path, default=Path('experiments/specs/prompt_optimization_tacc/split.json'))
    p.add_argument('--tasks', type=Path, default=Path('experiments/specs/targeted_semantic60/tasks.json'))
    p.add_argument('--template', type=Path)
    p.add_argument('--systems', nargs='+', choices=['ours','xgrammar_ordered','xgrammar_any_order','unconstrained','llguidance'],
                   default=['ours','xgrammar_ordered','xgrammar_any_order','unconstrained'])
    p.add_argument('--semantic-scoring', choices=['historical', 'revised60-facts-v1'],
                   default='historical', help='Semantic scoring policy for the comparison stage')
    p.add_argument('--ids', nargs='+')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--generation-seconds', type=float, default=300)
    p.add_argument('--session-deadline', type=float,
                   help='Optional administrative epoch deadline; omitted only for explicitly authorized uncapped sessions')
    p.add_argument('--source-revision', required=True)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--strict-determinism', action='store_true')
    p.add_argument('--repetitions', type=int, default=1)
    p.add_argument('--max-hole-tokens', type=int)
    p.add_argument('--hole-token-limits', type=Path, help='JSON mapping task IDs to JSON Pointer token caps, including EOS')
    p.add_argument('--context-headroom-tokens', type=int, default=0)
    a = p.parse_args()
    if a.stage in {'compare','local-screen'} and (not a.strict_determinism or a.repetitions != 1 or a.schema_context != 'omit'):
        p.error('Comparison requires strict determinism, one repetition, schema-context omit')
    if a.budget <= 0 or a.generation_seconds <= 0 or a.repetitions < 1:
        p.error('positive budget and generation seconds required')
    if a.max_hole_tokens is not None and (a.max_hole_tokens<1 or a.stage!='compare'):
        p.error('token policy requires positive --max-hole-tokens and compare stage')
    if a.context_headroom_tokens<0 or (a.context_headroom_tokens and a.max_hole_tokens is None):
        p.error('headroom requires token policy and a nonnegative value')
    if a.hole_token_limits is not None:
        if a.max_hole_tokens is None:p.error('per-hole limits require --max-hole-tokens')
        a.hole_token_limits=json.loads(a.hole_token_limits.read_text())
    tasks = selected_tasks(a.tasks)
    split = json.loads(a.split.read_text())
    if hashlib.sha256(a.tasks.read_bytes()).hexdigest() != split['task_manifest_sha256']:
        raise ValueError('TASK_MANIFEST_CHANGED')
    by_id = check_split(tasks, split)
    from implementation.prompt_template_bundle import load_template_bundle, default_template_bundle
    bundle = load_template_bundle(a.template) if a.template else default_template_bundle()
    if a.dry_run:
        print(json.dumps(dict(stage=a.stage, split=split, model=a.model, template=bundle.to_dict()))); return
    a.output.mkdir(parents=True, exist_ok=False)
    write_immutable(a.output/'manifest.json', dict(protocol='gepa-local-tacc-v1', model=a.model,
        revision=pinned_revision(a.model), weight_precision=a.weight_precision, stage=a.stage,
        source_revision=a.source_revision, split=split, seed=a.seed, schema_context=a.schema_context,
        reasoning=False, retries=0, mask_mode=2, generation_seconds=a.generation_seconds,
        strict_determinism=a.strict_determinism, repetitions=a.repetitions,
        max_hole_tokens=a.max_hole_tokens, context_headroom_tokens=a.context_headroom_tokens,
        hole_token_limits=a.hole_token_limits,
        session_deadline=a.session_deadline, metric_budget=a.budget,
        reflection_minibatch_size=a.reflection_minibatch_size, reflection_feedback=a.reflection_feedback,
        template=bundle.to_dict(),
        task_manifest_sha256=split['task_manifest_sha256']))
    evaluator = LocalEvaluator(a)
    try:
        if a.stage == 'optimize':
            from implementation.gepa_prompt_optimizer import optimize_templates
            optimize_templates(seed_candidate=dict(bundle.instructions, initial_instruction=bundle.initial_instruction),
                trainset=[by_id[i] for i in split['train']], valset=[by_id[i] for i in split['validation']],
                evaluator=evaluator, reflection=evaluator.reflect, run_dir=a.output/'optimizer',
                max_metric_calls=a.budget, seed=a.seed, forbidden_terms=forbidden_terms(tasks),
                reflection_minibatch_size=a.reflection_minibatch_size)
        elif a.stage == 'local-screen':
            from implementation.local_prompt_screen import screen
            screen(evaluator, tasks)
        elif a.stage == 'local-revision':
            from implementation.local_prompt_screen import revision
            revision(evaluator, tasks)
        elif a.stage == 'compare':
            from implementation.original60_deterministic_comparison import run
            run(evaluator, selected_tasks(a.tasks, a.ids), bundle)
        else:
            from implementation.deterministic_runtime import signature
            for task in selected_tasks(a.tasks, a.ids):
                signatures = []
                for repetition in range(a.repetitions):
                    result = evaluator(dict(bundle.instructions, initial_instruction=bundle.initial_instruction), task)
                    row = json.loads(Path(result['evidence']['raw_path']).read_text())
                    signatures.append(signature(row))
                check = dict(task=task['id'], repetitions=a.repetitions,
                             identical=all(s == signatures[0] for s in signatures),
                             completed=all(s['status'] == 'valid_completion' for s in signatures))
                write_immutable(a.output/'reproducibility'/f'{task["id"]}.json', check)
                if not check['identical']:
                    raise RuntimeError('REPRODUCIBILITY_MISMATCH: '+task['id'])
                if a.repetitions > 1 and not check['completed']:
                    raise RuntimeError('REPRODUCIBILITY_PILOT_INCOMPLETE: '+task['id'])
        write_immutable(a.output/'completed.json', dict(documents=evaluator.counter,
                                                       reflections=evaluator.reflections))
    finally:
        evaluator.close()


if __name__ == '__main__':
    main()
