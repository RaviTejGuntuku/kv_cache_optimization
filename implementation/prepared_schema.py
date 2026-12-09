"""Reusable strict generation executable: resident handle or versioned data bundle.

Bundles are trusted compiler outputs, not an untrusted-code sandbox. Checksums
identify corruption/compatibility; they are not signatures authenticating a sender.
Only immutable preparation is persisted. Each generate() requires a fresh session.
"""
from copy import deepcopy
from functools import wraps
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import threading
import time

from implementation.aot_masks import PreparedMasks, prepare_strict
from implementation.completion_certificate import policy_values
from implementation.live_comparison import HoleMasks, BaselineMask
from implementation.run_semantic_tasks import RUNTIME, exact_json, parse_json
from implementation.sequential_run import prepare_strict_source

VERSION = 'prepared-schema-v1'


def bulk_artifact_io(function):
    """JSON tables are acyclic; avoid repeated cycle scans of millions of rows."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        enabled = gc.isenabled()
        gc.disable()
        try:
            return function(*args, **kwargs)
        finally:
            if enabled:
                gc.enable()
    return wrapped


def artifact_json(value):
    """Fast table serialization, retaining exact decimals in schema metadata."""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    except TypeError:
        # Most linked-table subtrees contain only integers and use the C encoder.
        # Only metadata subtrees containing Decimal need recursive exact handling.
        if isinstance(value, dict):
            return '{'+','.join(json.dumps(k, ensure_ascii=False)+':'+artifact_json(v)
                                for k,v in value.items())+'}'
        if isinstance(value, list):
            return '['+','.join(artifact_json(v) for v in value)+']'
        return exact_json(value)


def digest(value):
    return hashlib.sha256(artifact_json(value).encode()).hexdigest()


def compatibility(vocabulary, tokenizer, vocab_size):
    root = Path(__file__).parent
    dependencies = ['prepared_schema.py', 'aot_masks.py', 'completion_certificate.py',
                    'sequential_holes.py', 'mask_modes.py', 'model_prompt.py', 'token_completion.py',
                    'hole_prompt_templates.py', 'live_comparison.py', 'runtime_session.py',
                    'context_plan.py', 'context_admission.py', 'preserved_context_admission.py',
                    'semantic_question_generation.py', 'prepared_local_vocabulary.py']
    files = [root / name for name in dependencies if (root / name).exists()]
    files += [RUNTIME, RUNTIME.with_name('mask-server')]
    return dict(vocabulary_sha256=digest(parse_json(Path(vocabulary).read_text())),
                vocab_size=vocab_size, tokenizer_class=type(tokenizer).__module__+'.'+type(tokenizer).__qualname__,
                chat_template=getattr(tokenizer, 'chat_template', None),
                tokenizer_backend_sha256=(hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
                    if hasattr(tokenizer, 'backend_tokenizer') else None),
                special_tokens_map=getattr(tokenizer, 'special_tokens_map', {}),
                implementation={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                xgrammar_version=importlib.metadata.version('xgrammar'))


class PreparedSchema:
    """Serial reusable handle; callers cannot share mutable execution state.

    prepare/load own a mask server until close. generate starts a fresh C++ runtime
    and requires a fresh model session. Concurrent calls are rejected, not queued.
    """
    def __init__(self, prepared, masks, holes, identity, policy, mode, measure, timings):
        self._prepared, self._masks, self._holes = prepared, masks, holes
        self.identity, self.policy = identity, policy
        self.mask_mode, self.measure_mass = mode, measure
        self.timings = timings
        envelope_started = time.perf_counter()
        from implementation.preserved_context_admission import PreparedPromptEnvelope
        try:
            self._preserved_envelope = PreparedPromptEnvelope(masks.artifact,
                masks.manifest['semantic_index_capacity'], prepared['case']['schema'], holes.tokenizer)
        except ValueError:
            # Other generation modes support profiles/plans that preserve mode
            # cannot certify. Preserve mode still performs its original rejection.
            self._preserved_envelope = None
        self.timings['context_prepare_seconds'] = time.perf_counter()-envelope_started
        total_key = 'load_seconds' if timings['mode'] == 'disk' else 'prepare_seconds'
        self.timings[total_key] += self.timings['context_prepare_seconds']
        vocabulary_started = time.perf_counter()
        from implementation.prepared_local_vocabulary import PreparedLocalVocabulary
        self._local_vocabulary = PreparedLocalVocabulary(holes.vocabulary_bytes, holes.tokenizer)
        self.timings['local_vocabulary_prepare_seconds'] = time.perf_counter()-vocabulary_started
        self.timings[total_key] += self.timings['local_vocabulary_prepare_seconds']
        self._lock = threading.Lock()
        self._closed = False
        self._runtime_directory = tempfile.TemporaryDirectory(prefix='prepared-schema-')
        self._runtime_artifact = Path(self._runtime_directory.name) / 'plan.json'
        try:
            self._runtime_artifact.write_text(exact_json(masks.artifact))
        except BaseException:
            self._runtime_directory.cleanup()
            raise

    @classmethod
    def prepare(cls, schema, vocabulary, tokenizer, vocab_size, *, completion_policy=None,
                mask_mode=2, measure_mass=True, max_hole_tokens=None, context_headroom_tokens=0, hole_token_limits=None):
        started = time.perf_counter()
        token_policy=None
        if max_hole_tokens is not None:
            if mask_mode!=2:raise ValueError('TOKEN_COMPLETION_REQUIRES_FULL_MASK')
            from implementation.token_completion import derive_policy
            policy,token_policy=derive_policy(vocabulary,tokenizer,max_hole_tokens,completion_policy,context_headroom_tokens,hole_token_limits)
        else:
            if hole_token_limits:raise ValueError('HOLE_LIMITS_REQUIRE_TOKEN_POLICY')
            if context_headroom_tokens:raise ValueError('HEADROOM_REQUIRES_TOKEN_POLICY')
            policy=policy_values(completion_policy)
        identity = compatibility(vocabulary, tokenizer, vocab_size)
        prepared = prepare_strict_source(schema, '', completion_policy=policy)
        if prepared['compiled']['status'] != 'compiled' or prepared.get('preparation_error'):
            raise ValueError('SCHEMA_PREPARATION_FAILED: '+exact_json(prepared.get('preparation_error') or prepared['compiled']))
        holes = HoleMasks(vocabulary, tokenizer, vocab_size)
        try:
            masks = prepare_strict(prepared['compiled'], holes, policy=policy,
                                   mask_mode=mask_mode, measure_mass=measure_mass, token_policy=token_policy)
            return cls(prepared, masks, holes, identity, policy, mask_mode, measure_mass,
                       dict(compile_seconds=prepared['compile_seconds'],
                            mask_prepare_seconds=masks.manifest['prepare_seconds'],
                            prepare_seconds=time.perf_counter()-started, mode='cold'))
        except BaseException:
            holes.close()
            raise

    @property
    def artifact(self):
        return deepcopy(self._masks.artifact)

    @property
    def manifest(self):
        return deepcopy(self._masks.manifest)

    def _acquire(self):
        if self._closed:
            raise ValueError('PREPARED_SCHEMA_CLOSED')
        if not self._lock.acquire(blocking=False):
            raise ValueError('PREPARED_SCHEMA_BUSY')

    def generate(self, session, task, source='', *, task_id='prepared', reasoning=False,
                 reasoning_budget=None, observer=None):
        from implementation.sequential_holes import generate_sequential
        if self._masks.token_policy:raise ValueError('TOKEN_POLICY_REQUIRES_SEMANTIC_CONTEXT_ADMISSION')
        self._acquire()
        try:
            if getattr(session, 'calls', None) or getattr(session, 'ids', None) or getattr(session, 'cache', None) is not None:
                raise ValueError('FRESH_MODEL_SESSION_REQUIRED')
            if session.tokenizer is not self._holes.tokenizer:
                raise ValueError('PREPARED_TOKENIZER_MISMATCH')
            prepared = deepcopy(self._prepared)
            prepared['case'].update(task=task, source=source, id=task_id)
            result = generate_sequential(session, prepared, self._holes, final_budget=None,
                strict=True, completion_policy=self.policy, mask_mode=self.mask_mode,
                measure_mass=self.measure_mass, reasoning=reasoning,
                reasoning_budget=reasoning_budget, prepared_masks=self._masks,
                runtime_artifact=self._runtime_artifact, observer=observer)
            result['artifact_reuse'] = dict(mode='memory', loaded_from=self.timings['mode'], schema_sha256=digest(prepared['case']['schema']),
                                           preparation_repeated=False)
            return result
        finally:
            self._lock.release()

    def generate_stream(self, session, task, source='', *, task_id='prepared', max_sampled_tokens=None, observer=None, prompt_style='upstream', schema_context='include'):
        """Experimental byte frontier; token-table reuse is not yet implemented."""
        if self._masks.token_policy:raise ValueError('TOKEN_POLICY_REQUIRES_SEMANTIC_CONTEXT_ADMISSION')
        from implementation.stream_generation import generate_stream
        from implementation.json_stream import validate_prompt_style
        validate_prompt_style(prompt_style)
        self._acquire()
        try:
            if session.tokenizer is not self._holes.tokenizer:
                raise ValueError('PREPARED_TOKENIZER_MISMATCH')
            if self.mask_mode != 2:
                raise ValueError('STREAM_CURRENTLY_REQUIRES_FULL_MASK')
            case = deepcopy(self._prepared['case'])
            case.update(task=task, source=source, id=task_id)
            result = generate_stream(session, self._runtime_artifact, case,
                self._holes.vocabulary_bytes, measure_mass=self.measure_mass,
                max_sampled_tokens=max_sampled_tokens, observer=observer, prompt_style=prompt_style, schema_context=schema_context)
            result['artifact_reuse'] = dict(schema_plan_reused=True,
                native_mask_registry_reused=False, frontier_preparation_repeated=True,
                loaded_from=self.timings['mode'], schema_sha256=digest(case['schema']))
            return result
        finally:
            self._lock.release()

    def preflight_context(self, task, source='', *, context_limit, mode='sequential', model_id='', schema_context='omit', template_bundle=None):
        """Certify a concrete task before generation; no model/session is needed."""
        if self._masks.token_policy and mode != 'preserve':
            raise ValueError('TOKEN_POLICY_REQUIRES_PRESERVED_CONTEXT_ADMISSION')
        from implementation.context_admission import ContextAdmission
        self._acquire()
        try:
            if self.mask_mode != 2:
                raise ValueError('STATIC_CONTEXT_REQUIRES_COMPLETION_MASK')
            case = deepcopy(self._prepared['case'])
            case.update(task=task, source=source)
            if mode == 'preserve':
                from implementation.preserved_context_admission import PreservedPromptAdmission
                return PreservedPromptAdmission(self._masks.artifact, self._masks.manifest['semantic_index_capacity'],
                    case, self._holes.tokenizer, context_limit, model_id=model_id,
                    schema_context=schema_context, template_bundle=template_bundle, _envelope=self._preserved_envelope).certificate
            return ContextAdmission(self._masks.artifact, self._masks.manifest['semantic_index_capacity'],
                case, self._holes.tokenizer, context_limit, mode=mode, model_id=model_id,
                schema_context=schema_context).certificate
        finally:
            self._lock.release()

    def generate_semantic(self, session, task, source='', *, task_id='prepared', observer=None, schema_context=None, template_bundle=None,
                          context_mode=None):
        """Experimental semantic questions; one answer per local decision, no retry."""
        from implementation.semantic_question_generation import generate_semantic_questions
        if self._masks.token_policy:
            context_mode=context_mode or 'preserve'
            if context_mode!='preserve':raise ValueError('TOKEN_POLICY_REQUIRES_PRESERVED_CONTEXT_ADMISSION')
            if template_bundle is None:
                from implementation.prompt_template_bundle import default_template_bundle
                template_bundle=default_template_bundle()
        if schema_context is None:
            schema_context = 'omit'
            if template_bundle is None and context_mode is None:
                from implementation.prompt_template_bundle import default_template_bundle
                template_bundle = default_template_bundle()
        self._acquire()
        try:
            if session.tokenizer is not self._holes.tokenizer:
                raise ValueError('PREPARED_TOKENIZER_MISMATCH')
            if self.mask_mode != 2:
                raise ValueError('SEMANTIC_QUESTIONS_CURRENTLY_REQUIRE_LOCAL_FULL_MASK')
            prepared = deepcopy(self._prepared)
            prepared['case'].update(task=task, source=source, id=task_id)
            result = generate_semantic_questions(session, prepared, self._holes, self._masks,
                self._runtime_artifact, measure_mass=self.measure_mass, observer=observer, schema_context=schema_context, template_bundle=template_bundle,
                context_mode=context_mode, _preserved_envelope=self._preserved_envelope,
                _local_vocabulary=self._local_vocabulary)
            result['artifact_reuse'] = dict(schema_plan_reused=True, scalar_tables_reused=True,
                local_constructor_token_tables_reused=False, loaded_from=self.timings['mode'],
                schema_sha256=digest(prepared['case']['schema']))
            return result
        finally:
            self._lock.release()

    @bulk_artifact_io
    def save(self, destination):
        self._acquire()
        try:
            response = self._holes.client.command(op='export_registry', id='bundle')
            if response.get('status') != 'exported':
                raise ValueError('ARTIFACT_EXPORT_FAILED: '+str(response))
            syntax = {key: mask.compiled.serialize_json() for key, mask in self._masks.syntax.items()}
            prepared = deepcopy(self._prepared)
            prepared['case'].update(task='', source='', id='prepared')
            payload = dict(version=VERSION, compatibility=self.identity, policy=self.policy,
                           mask_mode=self.mask_mode, measure_mass=self.measure_mass, prepared=prepared,
                           artifact=self._masks.artifact, manifest=self._masks.manifest,
                           registry=self._masks.registry, specs=self._masks.specs,
                           max_value_bytes=self._masks.max_value_bytes, syntax=syntax,
                           native=response['registry'])
            envelope = dict(payload=payload, sha256=digest(payload))
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Atomic, no-clobber publication; never leave a partially valid bundle.
            fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix='.prepared-')
            try:
                with os.fdopen(fd, 'w') as stream:
                    stream.write(artifact_json(envelope)); stream.flush(); os.fsync(stream.fileno())
                os.link(temporary, destination)
            finally:
                os.unlink(temporary)
            return dict(path=str(destination), bytes=destination.stat().st_size, sha256=envelope['sha256'])
        finally:
            self._lock.release()

    @classmethod
    @bulk_artifact_io
    def load(cls, path, vocabulary, tokenizer, vocab_size, *, schema=None, completion_policy=None,
             mask_mode=None, measure_mass=None):
        started = time.perf_counter()
        try:
            envelope = parse_json(Path(path).read_text())
            payload = envelope['payload']
            if digest(payload) != envelope['sha256']:
                raise ValueError('ARTIFACT_CHECKSUM_MISMATCH')
            if payload['version'] != VERSION:
                raise ValueError('ARTIFACT_VERSION_MISMATCH')
            identity = compatibility(vocabulary, tokenizer, vocab_size)
            if payload['compatibility'] != identity:
                raise ValueError('ARTIFACT_COMPATIBILITY_MISMATCH')
            if schema is not None and digest(schema) != digest(payload['prepared']['case']['schema']):
                raise ValueError('ARTIFACT_SCHEMA_MISMATCH')
            if completion_policy is not None and policy_values(completion_policy) != payload['policy']:
                raise ValueError('ARTIFACT_POLICY_MISMATCH')
            if mask_mode is not None and mask_mode != payload['mask_mode']:
                raise ValueError('ARTIFACT_MASK_MODE_MISMATCH')
            if measure_mass is not None and measure_mass != payload['measure_mass']:
                raise ValueError('ARTIFACT_MEASUREMENT_MISMATCH')
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError('INVALID_PREPARED_ARTIFACT') from error
        holes = HoleMasks(vocabulary, tokenizer, vocab_size)
        try:
            response = holes.client.command(op='import_registry', id='bundle', registry=payload['native'])
            if response.get('status') != 'imported':
                raise ValueError('ARTIFACT_IMPORT_FAILED: '+str(response))
            masks = PreparedMasks.__new__(PreparedMasks)
            masks.artifact = payload['artifact']
            masks.client, masks.tokenizer, masks.vocab_size = holes.client, tokenizer, vocab_size
            masks.registry, masks.specs = payload['registry'], payload['specs']
            masks.manifest = payload['manifest']
            masks.token_policy = masks.artifact.get('completion_token_policy')
            masks.prepare_semantic_codecs()
            masks.max_value_bytes = payload['max_value_bytes']
            masks.serial, masks.sealed, masks.prepare_seconds = 0, True, 0.0
            masks.syntax = {}
            if payload['syntax']:
                import xgrammar as xgr
                info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size,
                                                         stop_token_ids=[tokenizer.eos_token_id])
                for key, serialized in payload['syntax'].items():
                    mask = BaselineMask.__new__(BaselineMask)
                    mask.engine, mask.warnings, mask.consumed = 'xgrammar_any_order', [], 0
                    mask.compiled = xgr.CompiledGrammar.deserialize_json(serialized, info)
                    mask.matcher = xgr.GrammarMatcher(mask.compiled)
                    mask.bits = xgr.allocate_token_bitmask(1, vocab_size)
                    masks.syntax[key] = mask
            return cls(payload['prepared'], masks, holes, identity, payload['policy'],
                       payload['mask_mode'], payload['measure_mass'],
                       dict(mode='disk', load_seconds=time.perf_counter()-started,
                            compile_seconds=0.0, mask_prepare_seconds=0.0))
        except BaseException:
            holes.close()
            raise

    def close(self):
        if self._closed:
            return
        self._acquire()
        try:
            self._holes.close()
            self._runtime_directory.cleanup()
            self._closed = True
        finally:
            self._lock.release()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def main():
    import argparse
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'run'))
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--vocabulary', type=Path, required=True, help='Exact exported model vocabulary, including EOS')
    p.add_argument('--vocab-size', type=int, required=True, help='Model logits vocabulary size')
    p.add_argument('--artifact', type=Path, required=True)
    p.add_argument('--schema', type=Path, help='Required for prepare; optional compatibility assertion for run')
    p.add_argument('--policy', type=Path, help='JSON completion policy')
    p.add_argument('--mask-mode', type=int, choices=(0,1,2), default=2)
    p.add_argument('--no-mask-mass', action='store_true')
    p.add_argument('--task')
    p.add_argument('--source', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--request-seconds', type=float, default=300)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.action == 'prepare' and args.schema is None:
        p.error('prepare requires --schema')
    if args.action == 'run' and (args.task is None or args.output is None):
        p.error('run requires --task and --output')
    if args.request_seconds <= 0:
        p.error('--request-seconds must be positive')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    schema = parse_json(args.schema.read_text()) if args.schema else None
    policy = parse_json(args.policy.read_text()) if args.policy else None
    if args.action == 'prepare':
        with PreparedSchema.prepare(schema, args.vocabulary, tokenizer, args.vocab_size,
                completion_policy=policy, mask_mode=args.mask_mode, measure_mass=not args.no_mask_mass) as handle:
            print(exact_json(dict(bundle=handle.save(args.artifact), timings=handle.timings)))
        return
    # Reserve output before expensive work. This command never silently retries.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        output.write(exact_json(dict(status='started', artifact=str(args.artifact)))+'\n');output.flush()
        import torch
        from transformers import AutoModelForCausalLM
        from benchmarking.grammar_headroom import structured_generation_session as backend
        from implementation.unlimited_session import unlimited_session_class
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Requires exactly one already-authorized visible CUDA GPU')
        with PreparedSchema.load(args.artifact, args.vocabulary, tokenizer, args.vocab_size,
                schema=schema, completion_policy=policy, mask_mode=args.mask_mode,
                measure_mass=not args.no_mask_mass) as handle:
            model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
                dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'':'cuda:0'}).eval()
            if model.config.vocab_size != args.vocab_size:
                raise ValueError('MODEL_VOCABULARY_SIZE_MISMATCH')
            backend.seed_phase(args.seed)
            session = unlimited_session_class(backend)(model, tokenizer, args.model,
                        time.monotonic()+args.request_seconds, instrument=True)
            session.config.update(do_sample=True, temperature=.6, top_p=.95, top_k=20, min_p=None)
            result = handle.generate(session, args.task, args.source.read_text() if args.source else '')
            record = dict(result=result, preparation=handle.timings, calls=session.calls,
                          work=session.counters, reasoning=False, retries=0, seed=args.seed)
            output.seek(0);output.truncate();output.write(exact_json(record)+'\n')


if __name__ == '__main__':
    main()
