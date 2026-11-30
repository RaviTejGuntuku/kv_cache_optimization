"""Actual GEPA integration; injected local evaluator/reflection, no paid API.

Primary APIs: https://gepa.dev/api/core/GEPAAdapter/ and
https://gepa.dev/api/core/optimize/ (pinned gepa 0.1.4).
Reflection returns a JSON object mapping requested components to new strings.
Evaluator receives (candidate, task) and returns status, semantic_pass,
schema_valid, feedback, optional JSON evidence. References belong ONLY in the
injected evaluator/reflection; the resident evaluator must strip them at generation.
"""
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re

GEPA_VERSION='0.1.4'
COMPONENTS={'initial_instruction','category','value','optional_value','simple_list','scalar_map','group'}


def _digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def optimize_templates(seed_candidate, trainset, valset, *, evaluator, reflection,
                       run_dir, max_metric_calls=12, seed=0, candidate_validator=None,
                       forbidden_terms=(), max_reflection_calls=None, reflection_minibatch_size=1):
    """Optimize generic strings; new immutable directory per run, no resumes.

    Returns manifest with frozen candidate, score, ancestry, and actual call count.
    The budget stops search; it is never a schema-support or compilation cutoff.
    """
    import gepa
    from gepa.core.adapter import EvaluationBatch
    if importlib.metadata.version('gepa') != GEPA_VERSION:
        raise ValueError('GEPA_VERSION_MISMATCH')
    if type(reflection_minibatch_size) is not int or reflection_minibatch_size < 1:
        raise ValueError('POSITIVE_REFLECTION_MINIBATCH_SIZE_REQUIRED')
    if not trainset or not valset or max_metric_calls < len(valset):
        raise ValueError('NONEMPTY_PARTITIONS_AND_SEED_EVALUATION_BUDGET_REQUIRED')
    ids=[t['id'] for t in trainset+valset]
    if len(ids)!=len(set(ids)):
        raise ValueError('TRAIN_VALIDATION_IDS_MUST_BE_DISJOINT')
    forbidden=tuple(forbidden_terms)+tuple(ids)
    keys=set(seed_candidate)
    if not keys or not keys<=COMPONENTS:
        raise ValueError('UNKNOWN_TEMPLATE_COMPONENT')
    def validate(candidate):
        if not isinstance(candidate,dict) or set(candidate)!=keys:
            raise ValueError('TEMPLATE_COMPONENT_SET_CHANGED')
        if any(not isinstance(v,str) or len(v)>2048 for v in candidate.values()) or sum(map(len,candidate.values()))>8192:
            raise ValueError('TEMPLATE_TEXT_BUDGET_OR_TYPE')
        for text in candidate.values():
            if any(term and term.casefold() in text.casefold() for term in forbidden):
                raise ValueError('TASK_OR_ANSWER_CONTAMINATION')
            if any(s in text for s in ('```','{','}')) or re.search(r'\b(import|exec|eval)\s*\(',text):
                raise ValueError('CODE_OR_ANSWER_EXAMPLE_NOT_ALLOWED')
        if candidate_validator is not None:
            candidate_validator(candidate)
    from implementation.prompt_template_bundle import TemplateBundle, validate_candidate
    bundle_validator = candidate_validator or validate_candidate
    candidate_validator = bundle_validator
    validate(seed_candidate)
    destination=Path(run_dir);destination.mkdir(parents=True,exist_ok=False)
    def log(kind, **fields):
        with (destination/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(kind=kind,**fields),ensure_ascii=False)+'\n')
    state={'metric_calls':0,'reflection_calls':0}
    reflection_limit=max_reflection_calls if max_reflection_calls is not None else max_metric_calls
    class Adapter:
        propose_new_texts = None
        def evaluate(self,batch,candidate,capture_traces=False):
            validate(candidate)
            if state['metric_calls']+len(batch)>max_metric_calls:
                raise RuntimeError('OPTIMIZER_METRIC_BUDGET_OVERFLOW')
            outputs=[];scores=[];traces=[]
            for task in batch:
                state['metric_calls']+=1
                result=evaluator(deepcopy(candidate),deepcopy(task))
                log('evaluation',number=state['metric_calls'],candidate_sha256=_digest(candidate),
                    task_id=task['id'],result=result)
                if result['status'] in {'success','valid_completion'} and result.get('schema_valid') is not True:
                    raise RuntimeError('SCHEMA_INVALID_SUCCESS')
                if result.get('semantic_pass') is not None and type(result.get('semantic_pass')) is not bool:
                    raise ValueError('SEMANTIC_VERDICT_MUST_BE_BOOLEAN_OR_NONE')
                successful=result['status'] in {'success','valid_completion'} and result.get('schema_valid') is True
                scores.append(float(successful and result.get('semantic_pass') is True))
                outputs.append(result)
                traces.append(dict(task_id=task['id'],feedback=result['feedback'],
                    status=result['status'],semantic_pass=result.get('semantic_pass'),evidence=result.get('evidence')))
            return EvaluationBatch(outputs=outputs,scores=scores,trajectories=traces if capture_traces else None,
                                   num_metric_calls=len(batch))
        def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
            return {key:deepcopy(eval_batch.trajectories) for key in components_to_update}
    def propose(candidate, reflective_dataset, components_to_update):
        state['reflection_calls']+=1
        messages=[dict(role='system',content='Improve generic reusable extraction instructions only. Do not include task IDs, source facts, reference answers, examples, code, or conditional task-specific text. Return only a JSON object mapping exactly the requested component names to instruction strings. Preserve answer contracts and runtime constraints.'),
                  dict(role='user',content=json.dumps(dict(candidate=candidate,components_to_update=components_to_update,feedback=reflective_dataset),ensure_ascii=False))]
        raw=reflection(messages)
        try:
            def unique_pairs(pairs):
                result={}
                for key,value in pairs:
                    if key in result:
                        raise ValueError('DUPLICATE_PROPOSAL_COMPONENT')
                    result[key]=value
                return result
            updates=json.loads(raw,object_pairs_hook=unique_pairs)
            if not isinstance(updates,dict) or set(updates)!=set(components_to_update):
                raise ValueError('PROPOSAL_COMPONENT_SET_CHANGED')
            proposed={**candidate,**updates};validate(proposed)
        except Exception as error:
            log('rejected_candidate',parent_sha256=_digest(candidate),raw=raw,reason=str(error))
            return {key:candidate[key] for key in components_to_update}
        log('proposal',parent_sha256=_digest(candidate),candidate_sha256=_digest(proposed),candidate=proposed,
            components=components_to_update,reflection_messages=messages,reflection_output=raw)
        return updates
    # Reserve one parent minibatch, one proposal minibatch and full validation.
    # GEPA can stop earlier; the adapter additionally enforces actual evaluator calls.
    def stop(_):
        return state['metric_calls']+2*reflection_minibatch_size+len(valset)>max_metric_calls or state['reflection_calls']>=reflection_limit
    settings=dict(gepa_version=GEPA_VERSION,seed=seed,max_metric_calls=max_metric_calls,
                  max_reflection_calls=reflection_limit,reflection_minibatch_size=reflection_minibatch_size,train_ids=[t['id'] for t in trainset],
                  validation_ids=[t['id'] for t in valset],seed_candidate=seed_candidate,
                  measurement='injected evaluator; no claim of GPU measurement from this adapter alone',
                  contamination_screen='Structural and exact-term screening, not a proof of semantic genericness; callers must supply source-specific forbidden_terms and candidate_validator as needed.')
    (destination/'settings.json').write_text(json.dumps(settings,indent=2))
    try:
        result=gepa.optimize(seed_candidate=deepcopy(seed_candidate),trainset=trainset,valset=valset,
            adapter=Adapter(),custom_candidate_proposer=propose,max_metric_calls=max_metric_calls,
            reflection_minibatch_size=reflection_minibatch_size,skip_perfect_score=False,module_selector='round_robin',
            seed=seed,run_dir=str(destination/'gepa'),stop_callbacks=stop,raise_on_exception=True,
            cache_evaluation=False,use_merge=False,display_progress_bar=False)
        validate(result.best_candidate)
        frozen=dict(**settings,candidate=result.best_candidate,candidate_sha256=_digest(result.best_candidate),
                    best_idx=result.best_idx,validation_score=result.val_aggregate_scores[result.best_idx],
                    candidates=result.candidates,parents=result.parents,validation_scores=result.val_aggregate_scores,
                    **state)
        bundle=TemplateBundle.from_candidate(result.best_candidate)
        frozen['template_bundle_sha256']=bundle.sha256
        (destination/'template_bundle.json').write_text(json.dumps(bundle.to_dict(),indent=2))
        (destination/'frozen_candidate.json').write_text(json.dumps(frozen,indent=2))
        log('finished',**state,best_idx=result.best_idx)
        return frozen
    except Exception as error:
        log('failed',error_type=type(error).__name__,message=str(error),**state)
        raise
