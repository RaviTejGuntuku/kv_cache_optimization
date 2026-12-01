"""Read-only experiment evidence plus hash-bound human semantic review overlays."""
import base64
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import threading
import zlib

COHORT = Path('experiments/results/20261130_feature60_comparison')
V2_COHORT = Path('experiments/results/20261130_short_context60_v2')
TASKS = Path('experiments/specs/feature_coverage60_candidate/tasks.json')
_LOCK = threading.RLock()


def _read(path):
    return json.loads(Path(path).read_text())


def _root(cohort):
    if cohort == 'earlier':return COHORT.resolve()
    if cohort == 'v2':return V2_COHORT.resolve()
    raise ValueError('Unknown review cohort')


def _catalog(cohort='earlier'):
    root = _root(cohort)
    cells = {}
    source_reviews = {}
    if cohort == 'v2':
        overlay=root/'source_review.json'
        if overlay.exists():
            source_reviews={r['raw_result_sha256']:r for r in _read(overlay).get('decisions',[])}
        source_rows = [(row['model'], dict(row, source=str(root/row['raw_result']),
            schema=row.get('schema_valid'),semantic=row.get('saved_score',{}).get('passed')))
            for row in _read(root/'semantic_sweep.json')['rows']]
    else:
        source_rows = [(report['manifest']['model'],row)
            for report in _read(root/'report/summary.json') if report.get('phase')=='MAIN'
            for row in report['rows']]
    for model,row in source_rows:
        path = Path(row['source']).resolve()
        if not path.is_relative_to(root) or path.suffix != '.json':
            raise ValueError('Invalid recorded source path')
        identity = [model, row['id'], row['system'], row['condition'], row['repetition'], str(path.relative_to(root))]
        if cohort != 'earlier':identity.insert(0,cohort)
        cell_id = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        if cell_id in cells:raise ValueError('Duplicate review cell')
        cells[cell_id] = (path, dict(cell_id=cell_id,task_id=row['id'],model=model,
            system=row['system'],condition=row['condition'],repetition=row['repetition'],
            status=row['status'],schema_valid=row.get('schema'),semantic_pass=row.get('semantic'),
            historical_review=source_reviews.get(row.get('raw_sha256'),{}).get('decision',row.get('reviewed')),
            source_review=source_reviews.get(row.get('raw_sha256')),cohort=cohort,
            snapshot_sha256=row.get('raw_sha256') if cohort=='v2' else None))
    return cells


def export_reviews(cohort='earlier'):
    path = _root(cohort)/'review/user_decisions.json'
    with _LOCK:
        return _read(path) if path.exists() else dict(version=1,scope='human semantic review only',decisions={})


def index(cohort='earlier'):
    reviews = export_reviews(cohort)['decisions']
    cells=[]
    for cell_id,(path,cell) in _catalog(cohort).items():
        review=reviews.get(cell_id)
        if review:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if review.get('raw_result_sha256') != digest:
                review=None
        cells.append(dict(cell,review=review))
    metadata = dict(cohort=cohort,observed=len(cells),scheduled=960,pending=0,
        label='Earlier 60-task study · 11 Mistral context failures')
    if cohort=='v2':
        saved=_read(_root(cohort)/'semantic_sweep.json')
        metadata.update(label='V2 · independent questions · frozen partial snapshot',
            observed=saved['observed'],scheduled=saved['scheduled'],pending=saved['pending'])
    return dict(cells=cells,models=sorted({c['model'] for c in cells}),
        tasks=sorted({c['task_id'] for c in cells}),scope='Raw automatic scores unchanged; cohorts never pooled',**metadata)


def _cell(cell_id,cohort='earlier'):
    if not isinstance(cell_id,str) or len(cell_id)!=24:
        raise ValueError('Invalid cell identity')
    try:path,cell=_catalog(cohort)[cell_id]
    except KeyError:raise ValueError('Unknown cell identity') from None
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if cell.get('snapshot_sha256') and cell['snapshot_sha256']!=digest:
        raise ValueError('Frozen snapshot raw-result checksum mismatch')
    return path,cell,json.loads(raw),digest


@lru_cache(maxsize=4)
def _vocabulary(path):
    record=_read(path)
    return [v.encode() if isinstance(v,str) else bytes(v) for v in record['vocabulary']]


def _vocab_for(path,cohort='earlier'):
    for parent in path.parents:
        if not parent.is_relative_to(_root(cohort)):break
        candidate=parent/'vocabulary.json'
        if candidate.exists():return _vocabulary(str(candidate))
    return None


def _text(vocab,token):
    if vocab is None or not isinstance(token,int) or not 0<=token<len(vocab):return None
    return vocab[token].decode('utf-8',errors='replace')


def _steps(record):
    aggregate=(record.get('mask_metrics') or {}).get('per_step')
    if aggregate is not None:return aggregate
    return [step for call in record.get('calls',[]) for step in (call.get('mask_metrics') or {}).get('per_step',[])]


def _trace(path,record,cohort='earlier'):
    vocab=_vocab_for(path,cohort)
    steps=_steps(record)
    result=[]; sampled=0
    for call_index,call in enumerate(record.get('calls') or []):
        forced={span['output_offset']+i for span in call.get('forced_spans',[]) for i,_ in enumerate(span.get('token_ids',[]))}
        for position,token in enumerate(call.get('output_ids',[])):
            is_forced=position in forced
            step=steps[sampled] if not is_forced and sampled<len(steps) else None
            result.append(dict(index=len(result),call_index=call_index,output_offset=position,
                token_id=token,text=_text(vocab,token),kind='forced' if is_forced else 'sampled',
                mask_step=sampled if step else None,
                mask={k:v for k,v in step.items() if k!='mask_bits_zlib_base64'} if step else None))
            if not is_forced:sampled+=1
    return result


def detail(cell_id,cohort='earlier'):
    path,cell,record,digest=_cell(cell_id,cohort)
    tasks=TASKS if cohort=='earlier' else _root(cohort)/'provenance/experiments/specs/feature_coverage60_candidate/tasks.json'
    task=next((t for t in _read(tasks)['tasks'] if t['id']==cell['task_id']),{})
    review=export_reviews(cohort)['decisions'].get(cell_id)
    if review and review.get('raw_result_sha256')!=digest:review=None
    fields=('original_input','schema','output','partial_output','semantic_score','legacy_semantic_score',
            'calls','prompt','validation_errors','error','timing','preparation','generation')
    result=dict(cell,**{key:record.get(key) for key in fields},raw_result_sha256=digest,
        source=str(path),reference=task.get('reference'),reference_scope='Evaluation reference; not supplied as an answer to generation',
        review=review,token_trace=_trace(path,record,cohort))
    metrics=record.get('mask_metrics') or {}
    result['calls']=[{**call,'mask_metrics':{k:v for k,v in (call.get('mask_metrics') or {}).items() if k!='per_step'}} for call in record.get('calls',[])]
    result['mask_metrics']={k:v for k,v in metrics.items() if k!='per_step'}
    result['trace_availability']=dict(token_ids=any(c.get('output_ids') for c in record.get('calls',[])),
        full_masks=any(s.get('mask_bits_zlib_base64') for s in _steps(record)),
        note='Saved evidence only. Forced spans have no sampled logits/mask mass; missing masks are not reconstructed. Token shards may split UTF-8; use byte hex or the full saved output for exact text.')
    return result


def trace(cell_id,step,offset=0,limit=100,cohort='earlier'):
    if type(step)!=int or step<0 or type(offset)!=int or offset<0 or type(limit)!=int or not 1<=limit<=500:
        raise ValueError('Invalid trace pagination')
    path,cell,record,digest=_cell(cell_id,cohort)
    steps=_steps(record)
    if step>=len(steps):raise ValueError('Saved mask step unavailable')
    saved=steps[step];vocab=_vocab_for(path,cohort)
    result=dict(cell_id=cell_id,raw_result_sha256=digest,step=step,
        metrics={k:v for k,v in saved.items() if k!='mask_bits_zlib_base64'},
        token_text=_text(vocab,saved.get('token')),argmax_text=_text(vocab,saved.get('argmax_token')))
    encoded=saved.get('mask_bits_zlib_base64')
    if not encoded:
        return dict(result,available=False,reason='Full allowed-token mask was not recorded')
    if saved.get('mask_encoding')!='zlib-base64-packbits-little':raise ValueError('Unsupported saved mask encoding')
    packed=zlib.decompress(base64.b64decode(encoded,validate=True))
    if hashlib.sha256(packed).hexdigest()!=saved.get('mask_packed_sha256'):raise ValueError('Saved mask checksum mismatch')
    size=saved['mask_vocab_size']
    if len(packed)!=(size+7)//8:raise ValueError('Saved mask length mismatch')
    allowed=[i for i in range(size) if packed[i//8] & (1<<(i%8))]
    output=_trace(path,record,cohort)
    selected=next((r for r in output if r['mask_step']==step),None)
    prefix=None
    if vocab is not None and selected:
        prefix=b''.join(vocab[r['token_id']] for r in output[:selected['index']] if r['call_index']==selected['call_index'] and 0<=r['token_id']<len(vocab)).decode('utf-8',errors='replace')
    result.update(available=True,offset=offset,total_allowed=len(allowed),prefix=prefix,
        allowed_tokens=[dict(token_id=i,text=_text(vocab,i),bytes_hex=vocab[i].hex() if vocab is not None and i<len(vocab) else None) for i in allowed[offset:offset+limit]],
        next_offset=offset+limit if offset+limit<len(allowed) else None)
    return result


def save_review(payload):
    if not isinstance(payload,dict):raise ValueError('Expected review object')
    cohort=payload.get('cohort','earlier')
    cell_id=payload.get('cell_id');path,cell,record,digest=_cell(cell_id,cohort)
    if payload.get('raw_result_sha256')!=digest:raise ValueError('Raw-result hash changed; reload evidence before reviewing')
    decision=payload.get('decision');note=payload.get('note','')
    if decision not in ('pass','fail','needs_review','clear'):raise ValueError('Invalid semantic decision')
    if not isinstance(note,str) or len(note)>20000:raise ValueError('Invalid review note')
    with _LOCK:
        overlay=export_reviews(cohort)
        if decision=='clear':overlay['decisions'].pop(cell_id,None);review=None
        else:
            review=dict(cell_id=cell_id,raw_result_sha256=digest,task_id=cell['task_id'],model=cell['model'],
                system=cell['system'],condition=cell['condition'],repetition=cell['repetition'],decision=decision,
                note=note,reviewer='user',cohort=cohort,updated_at=datetime.now(timezone.utc).isoformat(),scope='semantic only')
            overlay['decisions'][cell_id]=review
        target=_root(cohort)/'review/user_decisions.json';target.parent.mkdir(parents=True,exist_ok=True)
        tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(overlay,indent=2));tmp.replace(target)
    return dict(cell_id=cell_id,review=review,saved=True)
