"""Mac-only frozen, single-retry queue; original measurements remain immutable."""
import argparse
import json
from pathlib import Path
from benchmarking.grammar_headroom.journal import Journal, atomic_json, condition_id


def prepare(root, destination):
    if destination.exists():
        raise ValueError('Retry plan already frozen')
    records=[]
    for directory in sorted(root.glob('main_*/attempts')):
        records.extend(Journal(directory).records())
    retried={r.get('retry_of') for directory in root.glob('*/attempts') for r in Journal(directory).records()}
    groups={}
    for record in sorted(records,key=lambda r:r['finished_at']):
        if record['completion']!='time_limit' or record['attempt_id'] in retried:
            continue
        condition=dict(record['condition'])
        condition['case_seconds']*=2
        model=condition['model']
        key=(model['id'],model['revision'])
        groups.setdefault(key,[]).append((condition,record['attempt_id']))
    destination.parent.mkdir(parents=True,exist_ok=True)
    plan=[]
    queues=list(groups.values())
    for pairs in queues:
        # FULL controls first; all other settings retain original execution order.
        pairs.sort(key=lambda pair:pair[0]['policy']!='full_kv')
    # Two cases per model visit prevents one model monopolizing the retry reserve.
    for offset in range(0,max((len(q) for q in queues),default=0),2):
        for index, queue in enumerate(queues):
            pairs=queue[offset:offset+2]
            if not pairs:continue
            path=destination.parent/f'retry-model-{index}-{offset//2}.json'
            atomic_json(path,dict(model=pairs[0][0]['model'],phase='retry',
                conditions=[c for c,_ in pairs],
                retry_of_by_condition={condition_id(c):parent for c,parent in pairs}))
            plan.append(dict(name=f'retry_model_{index}_{offset//2}',manifest=str(path)))
    atomic_json(destination,dict(phase='retry',blocks=plan))
    return sum(len(pairs) for pairs in groups.values())


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--plan',type=Path,required=True);a=ap.parse_args()
    print('FROZEN_RETRY_CONDITIONS',prepare(a.root,a.plan))
