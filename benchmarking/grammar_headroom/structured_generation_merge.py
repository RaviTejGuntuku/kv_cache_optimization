"""Merge disjoint worker records without changing outputs or scores."""
import argparse
import json
from pathlib import Path
import shutil


def merge(output, workers):
    manifests = [json.loads((w/'run_manifest.json').read_text()) for w in workers]
    first = manifests[0]
    if sorted(m['worker_index'] for m in manifests) != list(range(first['workers'])):
        raise ValueError('Missing or duplicated worker')
    agreement = ['experiment','phase','purpose','cohort_cells','platform','budgets','packages','code_hashes','workers']
    for m in manifests:
        if 'finished_at' not in m or any(m[k]!=first[k] for k in agreement):
            raise ValueError('Unfinished worker or incompatible measurement contracts')
        for key in ['normalization_version','representation_hashes','source_manifest_sha256','score_profile']:
            if m.get(key)!=first.get(key):
                raise ValueError('Workers used different input or scoring contracts: '+key)
        if first.get('cohort') == 'headroom44-single-pass-v1':
            for key in ['cohort','hardware','timing_contract']:
                if m.get(key) != first.get(key):
                    raise ValueError('Headroom44 hardware/timing mismatch: '+key)
    planned = [c for m in manifests for c in m['planned_cells']]
    ids = [c['attempt_id'] for c in planned]
    if len(set(ids))!=len(ids) or set(ids)!={c['attempt_id'] for c in first['cohort_cells']}:
        raise ValueError('Worker cells are not an exact disjoint cohort')
    for root, m in zip(workers, manifests):
        records = list((root/'raw').glob('*/final.json'))
        if {p.parent.name for p in records}!={c['attempt_id'] for c in m['planned_cells']}:
            raise ValueError('Worker records do not match planned cells')
    output.mkdir(parents=True, exist_ok=False)
    (output/'raw').mkdir()
    for root in workers:
        for path in (root/'raw').iterdir():
            shutil.copytree(path, output/'raw'/path.name)
    if (workers[0]/'input_snapshot.json').exists():
        shutil.copy2(workers[0]/'input_snapshot.json', output/'input_snapshot.json')
    combined = dict(first, planned_cells=first['cohort_cells'],
                    started_at=min(m['started_at'] for m in manifests),
                    finished_at=max(m['finished_at'] for m in manifests),
                    worker_manifests=manifests)
    combined.pop('worker_index')
    (output/'run_manifest.json').write_text(json.dumps(combined,indent=2)+'\n')
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('workers',type=Path,nargs='+')
    args = parser.parse_args()
    result = merge(args.output,args.workers)
    print(json.dumps(dict(merged=len(result['planned_cells']),output=str(args.output))))


if __name__=='__main__':
    main()
