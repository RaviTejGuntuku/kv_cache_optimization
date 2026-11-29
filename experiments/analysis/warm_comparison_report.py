"""Report repeated request latency without treating failures as valid speedups."""
import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
from statistics import median
from implementation.schema_validation import validator_for


def summarize(raw,manifest):
    tasks={t['id']:t for t in manifest['tasks']}
    groups=defaultdict(list);seen=set()
    for row in raw['results']:
        identity=(row['id'],row['system'],row.get('repetition',0))
        if identity in seen:raise ValueError('Duplicate task/system/repetition')
        seen.add(identity)
        result=row['result']
        valid=result.get('status')=='success' and validator_for(tasks[row['id']]['schema']).is_valid(result['value'])
        copy=dict(row,independently_valid=valid)
        groups[identity[:2]].append(copy)
    output=[]
    for (task,system),rows in groups.items():
        rows.sort(key=lambda r:r.get('repetition',0))
        first=next((r for r in rows if r.get('repetition',0)==0),None)
        later=[r for r in rows if r.get('repetition',0)>0]
        output.append(dict(id=task,system=system,valid=sum(r['independently_valid'] for r in rows),
            attempts=len(rows),expected_repetitions=raw.get('repetitions',1),
            first_seconds=first['total_seconds'] if first else None,
            first_valid=first['independently_valid'] if first else None,
            repeat_median_seconds=median(r['total_seconds'] for r in later) if later else None,
            repeat_valid=sum(r['independently_valid'] for r in later),repeat_attempts=len(later),
            schema_hits=sum(r.get('schema_cache_after',{}).get('hits',0)-r.get('schema_cache_before',{}).get('hits',0) for r in rows),
            baseline_hits=sum(r.get('baseline_cache_after',{}).get('hits',0)-r.get('baseline_cache_before',{}).get('hits',0) for r in rows)))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw',type=Path);parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    raw=json.loads(args.raw.read_text(),parse_float=Decimal)
    manifest=json.loads(args.manifest.read_text(),parse_float=Decimal)
    rows=summarize(raw,manifest)
    lines=['# First versus repeated request latency','',
           'Raw source: '+str(args.raw),
           'Generation limits: '+str(raw.get('generation_limits',{})),
           f"Observed measurements: {len(raw['results'])}; configured repetitions per pair: {raw.get('repetitions',1)}. Only observed task/method pairs appear below; absent pairs are not successes.",
           'Cache modes: schema='+raw.get('schema_cache_mode','off')+', baseline='+raw.get('baseline_cache_mode','off')+', masks='+raw.get('mask_cache_mode','shared'),
           'Prompt context: '+raw.get('conformance_context','full')+'; baseline brevity: '+str(raw.get('baseline_brevity',False)),
           '', 'Every success was independently revalidated. Times include failures; consult valid counts before comparing speed. First means repetition zero, not necessarily a wholly cold machine/cache. Repeats are independent trials, not retries.', '',
           '| Task | Method | Valid / attempts | Attempts / expected | First seconds | First valid | Repeat median seconds | Repeat valid / attempts | Schema / baseline hits |',
           '|---|---|---:|---:|---:|---|---:|---:|---:|']
    fmt=lambda x:'—' if x is None else f'{x:.3f}'
    for r in rows:
        lines.append(f"| {r['id']} | {r['system']} | {r['valid']}/{r['attempts']} | {r['attempts']}/{r['expected_repetitions']} | {fmt(r['first_seconds'])} | {r['first_valid']} | {fmt(r['repeat_median_seconds'])} | {r['repeat_valid']}/{r['repeat_attempts']} | {r['schema_hits']}/{r['baseline_hits']} |")
    args.output.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
