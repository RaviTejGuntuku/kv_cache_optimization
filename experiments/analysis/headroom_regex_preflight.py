"""Check the frozen replay schemas against the scoring oracle's regex syntax.

Diagnostic only: never rewrite schemas, alter generation, or infer instance
validity from an oracle-profile incompatibility.
"""
import argparse
import json
from pathlib import Path
import subprocess

from implementation.draft202012_import import MAPS, SINGLES, LISTS


def patterns(schema, path='#'):
    if not isinstance(schema, dict):
        return
    if isinstance(schema.get('pattern'), str):
        yield dict(path=path+'/pattern', pattern=schema['pattern'])
    for key, child in schema.items():
        at=path+'/'+key
        if key in MAPS and isinstance(child, dict):
            for name, sub in child.items():
                pointer=at+'/'+name.replace('~', '~0').replace('/', '~1')
                if key=='patternProperties':
                    yield dict(path=pointer, pattern=name)
                yield from patterns(sub, pointer)
        elif key in SINGLES:
            if isinstance(child, list):
                for i, sub in enumerate(child):
                    yield from patterns(sub, at+'/'+str(i))
            else:
                yield from patterns(child, at)
        elif key in LISTS and isinstance(child, list):
            for i, sub in enumerate(child):
                yield from patterns(sub, at+'/'+str(i))


def check(tasks):
    entries=[dict(task_id=task['id'], **entry)
             for task in tasks for entry in patterns(task['schema'])]
    code='''
const fs = require('fs');
const entries = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify(entries.map(entry => {
    try { new RegExp(entry.pattern, 'uy'); return {...entry, status:'compatible'}; }
    catch (error) { return {...entry, status:'oracle_regex_incompatible', error:String(error)}; }
})));
'''
    result=subprocess.run(['node', '-e', code], input=json.dumps(entries),
                          text=True, capture_output=True, check=True, timeout=30)
    rows=json.loads(result.stdout)
    issues=[r for r in rows if r['status']!='compatible']
    return dict(profile='ECMAScript Unicode (uy), unchanged scoring profile',
                schema_count=len(tasks), pattern_count=len(rows),
                affected_schema_count=len({r['task_id'] for r in issues}), issues=issues)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('experiments/specs/headroom44_202012/tasks.json'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=check(json.loads(args.manifest.read_text())['tasks'])
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
