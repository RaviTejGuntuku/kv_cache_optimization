"""Partition the original cached corpus without modifying any source schemas."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from .audit_conservative_conditionals import schemas
from .draft202012_scope import classify
from .audit_composition_patterns import children


def key(row):return row['benchmark'],row['id'],row['schema_sha256']


def keywords(schema):
    result=set()
    def visit(node):
        if not isinstance(node,dict):return
        result.update(node)
        for _,_,child in children(node):visit(child)
    visit(schema)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or (args.archive/'schemas.jsonl.gz').exists():
        parser.error('Refusing to overwrite an existing audit or archive')
    args.output.mkdir(parents=True)
    args.archive.mkdir(parents=True,exist_ok=True)
    profile_path=Path('docs/final_support_profile.json')
    profile=json.loads(profile_path.read_text())
    previous={key(row):row for row in profile['rows']}
    dialects=json.loads(Path('docs/schema_dialect_audit.json').read_text())
    syntax={key(row):row['status'] for row in dialects['rows']}
    by=defaultdict(Counter); transition=defaultdict(Counter); features=defaultdict(Counter); rows=[]; active=[]
    with gzip.open(args.archive/'schemas.jsonl.gz','wt',encoding='utf-8') as archived:
        for meta,schema in schemas(include_archived=True):
            encoded=json.dumps(schema,sort_keys=True).encode()
            assert hashlib.sha256(encoded).hexdigest()==meta['schema_sha256'],key(meta)
            scope=classify(schema)
            old=previous[key(meta)]
            row={**meta,**scope,'previous_screen_status':old['status'],
                 'previous_syntax_status':syntax[key(meta)]}
            rows.append(row); by[meta['benchmark']][scope['category']]+=1
            transition[old['status']]['retained' if scope['active'] else 'archived']+=1
            for feature in keywords(schema) & {'allOf','anyOf','oneOf','if','dependentRequired',
                    'dependentSchemas','dependencies','uniqueItems','contains','patternProperties',
                    'propertyNames','unevaluatedProperties','unevaluatedItems','$ref','$dynamicRef'}:
                features[feature]['retained' if scope['active'] else 'archived']+=1
            if scope['active']:active.append(old)
            else:
                archived.write(json.dumps(dict(metadata=row,schema=schema))+'\n')
    assert len(rows)==len(previous)==len(dialects['rows'])
    active_keys={key(row) for row in rows if row['active']}
    assert len(active_keys)==len(active)
    summary=dict(original_count=len(rows),active_count=len(active),archived_count=len(rows)-len(active),
        by_category=dict(Counter(r['category'] for r in rows)),
        by_benchmark={b:dict(c) for b,c in sorted(by.items())},
        previous_screen_transition={s:dict(c) for s,c in sorted(transition.items())},
        keyword_presence_transition={s:dict(c) for s,c in sorted(features.items())},
        active_unique_schema_hashes=len({r['schema_sha256'] for r in rows if r['active']}),
        active_metaschema_status=dict(Counter(r['previous_syntax_status'] for r in rows if r['active'])),
        original_profile_sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest(),
        archive_sha256=hashlib.sha256((args.archive/'schemas.jsonl.gz').read_bytes()).hexdigest(),
        note='Dialect scope only, not compiler acceptance, satisfiability, generation or model success. Missing declarations use the existing explicit application default 2020-12. No unversioned/custom dialect is inferred. Sources and original historical reports remain unchanged.')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (args.output/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (args.output/'active_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows if r['active']))
    (args.archive/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows if not r['active']))
    # A scoped view of the old screen, not a rerun or new compiler coverage claim.
    scoped={**profile,'rows':active,'total':dict(Counter(r['status'] for r in active)),
            'by_benchmark':{b:dict(Counter(r['status'] for r in active if r['benchmark']==b)) for b in sorted(by)},
            'note':'2020-12-only partition of the historical feature screen. Not measured compiler coverage.',
            'scope_audit':str(args.output/'summary.json')}
    for field in ['outside_reasons','certificate_requirements']:
        scoped[field]=dict(Counter(reason for row in active for reason in row.get(field,[])))
    Path('docs/draft202012_support_profile.json').write_text(json.dumps(scoped,indent=2)+'\n')
    # Read back the archived payloads and check the disjoint, lossless partition.
    with gzip.open(args.archive/'schemas.jsonl.gz','rt',encoding='utf-8') as source:
        restored=[json.loads(line) for line in source]
    archived_keys={key(r['metadata']) for r in restored}
    assert not active_keys & archived_keys
    assert active_keys | archived_keys==set(previous)
    for r in restored:
        assert hashlib.sha256(json.dumps(r['schema'],sort_keys=True).encode()).hexdigest()==r['metadata']['schema_sha256']
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
