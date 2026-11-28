"""Proposed collection-domain eligibility, not feasibility or generation coverage.

Classify exact scalar domains and closed acyclic products. Missing references
remain dependency errors; unsupported interactions are never silently dropped.
"""
import json
from collections import Counter
from pathlib import Path
from .audit_conservative_conditionals import schemas
from .audit_cumulative_scope import META, NUMERIC, nodes
from .resolve_scope_reviews import resolve_graph

SCALARS={'string','number','integer','boolean','null'}
SCALAR_KEYS=META|NUMERIC|{'type','enum','const','pattern','minLength','maxLength','format','$schema'}
PRODUCT_KEYS=META|{'type','properties','required','additionalProperties','$schema'}


def item_domain(s, pool, active=()):
    if s is False:return 'empty'
    if not isinstance(s,dict):return 'unrestricted_domain'
    s={k:v for k,v in s.items() if k not in {'$defs','definitions'}}
    if '$ref' in s:
        if set(s)-META-{'$ref','$schema'}:return 'reference_with_assertion_siblings'
        ref=s['$ref'];name=ref.removeprefix('#/$defs/')
        if name not in pool:return 'missing_reference'
        if name in active:return 'recursive_unique_item'
        return item_domain(pool[name],pool,active+(name,))
    if 'enum' in s or 'const' in s:
        # Explicit candidates can be filtered against every sibling assertion AOT.
        return 'finite_enum'
    if 'anyOf' in s and not set(s)-META-{'anyOf','$schema'}:
        ds=[item_domain(x,pool,active) for x in s['anyOf']]
        return 'scalar_union' if all(d in {'scalar','scalar_union','empty'} for d in ds) else 'non_scalar_union'
    t=s.get('type')
    if isinstance(t,list) and not all(isinstance(v,str) for v in t):return 'legacy_or_invalid_type'
    if isinstance(t,dict):return 'legacy_or_invalid_type'
    ts=set(t) if isinstance(t,list) else {t}
    if ts and ts<=SCALARS and not set(s)-SCALAR_KEYS:return 'scalar'
    if t=='object':
        if s.get('additionalProperties') is not False:return 'open_object_unique_item'
        if set(s)-PRODUCT_KEYS:return 'coupled_object_unique_item'
        # Required undeclared keys make this product empty, not a new feature.
        if set(s.get('required',[]))-set(s.get('properties',{})):return 'empty'
        ds=[item_domain(x,pool,active) for x in s.get('properties',{}).values()]
        allowed={'scalar','scalar_union','finite_enum','closed_product','empty'}
        return 'closed_product' if all(d in allowed for d in ds) else 'non_product_field'
    return 'array_or_unclassified_domain'

SUPPORTED={'empty','finite_enum','scalar','scalar_union','closed_product'}


def main():
    rows=[];counts=Counter()
    for meta,s in schemas():
        sites=[(p,n) for p,n in nodes(s) if n.get('uniqueItems') is True]
        if not sites:continue
        try:graph=resolve_graph(s,meta['schema_sha256'])
        except Exception as e:
            rows.append({k:meta[k] for k in ('benchmark','id','schema_sha256')}|dict(eligible=False,sites=[],analysis_error=type(e).__name__+': '+str(e)))
            counts['source_or_resolution_error']+=1
            continue
        normalized={id(raw):graph['pool'][name] for name,(raw,_) in graph['raw'].items()}
        details=[]
        for path,n in sites:
            norm=normalized.get(id(n))
            domain=item_domain(norm.get('items',True),graph['pool']) if norm else 'unmapped_reference_context'
            # Tuple domains need cross-position matching, not homogeneous capacity.
            if 'prefixItems' in n or isinstance(n.get('items'),list):domain='heterogeneous_tuple_uniqueness'
            details.append(dict(path=path,domain=domain,eligible=domain in SUPPORTED,schema=n))
            counts[domain]+=1
        rows.append({k:meta[k] for k in ('benchmark','id','schema_sha256')}|dict(eligible=all(x['eligible'] for x in details),sites=details,reference_errors=graph['errors']))
    result=dict(note='Collection feature eligibility only; constraints, formats, finite budgets and other feature rules still apply.',site_counts=dict(counts),schema_counts=dict(Counter('eligible' if r['eligible'] else 'outside' for r in rows)),rows=rows)
    Path('docs/collection_support_resolution.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['site_counts']);print(result['schema_counts'])

if __name__=='__main__':main()
