"""Explain and refine prior unresolved rows using offline reference resolution.

This is a scope audit, not a witness/feasibility compiler. No remote refs fetched.
"""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012
from jsonschema.validators import SPECIFICATIONS

from .audit_composition_patterns import children, CHILD, MAPS
from .audit_conservative_conditionals import schemas
from .audit_cumulative_scope import ident, unique_shape, META, NUMERIC
from .audit_choice_interactions import audit as composition_audit
from .audit_scope_design_space import profile_status, disjoint_oneof

POLICY=dict(conditional='local',regex='regular',oneof='local',dependencies='simple',closure='static',negation='simple',tuples='ban_interactions')


def resolve_graph(root, digest):
    resource=Resource.from_contents(root, default_specification=DRAFT202012)
    uri=resource.id() or 'https://offline-schema-audit.invalid/'+digest+'.json'
    registry=SPECIFICATIONS.combine(Registry().with_resource(uri,resource)).crawl()
    resolver=registry.resolver(uri)
    pool={}; seen={}; edges=defaultdict(list); errors=[]; targets={}; raw={}
    def visit(s,resolver,path='#',entered=False):
        if isinstance(s,bool):return s
        if not isinstance(s,dict):return s
        sub=Resource.from_contents(s,default_specification=resource._specification)
        if not entered:resolver=resolver.in_subresource(sub)
        key=(id(s),resolver._base_uri)
        if key in seen:return {'$ref':'#/$defs/'+seen[key]}
        name='n'+str(len(seen));seen[key]=name;raw[name]=(s,path);out={};pool[name]=out; boolean_ref=None
        mapping={(k,n):v for k,n,v in children(s)}
        for k,v in s.items():
            if k in {'$id','id','$anchor','$dynamicAnchor'}:continue
            if k=='$ref':
                try:
                    found=resolver.lookup(v)
                    ref=visit(found.contents,found.resolver,path+' -> '+v,True)
                    if isinstance(ref,bool):boolean_ref=ref
                    else:
                        out['$ref']=ref['$ref']; dest=ref['$ref'].rsplit('/',1)[1]
                        targets[name]=dest;edges[name].append((dest,'same'))
                except Exception as e:
                    errors.append({'path':path,'ref':v,'base':resolver._base_uri,'error':type(e).__name__+': '+str(e)})
                    out['$ref']=v
                continue
            if isinstance(v,dict) and k in MAPS | {'dependencies'}:
                out[k]={}
                for n,c in v.items():
                    if (k,n) in mapping:
                        z=visit(c,resolver,path+'/'+k+'/'+str(n));out[k][n]=z
                        if isinstance(z,dict) and '$ref' in z:edges[name].append((z['$ref'].rsplit('/',1)[1],'declaration' if k in ('$defs','definitions') else 'child' if k in CHILD else 'same'))
                    else:out[k][n]=c
            elif isinstance(v,list) and any(a==k for a,b in mapping):
                out[k]=[]
                for i,c in enumerate(v):
                    z=visit(c,resolver,path+'/'+k+'/'+str(i)) if (k,str(i)) in mapping else c
                    out[k].append(z)
                    if isinstance(z,dict) and '$ref' in z:edges[name].append((z['$ref'].rsplit('/',1)[1],'child' if k in CHILD else 'same'))
            elif (k,'') in mapping:
                z=visit(v,resolver,path+'/'+k);out[k]=z
                if isinstance(z,dict) and '$ref' in z:edges[name].append((z['$ref'].rsplit('/',1)[1],'child' if k in CHILD else 'same'))
            else:out[k]=v
        if boolean_ref is not None:out['allOf']=[boolean_ref]+out.get('allOf',[])
        return {'$ref':'#/$defs/'+name}
    rootref=visit(root,resolver,entered=True)
    def cycles(same_only=False):
        visiting=set();done=set();hits=[]
        def dfs(n):
            if n in visiting:hits.append(n);return
            if n in done:return
            visiting.add(n)
            for dest,kind in edges[n]:
                if kind!='declaration' and (not same_only or kind=='same'):dfs(dest)
            visiting.remove(n);done.add(n)
        for n in pool:dfs(n)
        return sorted(set(hits))
    recursive=cycles();same_cycles=cycles(True)
    return {'normalized':rootref|{'$defs':pool},'errors':errors,'recursive':recursive,'same_instance_cycles':same_cycles,
            'node_count':len(pool),'pool':pool,'raw':raw,'targets':targets}


def composition_result(graph):
    if graph['errors']:return {'status':'review','reason':'missing_or_invalid_reference'}
    if graph['recursive']:
        return {'status':'review','reason':'same_instance_reference_cycle' if graph['same_instance_cycles'] else 'bounded_recursion_completion'}
    result=composition_audit(graph['normalized'])
    if 'shared_reference_context' in result['issues']:
        result=composition_audit(graph['normalized'],revisit_contexts=True)
    cleared=[];pending=[]
    def deref(x,seen=()):
        if isinstance(x,dict) and '$ref' in x and not set(x)-META-{'$ref','$schema'} and x['$ref'].startswith('#/$defs/n'):
            n=x['$ref'].rsplit('/',1)[1]
            if n in seen:return x
            return deref(graph['pool'][n],seen+(n,))
        return x
    def deterministic(x):
        x=deref(x)
        if not isinstance(x,dict):return True
        if any(k in x for k in ('if','not','dependentSchemas')):return False
        if any(len(x.get(k,[]))>1 for k in ('anyOf','oneOf')):return False
        return all(deterministic(c) for k,_,c in children(x) if k not in ('$defs','definitions'))
    for pair in result['reviews']:
        a,b=pair['first'],pair['second']; ab,bb=pair.get('first_base',[]),pair.get('second_base',[])
        proven=False
        if len(bb)>=len(ab) and bb[:len(ab)]==ab and b.startswith(a+'/'):
            kind=a.rsplit('/',1)[-1];names=re.findall(r'#\/\$defs\/(n\d+)',a)
            if names and kind in ('oneOf','anyOf'):
                owner=graph['pool'][names[-1]]
                branch_schemas=[]
                for v in owner.get(kind,[]):
                    branch=deref(v)
                    if isinstance(branch,dict):
                        branch=dict(branch)
                        if 'type' not in branch and owner.get('type')=='object':branch['type']='object'
                        branch['required']=sorted(set(branch.get('required',[]))|set(owner.get('required',[])))
                        if 'properties' in branch:branch['properties']={k:deref(x) for k,x in branch['properties'].items()}
                    branch_schemas.append(branch)
                # anyOf needs only its selected branch to hold. Other branches
                # impose no exclusions on descendant choices. oneOf does.
                proven=(kind=='anyOf' and len(bb)>len(ab)) or (bool(branch_schemas) and disjoint_oneof(branch_schemas))
        ak,bk=a.rsplit('/',1)[-1],b.rsplit('/',1)[-1]
        if b.startswith(a+'/') and ak==bk=='anyOf':
            # Nested unions preserve a shared plan; no exclusivity subtraction.
            proven=True
        if ak==bk=='allOf':
            names=[re.findall(r'#\/\$defs\/(n\d+)',p) for p in (a,b)]
            if all(names) and all(deterministic(graph['pool'][ns[-1]]) for ns in names):
                proven=True
        if ak=='allOf' and b.startswith(a+'/'):
            names=re.findall(r'#\/\$defs\/(n\d+)',a)
            branch_index=re.match(r'(\d+)',b[len(a)+1:])
            def local_conjunct(x):
                x=deref(x)
                if isinstance(x,bool):return True
                if not isinstance(x,dict):return False
                allowed=META|NUMERIC|{'type','enum','const','properties','required','pattern','minLength','maxLength','format','allOf','$schema'}
                return not set(x)-allowed and all(local_conjunct(v) for _,_,v in children(x))
            if names and branch_index:
                parts=graph['pool'][names[-1]].get('allOf',[])
                # One existing choice intersected with deterministic local
                # assertions is linear branch filtering, not a product of choices.
                proven=proven or all(local_conjunct(x) for i,x in enumerate(parts) if i!=int(branch_index[1]))
        (cleared if proven else pending).append(pair)
    # A map-value location does not by itself imply interaction. Keep real review
    # pairs and all other issues. IDs have been resolved, not blindly deleted.
    issues=set(result['issues'])-{'dynamic_property_scope'}
    status='reject' if result['conflicts'] else 'review' if pending or issues else 'pass'
    return {'status':status,'reason':'applicator_interaction' if status!='pass' else 'resolved',
            'operators':result['operators'],'conflicts':result['conflicts'],'reviews':pending,'cleared_independent_pairs':cleared,'issues':sorted(issues)}


def main():
    old=json.loads(Path('docs/scope_design_space_audit.json').read_text())['rows'];byid={ident(r):r for r in old}
    regex={r['pattern']:r for r in json.loads(Path('docs/regex_aot_measurements.json').read_text())['rows']}
    rows=[]
    for meta,s in schemas():
        r=byid[ident(meta)];st=profile_status(r,POLICY)
        badregex=[p for _,p,_ in r['patterns'] if regex.get(p,{}).get('status')!='compiled']
        if st!='review' and not (st=='candidate' and badregex):continue
        assert hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()==meta['schema_sha256']
        reasons=set(r['reviews'])-{'regex_dialect_review'}
        if r['dependencies_simple']:reasons-={'unfinalized_dependencies','unfinalized_dependentSchemas','unfinalized_dependentRequired'}
        if r['closure_static']:reasons-={'unfinalized_unevaluatedProperties','unfinalized_unevaluatedItems'}
        if r['negation_simple']:reasons.discard('general_negation_review')
        record={k:meta[k] for k in ('benchmark','id','schema_sha256')}
        record['prior_reasons']=sorted(reasons);record['regex_patterns']=sorted(set(badregex))
        try:
            graph=resolve_graph(s,meta['schema_sha256']);cr=composition_result(graph)
            record['reference_analysis']={k:graph[k] for k in ('errors','recursive','same_instance_cycles','node_count')}
            record['composition_analysis']=cr
            if 'composition_or_reference_review' in reasons:
                reasons.remove('composition_or_reference_review')
                if cr['status']!='pass':reasons.add(cr['reason'])
            # Follow pure static aliases for uniqueness shape; do not drop assertion siblings.
            def item_target(x,active=()):
                if isinstance(x,dict) and '$ref' in x and not set(x)-META-{'$ref','$schema'} and x['$ref'].startswith('#/$defs/n'):
                    n=x['$ref'].rsplit('/',1)[1]
                    if n in active:return x
                    z=graph['pool'][n]
                    if set(z)-{'$ref','title','description','$comment','default','examples','$schema'}:return z
                    return item_target({'$ref':z['$ref']},active+(n,)) if '$ref' in z else z
                return x
            shapes=[]
            for n,z in graph['pool'].items():
                if z.get('uniqueItems') is True:
                    item=item_target(z.get('items',True));category=unique_shape(item)
                    # Classifier needs original nested properties, not normalized aliases.
                    if isinstance(item,dict) and item.get('type')=='object':
                        original=next((raw for name,(raw,_) in graph['raw'].items() if graph['pool'][name] is item),None)
                        if original is not None:category=unique_shape(original)
                    shapes.append({'path':graph['raw'][n][1],'shape':category})
            record['unique_shapes']=shapes
            if 'review_unique_item_shape' in reasons and shapes and all(a['shape']=='candidate' for a in shapes):reasons.remove('review_unique_item_shape')
            if any(a['shape']=='general_object_uniqueness' for a in shapes):reasons.add('general_object_uniqueness')
        except Exception as e:
            record['analysis_error']=type(e).__name__+': '+str(e)
            if 'composition_or_reference_review' in reasons:reasons.remove('composition_or_reference_review')
            reasons.add('source_dialect_or_graph_error')
        if badregex:reasons.add('regex_adapter_or_construction')
        record['remaining_reasons']=sorted(reasons)
        record['status']='excluded' if 'general_object_uniqueness' in reasons or record.get('composition_analysis',{}).get('status')=='reject' else 'review' if reasons else 'candidate'
        rows.append(record)
        if len(rows)%100==0:print('reviewed',len(rows),flush=True)
    out={'rows':rows,'status':dict(Counter(r['status'] for r in rows)),
         'reasons':dict(Counter(k for r in rows for k in r['remaining_reasons']))}
    Path('docs/resolved_scope_reviews.json').write_text(json.dumps(out,indent=2)+'\n')
    updates={ident(r):r for r in rows}; by=defaultdict(Counter)
    for r in old:
        st=profile_status(r,POLICY)
        if st=='candidate' and any(regex.get(p,{}).get('status')!='compiled' for _,p,_ in r['patterns']):st='review'
        if ident(r) in updates:st=updates[ident(r)]['status']
        by[r['benchmark']][st]+=1
    total=Counter()
    for counts in by.values():total.update(counts)
    summary=dict(policy=POLICY,dfa_state_cap=None,total=dict(total),by_benchmark={k:dict(v) for k,v in by.items()},refinement=out['status'],remaining_reason_counts=out['reasons'])
    Path('docs/schema_review_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(out['status']);print(out['reasons'])


if __name__=='__main__':main()
