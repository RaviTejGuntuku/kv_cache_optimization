"""Enumerate feature-screen profiles; no compiler/runtime performance claims."""
import itertools
import hashlib
import json
import math
import re
from re import _parser as rp, _constants as rc
from collections import Counter, defaultdict
from pathlib import Path

from .audit_conservative_conditionals import schemas, group_context, listed, bare, consequence
from .audit_cumulative_scope import nodes, ident, load, META, NUMERIC


def simple_consequence(s):
    s = bare(s)
    if isinstance(s, bool): return set()
    if not isinstance(s, dict) or set(s) - {'type', 'required', 'properties', 'not'}: return None
    if 'type' in s and s['type'] != 'object': return None
    affected = set(s.get('required', []))
    for k, v in s.get('properties', {}).items():
        if not local_value(v): return None
        affected.add(k)
    if 'not' in s:
        n = s['not']
        if not isinstance(n, dict) or set(n) != {'required'} or len(n['required']) != 1: return None
        affected.update(n['required'])
    return affected


def local_value(s):
    if isinstance(s, bool): return True
    s = bare(s)
    if not isinstance(s, dict): return False
    if set(s) - {'type', 'enum', 'const', 'properties', 'required', 'minLength', 'maxLength', *NUMERIC}: return False
    return all(local_value(v) for v in s.get('properties', {}).values())


def conditional_profile(root, optional=False, richer=False):
    records = []
    def visit(s, path='#', base='#', context=(set(), {})):
        if not isinstance(s, dict): return
        context = group_context(s, context)
        if 'if' in s:
            guard = bare(s['if']); bad = False; control = None; affected = set(); count = 0
            if not isinstance(guard, dict) or set(guard) - {'properties', 'required'} or len(guard.get('properties', {})) != 1:
                bad = True
            else:
                control, pred = next(iter(guard['properties'].items()))
                if not listed(pred) or set(guard.get('required', [])) - {control}: bad = True
                domain = bare(context[1].get(control, {}))
                if listed(domain): count = len(domain.get('enum', [domain.get('const')]))
                elif domain == {'type': 'boolean'}: count = 2
                else: bad = True
                if control not in context[0]:
                    count += 1
                    if not optional: bad = True
            for k in ['then', 'else']:
                targets = (simple_consequence if richer else consequence)(s.get(k, True))
                if targets is None: bad = True
                else: affected.update(targets)
            if control in affected: bad = True
            records.append({'path': path, 'base': base, 'controller': control, 'affected': sorted(affected), 'bad': bad, 'cases': count})
        from .audit_composition_patterns import children
        for k, name, sub in children(s):
            p = path + '/' + k + ('/' + name if name else '')
            same = k in {'allOf', 'anyOf', 'oneOf', 'if', 'then', 'else', 'not', 'dependentSchemas', 'dependencies'}
            visit(sub, p, base if same else p, context if same else (set(), {}))
    visit(root)
    for a, b in itertools.combinations(records, 2):
        if a['base'] == b['base'] and (set(a['affected']) & (set(b['affected']) | {b['controller']}) or set(b['affected']) & {a['controller']}):
            a['bad'] = b['bad'] = True
    return {'pass': not any(r['bad'] for r in records), 'max_cases': max([r['cases'] for r in records] or [0]), 'records': records}


def regex_profile(pattern):
    # A reproducible deliberately restrictive syntax proxy, not a DFA compiler.
    try:
        parsed = rp.parse(pattern, 0)
    except re.error: return 'extended'
    if re.search(r'\\[1-9]|\\k<|\(\?(?!:)', pattern): return 'extended'
    def walk(ts, simple):
        for op, arg in ts:
            if op in (rc.LITERAL, rc.NOT_LITERAL, rc.ANY, rc.IN, rc.AT, rc.CATEGORY): continue
            if op == rc.SUBPATTERN:
                if arg[1] or arg[2] or not walk(arg[3], simple): return False
            elif op == rc.BRANCH:
                if simple or not all(walk(b, simple) for b in arg[1]): return False
            elif op in (rc.MAX_REPEAT, rc.MIN_REPEAT):
                if simple and (len(arg[2]) != 1 or arg[2][0][0] not in (rc.LITERAL, rc.NOT_LITERAL, rc.ANY, rc.IN, rc.CATEGORY)): return False
                if not walk(arg[2], simple): return False
            else: return False
        return True
    return 'simple' if walk(parsed, True) else 'regular' if walk(parsed, False) else 'extended'


def disjoint_oneof(branches):
    # Sufficient tests only: explicit JSON types, then a required finite object tag.
    def types(b):
        if not isinstance(b, dict) or 'type' not in b: return set()
        ts = b['type'] if isinstance(b['type'], list) else [b['type']]
        return {x for t in ts for x in (['integer', 'fractional'] if t == 'number' else [t])}
    for a,b in itertools.combinations(branches,2):
        ta,tb = types(a),types(b)
        if ta and tb and not ta & tb: continue
        if ta != {'object'} or tb != {'object'}: return False
        okay = False
        for k in set(a.get('required', [])) & set(b.get('required', [])):
            av,bv = a.get('properties',{}).get(k,{}),b.get('properties',{}).get(k,{})
            if listed(av) and listed(bv):
                aa=av.get('enum',[av.get('const')]);bb=bv.get('enum',[bv.get('const')])
                # Python equality can overstate overlap (True == 1), which is safe
                # for this sufficient disjointness screen, not a false pass.
                if not any(x == y for x in aa for y in bb): okay=True;break
        if not okay:return False
    return True


def local_oneof(branches, root, required=(), object_context=False):
    def resolve(s, active=()):
        if not isinstance(s,dict) or '$ref' not in s:return s
        ref=s['$ref']
        if ref in active or not isinstance(ref,str) or not ref.startswith('#/'):return s
        if set(s)-META-{'$ref'}:return s
        try:
            t=root
            for part in ref[2:].split('/'):t=t[part.replace('~1','/').replace('~0','~')]
            return resolve(t,active+(ref,))
        except (KeyError,TypeError):return s
    bs=[resolve(b) for b in branches]
    enriched=[dict(b, required=sorted(set(b.get('required',[])) | set(required)),
                   **({'type':'object'} if object_context and 'type' not in b else {})) if isinstance(b,dict) else b for b in bs]
    if disjoint_oneof(enriched):return True
    if len(bs)<=1 or disjoint_oneof(bs):return True
    if all(isinstance(b,dict) and set(bare(b))=={'required'} and len(b['required'])==1 for b in bs):
        return True # Exact-one presence choice, not an arbitrary Boolean formula.
    if all(isinstance(b,dict) and ('enum' in b or 'const' in b) for b in bs):
        return True # Finite value domains: count membership, retaining exactly-one values.
    if not all(isinstance(b,dict) and not set(bare(b))-{'type','properties','required'} and len(b.get('properties',{}))==1 for b in bs):return False
    keys=[next(iter(b['properties'])) for b in bs]
    if len(set(keys))!=1 or any(set(b.get('required',[]))-{keys[0]} for b in bs):return False
    if any('type' in b and b['type']!='object' for b in bs):return False
    return disjoint_oneof([b['properties'][keys[0]] for b in bs])


def contextual_nodes(root):
    from .audit_composition_patterns import children
    def visit(s,path='#',context=(set(),{}),obj=False):
        if not isinstance(s,dict):return
        context=group_context(s,context);obj=obj or s.get('type')=='object'
        yield path,s,context[0],obj
        for k,name,sub in children(s):
            same=k in {'allOf','anyOf','oneOf','if','then','else','not','dependentSchemas','dependencies'}
            yield from visit(sub,path+'/'+k+('/'+name if name else ''),context if same else (set(),{}),obj if same else False)
    yield from visit(root)


def simple_dependencies(n):
    if set(n) & {'minProperties','maxProperties','if','not','oneOf','anyOf','allOf','unevaluatedProperties'}: return False
    for kw in ['dependentRequired','dependencies','dependentSchemas']:
        for trigger, d in n.get(kw, {}).items():
            if isinstance(d,list): continue
            if not isinstance(d,dict) or set(bare(d)) != {'required'}: return False
    return True


def static_closure(n):
    # Deliberately no refs, choices, patterns, or conditionals in this first screen.
    allowed = META | {'type','properties','required','additionalProperties','allOf','unevaluatedProperties','minProperties','maxProperties'}
    def plain(s):
        return isinstance(s,dict) and not set(s)-allowed and all(plain(c) for c in s.get('allOf',[]))
    return n.get('unevaluatedProperties') is False and plain(n)


def profile_status(r,p):
    blocked=bool(set(r['exclusions'])-{'outside_conservative_conditionals'}) or not r['conditionals'][p['conditional']]['pass']
    blocked |= any(c=='extended' or p['regex']=='simple' and c!='simple' for _,_,c in r['patterns'])
    blocked |= p['oneof']=='disjoint' and r['oneof_not_proven_disjoint']
    blocked |= p['oneof']=='local' and r['oneof_outside_local']
    blocked |= r['dependencies_present'] and (p['dependencies']=='ban' or not r['dependencies_simple'])
    blocked |= r['closure_present'] and (p['closure']=='ban' or not r['closure_static'])
    blocked |= r['negation_present'] and (p['negation']=='ban' or not r['negation_simple'])
    blocked |= p['tuples']=='ban_interactions' and r['tuple_interaction']
    unresolved=set(r['reviews'])
    if r['dependencies_simple']:
        unresolved -= {'unfinalized_dependencies','unfinalized_dependentSchemas','unfinalized_dependentRequired'}
    if r['closure_static']:unresolved -= {'unfinalized_unevaluatedProperties','unfinalized_unevaluatedItems'}
    if r['negation_simple']:unresolved.discard('general_negation_review')
    unresolved.discard('regex_dialect_review')
    return 'excluded' if blocked else 'review' if unresolved else 'candidate'


def main():
    assert regex_profile('^[A-Z]{2}-[0-9]{4}$') == 'simple'
    assert regex_profile('^(a|b)+$') in ('simple','regular')
    assert regex_profile(r'^([a-z]+)-\1$') == 'extended'
    assert disjoint_oneof([{'type':'string'},{'type':'integer'}])
    assert not disjoint_oneof([{'type':'number'},{'type':'integer'}])
    branches=[{'properties':{'kind':{'const':'a'}}},{'properties':{'kind':{'const':'b'}}}]
    assert not local_oneof(branches,{},(),True)
    assert local_oneof(branches,{},('kind',),True)
    toy={'type':'object','properties':{'flag':{'type':'boolean'}},'if':{'properties':{'flag':{'const':True}},'required':['flag']},'then':{'required':['x']}}
    assert not conditional_profile(toy)['pass']
    assert conditional_profile(toy,optional=True)['pass']
    old=load('cumulative_scope_audit.json'); rows=[]; formats=defaultdict(Counter)
    for meta, s in schemas():
        assert hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()==meta['schema_sha256']
        prior=old[ident(meta)]
        cp={k:conditional_profile(s, optional=k!='strict', richer=k=='local') for k in ['strict','optional','local']}
        patterns=[]; oneof_bad=False; oneof_local_bad=False; deps=[];closures=[]; negations=[]; tuple_interaction=False; fs=set()
        for path,n,required,obj in contextual_nodes(s):
            patterns += [(path,p,regex_profile(p)) for p in ([n['pattern']] if isinstance(n.get('pattern'),str) else [])+list(n.get('patternProperties',{}))]
            if 'oneOf' in n and not disjoint_oneof(n['oneOf']):oneof_bad=True
            if 'oneOf' in n and not local_oneof(n['oneOf'],s,required,obj):oneof_local_bad=True
            if any(k in n for k in ['dependencies','dependentSchemas','dependentRequired']): deps.append(simple_dependencies(n))
            if 'unevaluatedProperties' in n:closures.append(static_closure(n))
            if 'unevaluatedItems' in n:closures.append(False)
            if 'not' in n:
                v=bare(n['not']);negations.append(isinstance(v,bool) or v=={} or isinstance(v,dict) and
                  (set(v)=={'required'} and len(v['required'])==1 or set(v)<= {'enum','const','type'} and ('enum' in v or 'const' in v)))
            if ('prefixItems' in n or isinstance(n.get('items'),list)) and (n.get('uniqueItems') is True or 'contains' in n):tuple_interaction=True
            if isinstance(n.get('format'),str):fs.add(n['format'])
        for f in fs: formats[meta['benchmark']][f]+=1
        rows.append({k:meta[k] for k in ['benchmark','id','schema_sha256']} | {'prior_status':prior['status'],'exclusions':prior['exclusions'],'reviews':prior['reviews'],
           'conditionals':cp,'patterns':patterns,'oneof_not_proven_disjoint':oneof_bad,'oneof_outside_local':oneof_local_bad,
           'dependencies_present':bool(deps),'dependencies_simple':all(deps),
           'closure_present':bool(closures),'closure_static':all(closures),
           'negation_present':bool(negations),'negation_simple':all(negations),
           'tuple_interaction':tuple_interaction,'formats':sorted(fs)})
    # Existing exclusion levers: enumerate every subset, retaining all review flags.
    reasons=sorted({k for r in rows for k in r['exclusions']}); masks={k:0 for k in reasons}; reviewmask=0
    for i,r in enumerate(rows):
        for k in r['exclusions']:masks[k]|=1<<i
        if r['reviews']:reviewmask |=1<<i
    allmask=(1<<len(rows))-1; ablations=[]
    for bits in itertools.product([False,True], repeat=len(reasons)):
        active=[k for k,on in zip(reasons,bits) if on]; excluded=0
        for k in active:excluded |= masks[k]
        ablations.append({'active_restrictions':active,'excluded':excluded.bit_count(),'candidate':(allmask & ~excluded & ~reviewmask).bit_count(),'review':(reviewmask & ~excluded).bit_count()})
    # Proposed conservative profile grid. Held-fixed bans are never silently lifted.
    profiles=[]
    controls={'conditional':['strict','optional','local'],'regex':['simple','regular'],'oneof':['disjoint','local','existing'],
              'dependencies':['ban','simple'],'closure':['ban','static'],'negation':['ban','simple'],'tuples':['ban_interactions','existing']}
    names=list(controls)
    for values in itertools.product(*(controls[k] for k in names)):
        p=dict(zip(names,values)); by=defaultdict(Counter)
        for i,r in enumerate(rows):
            by[r['benchmark']][profile_status(r,p)]+=1
        totals=Counter()
        for counts in by.values():totals.update(counts)
        profiles.append({'policy':p,'total':dict(totals),'by_benchmark':dict(by)})
    out={'rows':rows,'restriction_ablations':ablations,'profiles':profiles,'formats':dict(formats)}
    Path('docs/scope_design_space_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print('rows',len(rows),'restriction combinations',len(ablations),'profile combinations',len(profiles))
    for mode in ['strict','optional','local']:
        print('conditional',mode,Counter(r['benchmark'] for r in rows if r['conditionals'][mode]['pass'] and 'outside_conservative_conditionals' in r['exclusions']))
    print('best candidate profiles',sorted([(p['total'].get('candidate',0),p['policy']) for p in profiles],key=lambda v:v[0],reverse=True)[:3])


if __name__=='__main__':main()
