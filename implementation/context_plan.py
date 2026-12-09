"""Conservative semantic-question execution costs, without prompt tokenization.

Bounds describe all permitted executions, not existence of one fitting execution.
The callback charges one complete hole interaction (prompt, answer and framing).
"""
from dataclasses import dataclass
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class Hole:
    kind: str
    op: str
    node: Mapping[str, Any]
    path: str
    path_max_bytes: int
    answer_tokens: int
    role: str = ''
    options: tuple = ()
    option_count: int = 0
    path_is_static: bool = False
    static_paths: tuple = ()


@dataclass(frozen=True)
class Sequence:
    children: tuple


@dataclass(frozen=True)
class Alternative:
    children: tuple


@dataclass(frozen=True)
class Repeat:
    maximum: int
    child: Any


@dataclass(frozen=True)
class Cost:
    max_tokens: int
    max_holes: int
    peak_tokens: int


def fold_cost(plan, cost: Callable[[Hole], int]) -> Cost:
    """Max cumulative cost and independent-hole peak; never sums alternatives.

    Callback cost must be monotone in path_max_bytes; path is a diagnostic
    exemplar, not a tokenizable representation of every incoming path.
    """
    memo = {}
    def visit(p):
        if id(p) in memo:return memo[id(p)]
        if isinstance(p, Hole):
            n = cost(p)
            if type(n) is not int or n < 0:raise ValueError('INVALID_HOLE_COST')
            result = Cost(n, 1, n)
        elif isinstance(p, Repeat):
            if type(p.maximum) is not int or p.maximum < 0:raise ValueError('INVALID_REPEAT_BOUND')
            c = visit(p.child) if p.maximum else Cost(0,0,0)
            result = Cost(c.max_tokens*p.maximum,c.max_holes*p.maximum,c.peak_tokens)
        elif isinstance(p, (Sequence, Alternative)):
            children = [visit(c) for c in p.children]
            combine = sum if isinstance(p, Sequence) else lambda xs:max(xs,default=0)
            result = Cost(combine(c.max_tokens for c in children),
                          combine(c.max_holes for c in children),
                          max((c.peak_tokens for c in children),default=0))
        else:raise ValueError('UNKNOWN_CONTEXT_COST_OPERATOR')
        memo[id(p)] = result
        return result
    return visit(plan)


def lower_context_plan(artifact, semantic_index_capacity):
    """Lower the completion-certified artifact, mirroring native semantic grouping.

    `path` uses '*' for bounded dynamic segments; path_max_bytes bounds its actual
    JSON Pointer UTF-8 bytes. Node metadata is retained for renderer-side bounds.
    Independent object constraints can make these safe bounds conservative.
    """
    if type(semantic_index_capacity) is not int or semantic_index_capacity < 0:
        raise ValueError('INVALID_SEMANTIC_INDEX_CAPACITY')
    index_tokens = len(str(max(0,semantic_index_capacity-1)))+1
    procedures = artifact.get('procedures', [])
    empty = Sequence(())
    memo, active = {}, set()
    coordinates = {}
    ambiguous_paths = set()
    static_paths = {}
    def bound(node, key):
        value = node.get(key)
        if type(value) is not int or value < 0:raise ValueError('MISSING_CONTEXT_BOUND: '+key)
        return value
    def scalar(p, reference=False, seen=()):
        op=p.get('op')
        if op=='call' and reference:
            i=p['procedure']
            if i in seen:raise ValueError('RECURSIVE_CONTEXT_PROCEDURE')
            return scalar(procedures[i],True,seen+(i,))
        if op in {'string','string_dfa','number','number_dfa','integer'}:return True
        if op=='canonical_dfa':return p.get('shape','') not in {'object','array','json'}
        if op=='finite':return all(not isinstance(v,(list,dict)) for v in p['values'])
        if op=='literal_choices':
            from implementation.run_semantic_tasks import parse_json
            return all(not isinstance(parse_json(v),(list,dict)) for v in p['wires'])
        if op=='union':return all(scalar(b['plan'],reference,seen) for b in p['branches'])
        return False
    def simple_list(p):
        op=p['op']
        if op=='array':return p['item'] is None or scalar(p['item'])
        if op=='tuple':return all(scalar(x) for x in p['prefix']) and (p['tail'] is None or scalar(p['tail']))
        if op in {'unique_array','matching_array'}:return all(not isinstance(v,(list,dict)) for v in p['values'])
        if op=='distinct_array':return scalar(p['item'])
        if op=='partitioned_array':return all(p[k] is None or scalar(p[k]) for k in ('matching_item','other_item'))
        if op=='distinct_matching_array':return all(p[k] is None or scalar(p[k]['item']) for k in ('matching_domain','other_domain'))
        return False
    def simple_map(p):
        return (p['op']=='object' and not p['slots'] and p['open'] and scalar(p['additional_value'],True) or
                p['op']=='dictionary' and all(scalar(d['value'],True) for d in p['domains']))
    def pointer(s):return str(s).replace('~','~0').replace('/','~1')
    def child_path(path,size,key):
        segment=pointer(key)
        return path+'/'+segment,size+1+len(segment.encode())
    def dynamic_path(path,size,maximum_bytes):return path+'/*',size+1+maximum_bytes
    def hole(p,path,size,kind='VALUE',role='',tokens=None):
        return Hole(kind,p['op'],p,path,size,bound(p,'completion_max_bytes')+1 if tokens is None else tokens,role,
                    path_is_static=id(p) not in ambiguous_paths and '*' not in path,
                    static_paths=tuple(sorted(static_paths.get(id(p)) or ())))
    def choice(p,path,size,n,role=''):
        if n<=1:return empty
        if n>semantic_index_capacity:raise ValueError('SEMANTIC_INDEX_CAPACITY_TOO_SMALL')
        if role=='presence':options=('omit','include')
        elif role=='additional_field_presence':options=('finish object','add field')
        elif role=='contains_count':options=()  # Symbolic range 0..max_items in node.
        elif role=='contains_partition':options=({'matches_contains':False},{'matches_contains':True})
        elif role=='additional_key_domain':options=tuple({k:d[k] for k in ('pattern','key_schema_json') if k in d} for d in p['domains'])
        elif p['op'] in {'union','dispatch'}:
            from implementation.run_semantic_tasks import parse_json
            options=tuple(parse_json(b['option']['serialized_json'])
                if p['op']=='dispatch' and isinstance(b['option'],dict) and 'serialized_json' in b['option']
                else b['option'] for b in p['branches'])
        elif 'values' in p:options=tuple(p['values'])
        elif p['op']=='literal_choices':
            from implementation.run_semantic_tasks import parse_json
            options=tuple(parse_json(v) for v in p['wires'])
        else:options=()
        return Hole('PRESENCE' if role=='presence' else 'CHOICE',p['op'],p,path,size,index_tokens,role,options,n,
                    path_is_static=id(p) not in ambiguous_paths and '*' not in path,
                    static_paths=tuple(sorted(x+path[len(coordinates.get(id(p),(path,size))[0]):]
                                             for x in static_paths.get(id(p)) or ())))
    def count(p,path,size):
        hi=bound(p,'max_items')
        return hole(p,path,size,'COUNT','',len(str(hi))+1) if p.get('min_items',0)!=hi else empty
    def visit(p,path,size):
        # A shared node uses its longest incoming path. Literal path is only a
        # diagnostic exemplar; callbacks must use path_max_bytes for cost.
        path,size=coordinates.get(id(p),(path,size))
        key=id(p)
        if key in memo:return memo[key]
        op=p.get('op')
        if op=='call':
            i=p['procedure']
            if type(i) is not int or i<0 or i>=len(procedures):raise ValueError('INVALID_CONTEXT_PROCEDURE')
            if i in active:raise ValueError('RECURSIVE_CONTEXT_PROCEDURE')
            active.add(i)
            result=visit(procedures[i],path,size)
            active.remove(i)
        elif p.get('op') in {'distinct_array','distinct_matching_array'} and not simple_list(p):
            domains=[p['item']] if p['op']=='distinct_array' else [p[k]['item'] for k in ('matching_domain','other_domain') if p[k] is not None]
            if any('field_names' not in d for d in domains):
                raise ValueError('FIELDWISE_RECORD_METADATA_REQUIRED')
            names={name for d in domains for name in d['field_names']}
            budget=bound(p,'completion_max_bytes')
            # Each visited JSON value consumes at least one byte. Per value,
            # bound all property presence checks, type selection, scalar answer,
            # and array continuation choices. No full execution tree expansion.
            cp,cs=dynamic_path(path,size,2*budget)
            local=Alternative((hole(p,cp,cs,tokens=budget+1),
                Hole('PRESENCE',p['op'],p,cp,cs,index_tokens,options=('omit','include'),option_count=2),
                Hole('CHOICE',p['op'],p,cp,cs,index_tokens,options=('object','array','scalar value'),option_count=3),
                Hole('CHOICE',p['op'],p,cp,cs,index_tokens,options=('finish array','add item'),option_count=2)))
            result=Sequence((count(p,path,size),Repeat(budget*(len(names)+3),local)))
        elif simple_list(p):
            result=hole(p,path,size,'LIST_VALUE')
        elif op in {'finite','literal_choices'}:
            result=choice(p,path,size,len(p['values'] if op=='finite' else p['wires']))
        elif op in {'string','number','string_dfa','number_dfa','canonical_dfa'}:
            result=hole(p,path,size)
        elif op in {'union','dispatch'}:
            cp,cs=child_path(path,size,p['controller']) if op=='dispatch' else (path,size)
            result=Sequence((choice(p,cp,cs,len(p['branches']),'conditional_choice' if op=='dispatch' else ''),
                              Alternative(tuple(visit(b['plan'],path,size) for b in p['branches']))))
        elif op=='object_merge':
            result=Sequence(tuple(visit(x['plan'],path,size) for x in p['parts']))
        elif op in {'object','counted_object'}:
            parts=[]
            for slot in p['slots']:
                child=slot['plan'];cp,cs=child_path(path,size,slot['name'])
                if not slot['required'] and (scalar(child) or simple_list(child)):
                    # Dependencies/count feasibility may promote an optional slot to required.
                    # Then native execution bypasses OPTIONAL_VALUE and visits its plan.
                    parts.append(Alternative((hole(child,cp,cs,'OPTIONAL_VALUE',tokens=max(16,bound(child,'completion_max_bytes'))+1),
                                              visit(child,cp,cs))))
                elif not slot['required']:
                    parts.append(Sequence((choice(p,cp,cs,2,'presence'),Alternative((empty,visit(child,cp,cs))))))
                else:parts.append(visit(child,cp,cs))
            if p.get('open'):
                n=bound(p,'completion_max_properties');k=bound(p,'completion_max_key_bytes')
                cp,cs=dynamic_path(path,size,2*k)
                item=Sequence((choice(p,path,size,2,'additional_field_presence'),
                    hole(p,path,size,'VALUE','additional_field_key',k+1),visit(p['additional_value'],cp,cs)))
                parts.extend((Repeat(n,item),choice(p,path,size,2,'additional_field_presence')))
            result=Sequence(tuple(parts))
        elif op=='dictionary':
            n=bound(p,'completion_max_properties');k=bound(p,'completion_max_key_bytes');parts=[]
            required=p.get('required_keys',[])
            for entry in required:
                cp,cs=child_path(path,size,entry['key'])
                parts.append(visit(p['domains'][entry['domain']]['value'],cp,cs))
            cp,cs=dynamic_path(path,size,2*k)
            per=Sequence((choice(p,path,size,2,'additional_field_presence'),
                choice(p,path,size,len(p['domains']),'additional_key_domain'),
                hole(p,path,size,'VALUE','additional_field_key',k+1),
                Alternative(tuple(visit(d['value'],cp,cs) for d in p['domains']))))
            parts.extend((Repeat(max(0,n-len(required)),per),choice(p,path,size,2,'additional_field_presence')))
            result=Sequence(tuple(parts))
        elif op in {'array','tuple','unique_array','matching_array','distinct_array','partitioned_array','distinct_matching_array'}:
            n=bound(p,'max_items');cp,cs=dynamic_path(path,size,len(str(max(0,n-1))))
            parts=[count(p,path,size)]
            if op=='array':item=visit(p['item'],cp,cs) if p['item'] is not None else empty
            elif op=='tuple':
                for i,child in enumerate(p['prefix'][:n]):parts.append(visit(child,*child_path(path,size,i)))
                if n>len(p['prefix']):
                    if p['tail'] is None:raise ValueError('MISSING_TUPLE_TAIL')
                    parts.append(Repeat(n-len(p['prefix']),visit(p['tail'],cp,cs)))
                result=Sequence(tuple(parts));memo[key]=result;return result
            elif op in {'unique_array','matching_array'}:
                parts.append(choice(p,path,size,n+1,'contains_count'))
                item=choice(p,cp,cs,len(p['values']),'unique_item')
            elif op=='distinct_array':item=hole(p['item'],cp,cs)
            else:
                parts.append(choice(p,path,size,n+1,'contains_count'))
                names=('matching_item','other_item') if op=='partitioned_array' else ('matching_domain','other_domain')
                children=[p[k] for k in names if p[k] is not None]
                item=Sequence((choice(p,cp,cs,2,'contains_partition'),Alternative(tuple(
                    visit(c,cp,cs) if op=='partitioned_array' else hole(c['item'],cp,cs) for c in children))))
            parts.append(Repeat(n,item));result=Sequence(tuple(parts))
        else:raise ValueError('UNSUPPORTED_CONTEXT_PLAN_OPERATOR: '+str(op))
        memo[key]=result
        return result
    # Build a compact operator DAG, then propagate longest incoming path lengths.
    # Enumerating (node, concrete path) would expand a binary reference DAG into
    # exponentially many paths. Per-node longest paths remain sound for prompt
    # costs monotone in path_max_bytes, though maxima can lose path correlation.
    def edges(p):
        op=p.get('op')
        if simple_list(p):return []
        if op=='call':
            i=p['procedure']
            if type(i) is not int or i<0 or i>=len(procedures):raise ValueError('INVALID_CONTEXT_PROCEDURE')
            return [(procedures[i],'',0)]
        if op in {'union','dispatch'}:return [(b['plan'],'',0) for b in p['branches']]
        if op=='object_merge':return [(b['plan'],'',0) for b in p['parts']]
        if op in {'object','counted_object'}:
            out=[(s['plan'],'/'+pointer(s['name']),1+len(pointer(s['name']).encode())) for s in p['slots']]
            if p.get('open'):out.append((p['additional_value'],'/*',1+2*bound(p,'completion_max_key_bytes')))
            return out
        if op=='dictionary':
            out=[(d['value'],'/*',1+2*bound(p,'completion_max_key_bytes')) for d in p['domains']]
            out.extend((p['domains'][e['domain']]['value'],'/'+pointer(e['key']),1+len(pointer(e['key']).encode()))
                       for e in p.get('required_keys',[]))
            return out
        if op in {'array','tuple','distinct_array','partitioned_array','distinct_matching_array'}:
            n=bound(p,'max_items');delta=1+len(str(max(0,n-1)))
            if op=='array':children=[p['item']] if n else []
            elif op=='tuple':
                out=[(child,'/'+str(i),1+len(str(i))) for i,child in enumerate(p['prefix'][:n])]
                if n>len(p['prefix']) and p['tail'] is not None:out.append((p['tail'],'/*',delta))
                return out
            elif op=='distinct_array':children=[p['item']]
            elif op=='partitioned_array':children=[p['matching_item'],p['other_item']]
            else:children=[p[k]['item'] for k in ('matching_domain','other_domain') if p[k] is not None]
            return [(c,'/*',delta) for c in children if c is not None]
        return []
    ordered=[];seen=set();visiting=set();adjacency={}
    def order(p):
        ident=id(p)
        if ident in visiting:raise ValueError('RECURSIVE_CONTEXT_PROCEDURE')
        if ident in seen:return
        visiting.add(ident);adjacency[ident]=edges(p)
        for child,_,_ in adjacency[ident]:order(child)
        visiting.remove(ident);seen.add(ident);ordered.append(p)
    root=artifact['plan'];order(root);coordinates[id(root)]=('',0);static_paths[id(root)]={''}
    for p in reversed(ordered):
        path,size=coordinates[id(p)]
        for child,suffix,delta in adjacency[id(p)]:
            incoming=static_paths[id(p)]
            previous=static_paths.get(id(child),set())
            indexed=suffix=='/*' and p.get('op') in {'array','tuple','partitioned_array','distinct_array','distinct_matching_array'}
            if incoming is None or previous is None or ('*' in suffix and not indexed):
                static_paths[id(child)]=None
            else:
                if indexed:
                    start=len(p['prefix']) if p['op']=='tuple' else 0
                    stop=bound(p,'max_items')
                    # Large arrays retain a sound symbolic envelope, never a truncated index set.
                    paths=None if stop-start>64 else previous | {x+'/'+str(i) for x in incoming for i in range(start,stop)}
                else:paths=previous | {x+suffix for x in incoming}
                # Enumeration is only an optimization. Large reference DAGs
                # retain the generic sound envelope, never a truncated path set.
                static_paths[id(child)]=paths if paths is not None and len(paths)<=64 else None
            proposed=(path+suffix,size+delta)
            if id(p) in ambiguous_paths or (id(child) in coordinates and coordinates[id(child)][0]!=proposed[0]):
                ambiguous_paths.add(id(child))
            if id(child) not in coordinates or proposed[1]>coordinates[id(child)][1]:coordinates[id(child)]=proposed
    return visit(root,'',0)
