"""Tokenizer-linked token policy; byte envelopes are derived implementation bounds."""
import hashlib
from pathlib import Path

from implementation.completion_certificate import CompletionUncertified, policy_values, _dfa_histogram
from implementation.context_plan import fold_cost, lower_context_plan
from implementation.run_semantic_tasks import exact_json, parse_json

VERSION = 'token-completion-v1'


def hole_token_limit(policy, path, *, path_is_static=True, proof=False, static_paths=()):
    limits=policy.get('hole_token_limits',{})
    if path_is_static:
        return limits.get(path,policy['max_hole_tokens'])
    if static_paths:
        caps=[limits.get(p,policy['max_hole_tokens']) for p in static_paths]
        return min(caps) if proof else max(caps)
    # A compact shared/dynamic plan can represent multiple concrete paths.
    # Prove feasibility at the smallest possible cap; reserve the largest.
    return min([policy['max_hole_tokens'],*limits.values()]) if proof else policy['max_hole_tokens']


def derive_policy(vocabulary, tokenizer, max_hole_tokens, structural_policy=None, context_headroom_tokens=0, hole_token_limits=None):
    if type(max_hole_tokens) is not int or max_hole_tokens < 1:
        raise ValueError('max_hole_tokens must be a positive integer including EOS')
    if type(context_headroom_tokens) is not int or context_headroom_tokens < 0:
        raise ValueError('context_headroom_tokens must be a nonnegative integer')
    limits=dict(hole_token_limits or {})
    if any(not isinstance(path,str) or (path and not path.startswith('/')) or
           type(cap) is not int or not 1<=cap<=max_hole_tokens for path,cap in limits.items()):
        raise ValueError('Hole token limits require JSON Pointer paths and positive token caps no greater than max_hole_tokens')
    if set(structural_policy or {}) & {'max_value_bytes','max_key_bytes'}:
        raise ValueError('Token policy does not accept independent value/key byte budgets')
    raw=parse_json(Path(vocabulary).read_text())
    special=set(getattr(tokenizer,'all_special_ids',[])) | {raw['eos_id']}
    widths=[len(v.encode() if isinstance(v,str) else v) for i,v in enumerate(raw['vocabulary']) if i not in special]
    maximum=max(widths,default=0)
    if not maximum:raise CompletionUncertified('Tokenizer has no nonempty generation token')
    envelope=max(2,(max_hole_tokens-1)*maximum)
    policy=policy_values(dict(structural_policy or {},max_value_bytes=envelope,max_key_bytes=envelope))
    token_policy=dict(version=VERSION,max_hole_tokens=max_hole_tokens,eos_included=True,
        context_headroom_tokens=context_headroom_tokens,max_token_bytes=maximum,
        derived_wire_envelope_bytes=envelope,
        vocabulary_sha256=hashlib.sha256(Path(vocabulary).read_bytes()).hexdigest())
    if limits:token_policy['hole_token_limits']=limits
    return policy,token_policy


def certify_tokens(masks, inventory, token_policy):
    """Sufficient all-hole proof; never reinterpret a runtime dead end as refusal.

    Regular scalar masks use their exact token-distance oracle. Constructor
    frontiers use actual token edges followed by a byte-fallback witness; that
    oracle is conservative and may refuse a token-feasible configuration.
    """
    tokens=token_policy['max_hole_tokens'];artifact=masks.artifact
    proofs=[];serial=0
    def probe(node, missing=False):
        nonlocal serial
        serial+=1
        if missing:
            wire=exact_json({'missing':True})
            node=dict(op='finite',values=[{'missing':True}],min_bytes=len(wire.encode()))
        local=dict(plan=node,procedures=artifact.get('procedures',[]),max_output_bytes=node['min_bytes'])
        result=masks.client.command(op='probe_frontier_tokens',id='token-proof-'+str(serial),
                                    artifact=local,max_tokens=tokens)
        if result.get('status')!='token_frontier_proof' or not result.get('feasible'):
            raise CompletionUncertified('TOKEN_COMPLETION_UNCERTIFIED: '+str(result))
    # Native scalar domains have exact token distances. Test the smallest
    # reachable byte allowance: the same witness remains available at every
    # larger allowance, before accounting for exclusions separately below.
    from collections import deque
    from implementation.aot_masks import key
    def probe_scalar(spec):
        nonlocal serial
        extra={}
        if spec['kind']=='dfa':
            graph=spec['byte_dfa'];queue=deque([(0,0)]);seen={0};minimum=None
            while queue:
                state,length=queue.popleft()
                if graph['accepting'][state]:minimum=length;break
                for child in set(graph['transitions'][state]):
                    if child>=0 and child not in seen:seen.add(child);queue.append((child,length+1))
            if minimum is None:raise CompletionUncertified('TOKEN_DOMAIN_EMPTY')
            extra['max_value_bytes']=minimum
        elif spec['kind'] in {'string','number'}:
            extra['max_value_bytes']=2+spec.get('min_chars',0) if spec['kind']=='string' else 1
        serial+=1;name='token-scalar-proof-'+str(serial)
        result=masks.client.command(op='start',id=name,domain=masks.registry[key(spec)],max_tokens=tokens,**extra)
        if result.get('status')!='pending':raise CompletionUncertified('TOKEN_SCALAR_COMPLETION_UNCERTIFIED: '+str(result))
        masks.client.command(op='cancel',id=name,generation=result['generation'])
    def visit(hole):
        nonlocal tokens
        tokens=hole_token_limit(token_policy,hole.path,path_is_static=hole.path_is_static,proof=True,static_paths=hole.static_paths)
        if hole.kind in {'CHOICE','PRESENCE','COUNT'}:
            # Every reachable index/count must fit, including a singleton menu
            # selected by previous choices. Byte fallback is a sufficient token
            # witness for these short decimal codecs, not the resource policy.
            if hole.answer_tokens>tokens:
                raise CompletionUncertified('TOKEN_MENU_COMPLETION_UNCERTIFIED',hole.path)
        elif hole.role=='additional_field_key':
            # Keys may use dynamically selected/excluded DFA domains.
            for spec in masks.specs.values():
                if spec['kind']=='dfa':probe_scalar(spec)
        else:
            if hole.op in {'distinct_array','distinct_matching_array'} and hole.kind!='LIST_VALUE':
                raise CompletionUncertified('TOKEN_FIELDWISE_COMPLETION_UNCERTIFIED',hole.path)
            if hole.kind in {'OPTIONAL_VALUE','LIST_VALUE','MAP_VALUE'}:probe(hole.node)
            elif hole.kind=='VALUE':
                node=hole.node
                if 'transitions' in node:
                    spec=dict(kind='dfa',byte_dfa=dict(transitions=node['transitions'],accepting=node['accepting']))
                elif node['op']=='string':
                    spec=dict(kind='string',min_chars=node['min_chars'],max_chars=node.get('max_chars'))
                elif node['op']=='number':spec=dict(kind='number',integer=node['integer'])
                else:raise CompletionUncertified('TOKEN_SCALAR_DOMAIN_UNCERTIFIED: '+node['op'])
                probe_scalar(masks.specs[key(spec)])
            if hole.kind=='OPTIONAL_VALUE':probe(hole.node,missing=True)
        proofs.append(dict(path=hole.path,kind=hole.kind,max_tokens=min(tokens,hole.answer_tokens)))
        return 0
    fold_cost(lower_context_plan(artifact,masks.semantic_capacity),visit)
    tokens=min([token_policy['max_hole_tokens'],*token_policy.get('hole_token_limits',{}).values()])
    # String-label menus can be filtered to any one surviving label. Check each
    # label with the actual tokenizer rather than assuming its UTF-8 length.
    for i,wire in enumerate(masks.literal_wires):
        name='token-literal-proof-'+str(i)
        result=masks.client.command(op='compile',id=name,spec=dict(kind='finite',values=[wire]))
        if result.get('status')!='compiled':raise CompletionUncertified(str(result))
        result=masks.client.command(op='start',id=name+'-session',domain=name,max_tokens=tokens)
        if result.get('status')!='pending':raise CompletionUncertified('TOKEN_LITERAL_COMPLETION_UNCERTIFIED: '+wire)
        masks.client.command(op='cancel',id=name+'-session',generation=result['generation'])
    exclusions=inventory['max_exclusions']
    if exclusions:
        for spec in masks.specs.values():
            if spec['kind']!='dfa' or spec['max_value_bytes']<tokens:continue
            hist=_dfa_histogram(spec['byte_dfa'],tokens-1,exclusions+1)
            if sum(hist)<exclusions+1:
                raise CompletionUncertified('TOKEN_EXCLUSION_COMPLETION_UNCERTIFIED')
    return dict(token_policy,proof='all-plan-holes-before-generation',holes=proofs,
                local_oracle='token-edge-plus-byte-fallback-suffix',exact_local_shortest_tokens=False)
