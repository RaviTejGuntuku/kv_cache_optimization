"""Conservative all-path admission for unchanged deterministic-local prompts.

The execution plan bounds holes/answers. The renderer envelope accounts for
static metadata, dynamic paths and exclusions, and the audited chat framing.
It does not change prompt tokenization or select an easier execution path.
"""
import ast
from copy import deepcopy
import inspect
import hashlib

from implementation.context_admission import (ContextAdmissionError, EncodingProfile,
    _metadata_nodes)
from implementation.context_plan import lower_context_plan, fold_cost
from implementation.deterministic_local_prompt import (_clauses, _constraints,
    _record_constraints, render_local_question)
from implementation.run_semantic_tasks import parse_json, prompt_packet, exact_json
from implementation.semantic_question_lowering import lower_decision
from implementation.semantic_question_prompt import (build_context, _annotation_text, _option_text)
from implementation.prompt_model_catalog import adapt_context
from implementation.sequential_holes import CHAT_TEMPLATE_OPTIONS

VERSION = 'preserved-local-context-v10-bounded-array-paths'


def size(text):
    return len(text.encode('utf-8'))


def fixed_text(function):
    # At most one arm of each conditional executes per invocation. Keep all
    # condition literals and both sides of loops; dynamic repetitions remain
    # charged by the menu/field/exclusion terms. Never infer a convenient branch.
    def bound(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return size(node.value)+1
        if isinstance(node, ast.If):
            return bound(node.test)+max(sum(map(bound,node.body)),sum(map(bound,node.orelse)))
        if isinstance(node, ast.IfExp):
            return bound(node.test)+max(bound(node.body),bound(node.orelse))
        return sum(bound(child) for child in ast.iter_child_nodes(node))
    return bound(ast.parse(inspect.getsource(function)))


def native_constraints(node, procedures):
    """Envelope candidates for LocalAnswers::constraints and scalar requests."""
    op = node.get('op')
    if op == 'call':return native_constraints(procedures[node['procedure']], procedures)
    if op == 'finite':return {'enum':node['values']}
    if op == 'union':return {'anyOf':[native_constraints(b['plan'],procedures) for b in node['branches']]}
    if op in {'string','string_dfa'}:
        return dict(type='string', **{target:node[key] for key,target in
            [('pattern','pattern'),('min_chars','minLength'),('max_chars','maxLength')]
            if node.get(key) is not None})
    if op in {'number','number_dfa'}:
        return {'type':'integer' if node.get('integer') else 'number',
                    **(parse_json(node['constraints_json']) if 'constraints_json' in node else {})}
    if op in {'object','dictionary'}:
        value = dict(type='object',maxProperties=node.get('completion_max_properties',0))
        if op=='object' and node.get('additional_value') is not None:
            value['additionalProperties']=native_constraints(node['additional_value'],procedures)
        return value
    if op in {'array','tuple','unique_array','matching_array','distinct_array','partitioned_array','distinct_matching_array'}:
        value = dict(type='array',**{target:node[key] for key,target in
            [('min_items','minItems'),('max_items','maxItems'),('min_contains','minContains'),('max_contains','maxContains')]
            if key in node})
        if node.get('item') is not None:value['items']=native_constraints(node['item'],procedures)
        if op in {'unique_array','distinct_array','distinct_matching_array'}:value['uniqueItems']=True
        return value
    return {}


def static_question_bounds(artifact, plan, schema, capacity, profile):
    """Render bounded questions for static scalar/collection paths at preparation.

    These plans cannot commit dictionary schemas, dynamic keys or exclusions.
    Root branch menus and scalar children use their native metadata and every
    retained static source path. Nested branch menus and dynamic paths keep the
    generic all-path envelope. A finite
    menu can shrink with remaining byte capacity, so charge its full menu under
    both answer encodings and the largest possible index width.
    """
    procedures=artifact.get('procedures',[])
    def scalar(node):
        return node.get('op') in {'string','string_dfa','number','number_dfa'} or (
            node.get('op')=='canonical_dfa' and node.get('shape','') not in {'object','array','json'}) or (
            node.get('op')=='finite' and all(not isinstance(v,(dict,list)) for v in node['values'])) or (
            node.get('op')=='literal_choices' and all(not isinstance(parse_json(v),(dict,list)) for v in node['wires']))
    closed_cache={}
    def closed(node):
        if id(node) not in closed_cache:closed_cache[id(node)]=is_closed(node)
        return closed_cache[id(node)]
    def is_closed(node):
        op=node.get('op')
        if op=='call':return closed(procedures[node['procedure']])
        if op in {'string','string_dfa','number','number_dfa'}:return True
        if op=='finite':return all(not isinstance(v,(dict,list)) for v in node['values'])
        if op=='literal_choices':return all(not isinstance(parse_json(v),(dict,list)) for v in node['wires'])
        if op=='array':return node['item'] is None or closed(node['item'])
        if op=='tuple':return all(closed(c) for c in node['prefix']) and (node['tail'] is None or closed(node['tail']))
        if op in {'unique_array','matching_array'}:return all(not isinstance(v,(dict,list)) for v in node['values'])
        if op=='distinct_array':return scalar(node['item'])
        if op=='partitioned_array':return all(node[k] is None or scalar(node[k]) for k in ('matching_item','other_item'))
        if op=='distinct_matching_array':return all(node[k] is None or scalar(node[k]['item']) for k in ('matching_domain','other_domain'))
        if op in {'union','dispatch'}:return all(closed(b['plan']) for b in node['branches'])
        if op=='object_merge':return all(closed(b['plan']) for b in node['parts'])
        if op in {'object','counted_object'}:
            return not node.get('open') and all(closed(s['plan']) for s in node['slots'])
        return False
    eligible=set(); collected=set()
    def collect(node):
        if id(node) in collected:return
        collected.add(id(node))
        if closed(node):
            eligible.update(id(n) for n in _metadata_nodes(node) if 'op' in n)
            for n in _metadata_nodes(node):
                if n.get('op')=='call':collect(procedures[n['procedure']])
        elif node.get('op') in {'object','counted_object'}:
            for slot in node['slots']:collect(slot['plan'])
        elif node.get('op') in {'union','dispatch','object_merge'}:
            for branch in node['parts' if node['op']=='object_merge' else 'branches']:collect(branch['plan'])
        elif node.get('op')=='call':
            collect(procedures[node['procedure']])
        # Shared calls are eligible only when the lowered hole retains one
        # unambiguous static source path; dynamic paths keep generic bounds.
    collect(artifact['plan'])
    if not eligible:return {}
    from dataclasses import replace
    from implementation.semantic_question_lowering import OptionRegistry
    case=dict(id='static-envelope',schema=schema,task='',source='',
              max_output_bytes=artifact['max_output_bytes'])
    def local_constraints(node):
        result=native_constraints(node,procedures)
        if node['op']=='union':result={'anyOf':[local_constraints(b['plan']) for b in node['branches']]}
        if node['op'] in {'number','number_dfa'}:
            result={'type':'integer' if node.get('integer') else 'number'}
        if node.get('item') is not None:
            result['items']=local_constraints(node['item'])
        return result
    bounds={}
    def visit(hole):
        if not hole.path_is_static and hole.static_paths:
            variants=[]
            for path in hole.static_paths:
                alternative=replace(hole,path=path,path_is_static=True,static_paths=())
                visit(alternative)
                if id(alternative) not in bounds:return 0
                variants.append(bounds.pop(id(alternative)))
            bounds[id(hole)]=(max(x[0] for x in variants),max(x[1] for x in variants),
                tuple(q for x in variants for q in x[2]) if all(x[2] is not None for x in variants) else None)
            return 0
        node=hole.node
        root_choice=node is artifact['plan'] and bool(hole.options)
        if (id(node) not in eligible and not root_choice) or not hole.path_is_static:return 0
        if hole.options and node['op'] in {'union','dispatch'} and not root_choice:return 0
        decision=dict(path=hole.path,kind=hole.kind,committed={})
        if hole.kind=='COUNT':decision.update(min_count=node.get('min_items',0),max_count=node['max_items'])
        if hole.options:
            decision['options']=list(hole.options)
        elif hole.kind!='COUNT':
            constraints=local_constraints(node)
            if node['op'] in {'number','number_dfa'}:
                constraints={'type':'integer' if node.get('integer') else 'number'}
                if node['op']=='number_dfa' and hole.kind=='VALUE':
                    constraints['description']='Numeric constraints: '+node['constraints_json']
            decision['schema_constraints']=constraints
        lowered=lower_decision(case,decision,OptionRegistry())
        question=lowered.question
        variants=[question]
        if hole.options:variants.append(replace(question,choice_encoding='literal'))
        # Both supported renderer variants are covered; neither actual renderer
        # nor its input packet is changed by constructing this certificate.
        rendered=[render_local_question(q,variant=v) for q in variants
                  for v in ('deterministic-local-v3','deterministic-local-v4')]
        extra=0
        if hole.options:
            extra+=len(hole.options)*len(str(max(0,capacity-1)))
            # A remaining subset can be exactly the object-navigation labels.
            extra+=size('Are there additional requested fields for ?')
        bounds[id(hole)]=(max(map(size,rendered))+extra,
                          max(profile.bound_text(text) for text in rendered)+profile.bound(extra),
                          tuple(rendered) if not hole.options else None)
        return 0
    fold_cost(plan,visit)
    return bounds


class PreparedPromptEnvelope:
    """Private prepared-handle data; schema, artifact and tokenizer stay fixed.

    Request text, chat framing, limits, certificates and counters are never shared.
    """
    def __init__(self, artifact, capacity, schema, tokenizer):
        self.profile=EncodingProfile(tokenizer)
        self.token_policy=artifact.get('completion_token_policy')
        # Preserve the exact legacy certificate hash, but serialize the large
        # immutable automaton only once. Each request copies this SHA256 state.
        self._identity_prefix=hashlib.sha256(('{"artifact":'+exact_json(artifact)+',').encode())
        self.plan=lower_context_plan(artifact,capacity)  # Validate bounded/nonrecursive IR first.
        nodes=list(_metadata_nodes(schema))+list(_metadata_nodes(artifact))
        def schema_nodes(schema):
            if not isinstance(schema,dict):return
            yield schema
            for key in ('properties','patternProperties','$defs','definitions','dependentSchemas'):
                for child in schema.get(key,{}).values():yield from schema_nodes(child)
            for key in ('allOf','anyOf','oneOf','prefixItems'):
                for child in schema.get(key,[]):yield from schema_nodes(child)
            for key in ('items','contains','additionalProperties','unevaluatedProperties','propertyNames','if','then','else','not'):
                yield from schema_nodes(schema.get(key))
        candidates=list(schema_nodes(schema))
        for node in nodes:
            for key,value in node.items():
                if (key.endswith('schema_json') or key=='constraints_json') and isinstance(value,str):
                    candidates.extend(schema_nodes(parse_json(value)))
        candidates += [native_constraints(n,artifact.get('procedures',[])) for n in nodes if 'op' in n]
        # Local/source constraints are at most two conjunctive views. Summing
        # their separate renderings overcharges deduplication and merged bounds.
        self.constraints=max((max(size(_constraints(_clauses(n))),size(_record_constraints(_clauses(n))))
                              for n in candidates),default=0)
        descriptions=[n['description'] for n in nodes if isinstance(n.get('description'),str)]
        self.description=max((size(d)+size(_annotation_text(d)) for d in descriptions),default=0)
        names=[k for n in candidates if isinstance(n.get('properties'),dict) for k in n['properties']]
        self.field_names=sum(size(k)+2 for k in names)
        self.controller_path=max((size(k.replace('~','~0').replace('/','~1')) for k in names),default=0)+1
        # Numeric bounds also appear outside the constraints paragraph (v3's
        # minimum-length advice and generated COUNT constraints).
        numeric_bytes=max((len(str(v)) for n in nodes for v in n.values()
                          if isinstance(v,(int,float)) and not isinstance(v,bool)),default=1)
        # Each renderer literal is used once; per-entry loop delimiters are
        # charged in menu/exclusions. Only the additional-field instruction
        # from prompt_packet can occur twice (description and domain rule).
        packet_repeat=max(size(n.value)+1 for n in ast.walk(ast.parse(inspect.getsource(prompt_packet)))
                          if isinstance(n,ast.Constant) and isinstance(n.value,str))
        self.fixed=fixed_text(render_local_question)+fixed_text(prompt_packet)+packet_repeat+fixed_text(lower_decision)+4*numeric_bytes
        self.document_bytes=artifact['plan']['completion_max_bytes']
        self.index_bytes=len(str(max(0,capacity-1)))
        from implementation.literal_choice_prompt import literal_inventory
        self.literal_bytes=max((size(w) for w in literal_inventory(artifact)),default=0)
        self.static_questions=static_question_bounds(artifact,self.plan,schema,capacity,self.profile)
        static_flags=[]
        fold_cost(self.plan,lambda h: static_flags.append(id(h) in self.static_questions and self.static_questions[id(h)][2] is not None) or 0)
        self.fully_static_prompts=all(static_flags)


class PreservedPromptAdmission:
    def __init__(self, artifact, capacity, case, tokenizer, context_limit, *,
                 model_id='', schema_context='omit', template_bundle=None, _envelope=None):
        if type(context_limit) is not int or context_limit<1:raise ValueError('INVALID_CONTEXT_LIMIT')
        if template_bundle is None or template_bundle.renderer not in {'deterministic-local-v3','deterministic-local-v4'}:
            raise ValueError('PRESERVED_CONTEXT_REQUIRES_LOCAL_V3_OR_V4')
        if schema_context!='omit':raise ValueError('PRESERVED_CONTEXT_REQUIRES_SCHEMA_OMIT')
        self.limit=context_limit;self.calls=0
        envelope = _envelope or PreparedPromptEnvelope(artifact,capacity,case['schema'],tokenizer)
        self.__dict__.update(vars(envelope))
        headroom=self.token_policy['context_headroom_tokens'] if self.token_policy else 0
        self.limit=context_limit-headroom
        if self.limit<1:raise ValueError('CONTEXT_HEADROOM_EXHAUSTS_WINDOW')
        self.rows=[]
        # Audited templates are text-only and append fixed turn framing. Charge
        # UTF-8 envelopes, not separately tokenized pieces: generation continues
        # to use append_prompt_ids exactly as before.
        messages=adapt_context(build_context(case['task'],case.get('source',''),case['schema'],
            schema_context=schema_context,template_bundle=template_bundle),model_id)
        marker='__PRESERVED_CONTEXT_QUESTION__'
        while any(marker in m['content'] for m in messages):marker+='_'
        initial=deepcopy(messages);initial[-1]['content']+='\n\n'+marker
        first=tokenizer.apply_chat_template(initial,tokenize=False,**CHAT_TEMPLATE_OPTIONS)
        if first.count(marker)!=1:raise ValueError('CONTEXT_CHAT_FRAMING_UNSUPPORTED')
        before,after=first.split(marker)
        following=tokenizer.apply_chat_template([dict(role='user',content='context'),
            dict(role='assistant',content='__LAST_ANSWER__'),dict(role='user',content=marker)],
            tokenize=False,**CHAT_TEMPLATE_OPTIONS)
        suffix=following.split('__LAST_ANSWER__',1)[1]
        if suffix.count(marker)!=1:raise ValueError('CONTEXT_CHAT_FRAMING_UNSUPPORTED')
        self.framing=max(size(after),size(suffix.replace(marker,'')))
        prefix=self.profile.bound_text(before)
        self.pretokenized_costs={}
        if self.fully_static_prompts:
            # Tokenize whole framed chunks, never add independently tokenized
            # string pieces. Prior sampled answer IDs are retained verbatim by
            # append_prompt_ids. Charge the initial source exactly once.
            prefix=len(tokenizer.encode(before,add_special_tokens=False))
            for ident,(_,_,variants) in self.static_questions.items():
                first_tokens=max(len(tokenizer.encode(before+q+after,add_special_tokens=False)) for q in variants)
                following_tokens=max(len(tokenizer.encode(suffix.replace(marker,q),add_special_tokens=False)) for q in variants)
                self.pretokenized_costs[ident]=max(first_tokens-prefix,following_tokens)
        cost=fold_cost(self.plan,self._cost)
        needed=prefix+cost.max_tokens if cost.max_holes else 0
        self.certificate=dict(version=VERSION,status='admitted' if needed<self.limit else 'rejected',
            rejection_scope='execution_configuration',context_mode='preserve',required_context_tokens=needed,
            context_limit=context_limit,usable_context_tokens=self.limit,context_headroom_tokens=headroom,
            hole_budget_unit="tokens" if self.token_policy else "legacy-byte-derived-token-bound",maximum_holes=cost.max_holes,maximum_path_tokens=cost.max_tokens,
            initial_prefix_tokens=prefix,per_hole_bounds=self.rows,prompt_backend=template_bundle.renderer,
            prompt_accounting='pretokenized-framed-prompts' if self.fully_static_prompts else 'tokenizer-profile-upper-bounds',
            source_truncated=False,prompt_sequence_changed=False,
            bound_kind='conservative-all-executions-upper-bound',tokenizer_profile=self.profile.identity,
            identity=self._identity(dict(case=case,template=template_bundle.to_dict(),
                profile=self.profile.identity,version=VERSION,limit=context_limit)))
        if needed>=self.limit:raise ContextAdmissionError(self.certificate)

    def _identity(self, suffix):
        state=self._identity_prefix.copy()
        state.update(exact_json(suffix)[1:].encode())
        return state.hexdigest()

    def _cost(self,hole):
        path=max(1,hole.path_max_bytes)+(self.controller_path if hole.kind=='CHOICE' else 0)
        option_sizes=[max(size(_option_text(o)),self.literal_bytes) for o in hole.options]
        if hole.option_count and not option_sizes:
            if hole.role!='contains_count':raise ValueError('CONTEXT_MENU_BOUND_UNAVAILABLE: '+hole.role)
            option_sizes=[size('matching_items: ')+len(str(hole.node['max_items']))]*hole.option_count
        menu=sum(n+self.index_bytes+size(':  — \n') for n in option_sizes)
        # Canonical prior wires can expand sixfold when JSON-quoted; each wire
        # consumes at least one document byte. Three printed exclusion lists,
        # including separators/quotes, are each bounded by 10 document bytes.
        exclusions=0
        if hole.role in {'additional_field_presence','additional_field_key'} or hole.op=='canonical_dfa':
            exclusions=30*self.document_bytes+6*self.field_names
        constraints=0 if hole.kind in {'CHOICE','PRESENCE'} else 2*self.constraints
        question=self.fixed+path+constraints+self.description+2*self.field_names+menu+exclusions
        if id(hole) in self.static_questions:
            question=min(question,self.static_questions[id(hole)][0])
        ack=size('Previous accepted choice:\nField : accepted option  — \n\n')+path+self.index_bytes+max(option_sizes,default=0) if hole.option_count else 0
        answer=max(hole.answer_tokens,self.literal_bytes+1) if hole.option_count else hole.answer_tokens
        if self.token_policy:
            from implementation.token_completion import hole_token_limit
            answer=min(answer,hole_token_limit(self.token_policy,hole.path,path_is_static=hole.path_is_static,static_paths=hole.static_paths))
        tokens=self.profile.bound(question+ack+self.framing)+answer
        if id(hole) in self.static_questions:
            tokens=min(tokens,self.static_questions[id(hole)][1]+self.profile.bound(ack+self.framing)+answer)
        if id(hole) in self.pretokenized_costs:tokens=self.pretokenized_costs[id(hole)]+answer
        self.rows.append(dict(path=hole.path,kind=hole.kind,role=hole.role,path_max_bytes=path,
            question_max_bytes=question,question_bound_kind='rendered-static' if id(hole) in self.static_questions else 'generic',acknowledgment_max_bytes=ack,answer_tokens=answer,prompt_tokens=tokens-answer,total_tokens=tokens))
        return tokens

    def check_call(self,ids,allowance):
        self.calls+=1
        if self.calls>self.certificate['maximum_holes'] or len(ids)+allowance>=self.limit or len(ids)+allowance>self.certificate['required_context_tokens']:
            raise RuntimeError('CONTEXT_CERTIFICATE_INVARIANT_VIOLATION')
