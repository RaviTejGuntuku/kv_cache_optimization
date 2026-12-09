import unittest
from implementation.context_plan import (Hole,Sequence,Alternative,Repeat,fold_cost,lower_context_plan)


def scalar(n=10):return dict(op='string',completion_max_bytes=n)
def obj(slots):return dict(op='object',slots=slots,open=False,completion_max_bytes=100)
def slot(name,p,required=True):return dict(name=name,plan=p,required=required)
def lower(p,procedures=()):return lower_context_plan(dict(plan=p,procedures=list(procedures)),100)


class ContextPlanTests(unittest.TestCase):
    def test_shared_scalar_retains_every_static_source_path(self):
        shared=scalar()
        plan=lower(obj([slot('a',shared),slot('long_name',shared)]))
        holes=[];fold_cost(plan,lambda h:holes.append(h) or 0)
        self.assertEqual(len(holes),1)
        self.assertFalse(holes[0].path_is_static)
        self.assertEqual(holes[0].static_paths,('/a','/long_name'))

    def test_bounded_array_paths_cover_every_index_and_large_arrays_fall_back(self):
        for count in (3,65):
            p=dict(op='array',min_items=0,max_items=count,
                   item=obj([slot('x',scalar())]),completion_max_bytes=1000)
            holes=[]
            fold_cost(lower(p),lambda h:holes.append(h) or 0)
            value=next(h for h in holes if h.kind=='VALUE')
            self.assertEqual(value.static_paths,tuple('/'+str(i)+'/x' for i in range(count)) if count==3 else ())
            self.assertEqual(fold_cost(lower(p),lambda h:1).max_holes,count+1)

    def test_alternative_combines_branch_cost(self):
        a=Hole('VALUE','string',{},'',0,3);b=Hole('VALUE','string',{},'',0,20)
        plan=Alternative((Sequence((a,a,a)),b))
        got=fold_cost(plan,lambda h:h.answer_tokens)
        self.assertEqual((got.max_tokens,got.max_holes,got.peak_tokens),(20,3,20))
        self.assertEqual(fold_cost(Repeat(5,plan),lambda h:h.answer_tokens).max_tokens,100)

    def test_grouped_scalar_list_vs_complex_count_items(self):
        simple=dict(op='array',min_items=0,max_items=9,item=scalar(),completion_max_bytes=120)
        self.assertIsInstance(lower(simple),Hole)
        self.assertEqual((lower(simple).kind,lower(simple).answer_tokens),('LIST_VALUE',121))
        complex_plan={**simple,'item':obj([slot('x',scalar())])}
        cost=fold_cost(lower(complex_plan),lambda h:h.answer_tokens)
        self.assertEqual(cost.max_holes,10)
        self.assertEqual(cost.max_tokens,2+9*11)

    def test_optional_scalar_has_one_missing_or_value_answer(self):
        p=lower(obj([slot('a',scalar(3),False)]))
        h=p.children[0].children[0]
        self.assertEqual((h.kind,h.answer_tokens),('OPTIONAL_VALUE',17))
        self.assertEqual(fold_cost(p,lambda h:1).max_holes,1)

    def test_dispatch_and_merge_preserve_alternatives(self):
        p=dict(op='dispatch',controller='kind',completion_max_bytes=100,
            branches=[dict(option='a',plan=obj([slot('x',scalar(2))])),
                      dict(option='b',plan=obj([slot('y',scalar(20))]))])
        ir=lower(p);self.assertEqual(ir.children[0].options,('a','b'))
        self.assertEqual(fold_cost(ir,lambda h:h.answer_tokens).max_tokens,24)
        merged=dict(op='object_merge',parts=[dict(plan=p),dict(plan=obj([slot('z',scalar())]))])
        self.assertEqual(fold_cost(lower(merged),lambda h:h.answer_tokens).max_tokens,35)

    def test_nested_paths_and_dynamic_key_bounds(self):
        shallow=lower(obj([slot('x',scalar())]));deep=lower(obj([slot('long/name',obj([slot('x',scalar())]))]))
        self.assertGreater(fold_cost(deep,lambda h:h.path_max_bytes).max_tokens,
                           fold_cost(shallow,lambda h:h.path_max_bytes).max_tokens)
        p=dict(op='object',slots=[],open=True,additional_value=obj([slot('x',scalar())]),
            completion_max_properties=2,completion_max_key_bytes=12,completion_max_bytes=100)
        ir=lower(p);self.assertEqual(ir.children[0].child.children[-1].children[0].path_max_bytes,27)

    def test_scalar_map_and_optional_map_native_distinction(self):
        p=dict(op='dictionary',domains=[dict(value=scalar(),pattern='.*',key_schema_json='{}')],completion_max_bytes=99,
               completion_max_properties=2,completion_max_key_bytes=8)
        holes=fold_cost(lower(p),lambda h:1).max_holes
        self.assertEqual(holes,7)
        ir=lower(obj([slot('map',p,False)]))
        self.assertEqual(fold_cost(ir,lambda h:1).max_holes,holes+1)

    def test_procedures_unknown_and_cycles(self):
        p=dict(op='call',procedure=0,completion_max_bytes=20)
        self.assertEqual(fold_cost(lower(p,[scalar()]),lambda h:1).max_holes,1)
        with self.assertRaisesRegex(ValueError,'RECURSIVE'):lower(p,[p])
        with self.assertRaisesRegex(ValueError,'UNSUPPORTED_CONTEXT'):lower(dict(op='surprise'))
        with self.assertRaisesRegex(ValueError,'MISSING_CONTEXT_BOUND'):lower(dict(op='string'))

    def test_tuple_prefix_and_tail(self):
        item=obj([slot('a',scalar())])
        p=dict(op='tuple',min_items=1,max_items=4,prefix=[item],tail=item,completion_max_bytes=99)
        self.assertEqual(fold_cost(lower(p),lambda h:1).max_holes,5)

    def test_optional_scalar_union_promotion_retains_required_path(self):
        child=dict(op='union',completion_max_bytes=12,branches=[
            dict(option='a',plan=scalar()),dict(option='b',plan=scalar())])
        ir=lower(obj([slot('x',child,False)]))
        self.assertEqual(fold_cost(ir,lambda h:1).max_holes,2)

    def test_remaining_collection_ops_and_symbolic_count_menu(self):
        record=dict(op='canonical_dfa',shape='object',completion_max_bytes=20,field_names=['x'])
        for op in ('unique_array','matching_array'):
            p=dict(op=op,values=[{'x':1},{'x':2}],min_items=0,max_items=2,completion_max_bytes=50)
            self.assertEqual(fold_cost(lower(p),lambda h:1).max_holes,4)
        p=dict(op='distinct_array',item=record,min_items=0,max_items=2,completion_max_bytes=50)
        self.assertEqual(fold_cost(lower(p),lambda h:1).max_holes,201)
        for op in ('partitioned_array','distinct_matching_array'):
            p=dict(op=op,min_items=0,max_items=2,completion_max_bytes=50)
            if op=='partitioned_array':p.update(matching_item=obj([slot('x',scalar())]),other_item=None)
            else:p.update(matching_domain=dict(item=record),other_domain=None)
            ir=lower(p)
            if op=='partitioned_array':
                menu=ir.children[1]
                self.assertEqual((menu.role,menu.option_count,menu.options),('contains_count',3,()))
            self.assertGreater(fold_cost(ir,lambda h:1).max_holes,0)

    def test_rendered_menu_values_decode_literal_and_dispatch_wires(self):
        p=dict(op='literal_choices',wires=['123','{"x":1}'])
        self.assertEqual(lower(p).options,(123,{'x':1}))
        p=dict(op='dispatch',controller='kind',branches=[
            dict(option={'serialized_json':'"air"'},plan=scalar()),
            dict(option='absent',plan=scalar())])
        self.assertEqual(lower(p).children[0].options,('air','absent'))

    def test_static_reference_dag_analysis_stays_compact(self):
        procedures=[scalar()]
        depth=30
        for level in range(depth):
            # Unequal names exercise distinct path sums, not just equal lengths.
            call=dict(op='call',procedure=level,completion_max_bytes=100)
            procedures.append(obj([slot('a',call),slot('longer_name',call)]))
        ir=lower(dict(op='call',procedure=depth,completion_max_bytes=100),procedures)
        result=fold_cost(ir,lambda h:h.answer_tokens+h.path_max_bytes)
        self.assertEqual(result.max_holes,2**depth)
        self.assertEqual(result.max_tokens,(11+12*depth)*2**depth)
        seen=set()
        def walk(p):
            if id(p) in seen:return
            seen.add(id(p))
            if isinstance(p,(Sequence,Alternative)):
                for c in p.children:walk(c)
            elif isinstance(p,Repeat):walk(p.child)
        walk(ir)
        self.assertLessEqual(len(seen),depth+1)

    def test_singleton_finite_no_model_and_empty_repeat(self):
        self.assertEqual(fold_cost(lower(dict(op='finite',values=[None])),lambda h:1).max_holes,0)
        self.assertEqual(fold_cost(Repeat(0,Hole('VALUE','x',{},'',0,1)),lambda h:1).max_tokens,0)


# Reuse real compiler/native CPU fixtures, asserting the static bound against
# every actual semantic event's certified allowance (not its short scripted value).
from implementation.tests import test_semantic_question_generation as native_fixtures


class NativeContextBoundTests(native_fixtures.SemanticGenerationTests):
    def test_complex_array_count_and_optional_nested_fields(self):
        schema=dict(type='array',minItems=1,maxItems=2,items=dict(type='object',
            properties={'name':dict(type='string',maxLength=4)},required=['name'],additionalProperties=False))
        self.run_case(schema,['2','"a"','"b"'],[{'name':'a'},{'name':'b'}])

    def run_case(self, *args, **kwargs):
        from unittest.mock import patch
        from implementation.prepared_schema import PreparedSchema
        original = PreparedSchema.prepare
        plans = []
        def prepare(*a, **k):
            handle = original(*a, **k)
            plans.append(lower_context_plan(handle.artifact,handle.manifest['semantic_index_capacity']))
            return handle
        with patch.object(PreparedSchema, 'prepare', side_effect=prepare):
            result, session = super().run_case(*args, **kwargs)
        bound = fold_cost(plans[0],lambda h:h.answer_tokens)
        observed = sum(row['hole_token_allowance'] for row in result['trace'])
        self.assertGreaterEqual(bound.max_tokens,observed)
        self.assertGreaterEqual(bound.max_holes,len(result['trace']))
        self.assertGreaterEqual(bound.peak_tokens,max((r['hole_token_allowance'] for r in result['trace']),default=0))
        return result,session


if __name__=='__main__':unittest.main()
