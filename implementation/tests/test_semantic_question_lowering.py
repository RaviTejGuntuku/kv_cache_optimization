import json
from decimal import Decimal
import unittest
from implementation.semantic_question_lowering import OptionRegistry, lower_decision, semantic_path
from implementation.semantic_question_prompt import Kind, render_question, build_context, acknowledge_choice


class LoweringTests(unittest.TestCase):
    def case(self, schema):
        return dict(id='test',schema=schema,task='Do not duplicate this context',source='source',max_output_bytes=4096)

    def decision(self, kind, path, **kw):
        return dict(kind=kind,path=path,committed={},**kw)

    def test_filtered_repeated_item_menu_never_renumbers(self):
        case=self.case({'type':'array','items':{'type':'string'}}); registry=OptionRegistry()
        first=lower_decision(case,self.decision('CHOICE','/0',options=['a','b','c']),registry)
        later=lower_decision(case,self.decision('CHOICE','/1',options=['c','b']),registry)
        self.assertEqual(first.stable_to_runtime,{0:0,1:1,2:2})
        self.assertEqual(later.stable_to_runtime,{2:0,1:1})
        self.assertEqual(later.mask_decision['semantic_index_values'],[2,1])
        self.assertEqual(later.question.options[0].id,first.question.options[2].id)

    def test_numeric_object_keys_and_tuple_slots_remain_distinct(self):
        self.assertEqual(semantic_path({'type':'object'},'/0'),'/0')
        self.assertEqual(semantic_path({'type':'array','prefixItems':[{}],'items':{}},'/0'),'/0')
        self.assertEqual(semantic_path({'type':'array','prefixItems':[{}],'items':{}},'/8'),'/*')
        schema={'type':'object','properties':{'x':{'$ref':'#/$defs/list'}},'$defs':{'list':{'type':'array','items':{'type':'string'}}}}
        self.assertEqual(semantic_path(schema,'/x/2'),'/x/*')

    def test_optional_scalar_and_list_are_not_presence_or_count(self):
        for native,kind in [('OPTIONAL_VALUE',Kind.OPTIONAL_VALUE),('LIST_VALUE',Kind.SIMPLE_LIST)]:
            decision=self.decision(native,'/x',schema_constraints={'type':['number','null']})
            result=lower_decision(self.case({'type':'object'}),decision,OptionRegistry())
            self.assertEqual(result.question.kind,kind)
            self.assertEqual(result.mask_decision,decision)
        prompt=render_question(result.question)['content']
        self.assertIn('One complete JSON array',prompt)
        optional=lower_decision(self.case({}),self.decision('OPTIONAL_VALUE','/x'),OptionRegistry())
        text=render_question(optional.question)['content']
        self.assertIn('{"missing":true}',text)
        self.assertIn('null, false, zero',text)

    def test_committed_schema_description_and_native_constraints(self):
        case=self.case({'type':'object','properties':{'x':{'description':'old'}}})
        branch={'type':'object','properties':{'x':{'description':'Branch description exactly.','type':'string'}}}
        d=self.decision('OPTIONAL_VALUE','/x',schema_constraints={'type':'string','pattern':'^[AB]$'})
        d['committed']={'/@schema':{'schema_json':json.dumps(branch)}}
        result=lower_decision(case,d,OptionRegistry())
        self.assertEqual(result.question.field.description,'Branch description exactly.')
        self.assertEqual(result.question.field.restrictions['schema'],d['schema_constraints'])
        self.assertNotIn('document',render_question(result.question)['content'])

    def test_static_reference_description_and_optional_list(self):
        schema={'type':'object','properties':{'x':{'$ref':'#/$defs/value'}},
                '$defs':{'value':{'type':'array','items':{'type':'string'},'description':'All source actions.'}}}
        result=lower_decision(self.case(schema),self.decision('OPTIONAL_VALUE','/x',
            schema_constraints={'type':'array','items':{'type':'string'}}),OptionRegistry())
        self.assertEqual(result.question.field.description,'All source actions.')
        text=render_question(result.question)['content']
        self.assertIn('scalar or simple array',text)
        self.assertIn('empty string or array is present',text)

    def test_legacy_literal_values_and_complex_fallbacks(self):
        case=self.case({});registry=OptionRegistry()
        d=self.decision('CHOICE','/x',role='literal_choice',options=[{'serialized_json':'false'},{'serialized_json':'0'},{'serialized_json':'null'}])
        result=lower_decision(case,d,registry)
        self.assertEqual([o.value for o in result.question.options],[False,0,None])
        count=lower_decision(case,self.decision('COUNT','/x',min_count=1,max_count=10),registry)
        self.assertIn('complex collection',count.question.field.description)
        presence=lower_decision(case,self.decision('PRESENCE','/x',options=['omit','include']),registry)
        self.assertIn('complex field',presence.question.field.description)

    def test_reference_is_not_accessed(self):
        class Guarded(dict):
            def get(self,key,*args):
                if key in ('reference','expected'):raise AssertionError('Reference accessed')
                return super().get(key,*args)
            def __getitem__(self,key):
                if key in ('reference','expected'):raise AssertionError('Reference accessed')
                return super().__getitem__(key)
        case=Guarded(self.case({}));case['reference']='SECRET'
        result=lower_decision(case,self.decision('VALUE','/x'),OptionRegistry())
        self.assertNotIn('SECRET',render_question(result.question)['content'])

    def test_decimal_exact_and_user_ack(self):
        number=Decimal('0.12345678901234567890123456789')
        case=self.case({'minimum':number})
        result=lower_decision(case,self.decision('CHOICE','',role='literal_choice',options=[{'serialized_json':str(number)}]),OptionRegistry())
        self.assertIn(str(number),render_question(result.question)['content'])
        self.assertIn(str(number),build_context('task','',case['schema'])[1]['content'])
        self.assertEqual(acknowledge_choice(result.question,0)['role'],'user')

    def test_compact_native_constraints_do_not_hide_source_bounds_or_item_enums(self):
        for local, native in [
            ({'type':'number','minimum':Decimal('0.01'),'maximum':10}, {'type':'number'}),
            ({'type':'array','items':{'enum':['a','b']},'uniqueItems':True}, {'type':'array'})]:
            case=self.case({'type':'object','properties':{'x':local}})
            result=lower_decision(case,self.decision('OPTIONAL_VALUE','/x',schema_constraints=native),OptionRegistry())
            self.assertEqual(result.question.field.restrictions['schema'],native)
            self.assertEqual(result.question.field.restrictions['source_schema'],local)
        same=lower_decision(self.case({'type':'number'}),self.decision('VALUE','',schema_constraints={'type':'number'}),OptionRegistry())
        self.assertNotIn('source_schema',same.question.field.restrictions)

    def test_ancestor_references_array_tuple_and_escaped_name(self):
        schema={'type':'object','properties':{'rows':{'$ref':'#/$defs/rows'}}, '$defs':{
            'rows':{'type':'array','prefixItems':[{'$ref':'#/$defs/record'}],
                    'items':{'$ref':'#/$defs/record'}},
            'record':{'type':'object','properties':{'a/b~c':{'type':'string','description':'Exact field description'}}}}}
        for index in (0, 3):
            d=self.decision('OPTIONAL_VALUE',f'/rows/{index}/a~1b~0c',schema_constraints={'type':'string'})
            result=lower_decision(self.case(schema),d,OptionRegistry())
            self.assertEqual(result.question.field.description,'Exact field description')
            self.assertEqual(result.mask_decision,d)

    def test_reference_siblings_are_not_assertion_merged(self):
        leaf={'$ref':'#/$defs/value','description':'Use this field description','maxLength':5}
        schema={'properties':{'x':leaf},'$defs':{'value':{'type':'string','minLength':2,'description':'Target description'}}}
        result=lower_decision(self.case(schema),self.decision('OPTIONAL_VALUE','/x',schema_constraints={'type':'string'}),OptionRegistry())
        self.assertEqual(result.question.field.description,'Use this field description')
        self.assertEqual(result.question.field.restrictions['source_schema'],leaf)
        self.assertNotIn('source_reference_targets',result.question.field.restrictions)

    def test_selected_branch_ancestor_refs_keep_resolution_root(self):
        schema={'properties':{'group':{'properties':{'x':{'description':'Unselected'}}}},
                '$defs':{'record':{'properties':{'x':{'description':'Original root definition','type':'string'}}}}}
        d=self.decision('OPTIONAL_VALUE','/group/x',schema_constraints={'type':'string'})
        d['committed']={'/group/@schema':{'schema_json':json.dumps({'$ref':'#/$defs/record'})}}
        result=lower_decision(self.case(schema),d,OptionRegistry())
        self.assertEqual(result.question.field.description,'Original root definition')
        branch={'$ref':'#/$defs/record','$defs':{'record':{'properties':{'x':{'description':'Selected local definition'}}}}}
        d['committed']['/group/@schema']['schema_json']=json.dumps(branch)
        result=lower_decision(self.case(schema),d,OptionRegistry())
        self.assertEqual(result.question.field.description,'Selected local definition')

    def test_unresolved_and_conflicting_reference_paths_do_not_guess(self):
        for ref in ('#/$defs/missing','https://example.org/schema'):
            schema={'properties':{'group':{'$ref':ref}}}
            result=lower_decision(self.case(schema),self.decision('MAP_VALUE','/group/x',schema_constraints={'type':'object'}),OptionRegistry())
            self.assertEqual(result.question.field.description,'')
        schema={'properties':{'group':{'$ref':'#/$defs/group','properties':{'x':{'description':'Sibling'}}}},
                '$defs':{'group':{'properties':{'x':{'description':'Target'}}}}}
        result=lower_decision(self.case(schema),self.decision('VALUE','/group/x',schema_constraints={'type':'string'}),OptionRegistry())
        # Existing projection remains available; no fabricated merged schema.
        self.assertNotIn('source_reference_targets',result.question.field.restrictions)

    def test_compound_reference_target_not_repeated_in_question(self):
        target={'type':'object','description':'Resource metadata.',
                'properties':{'unneeded_'+str(i):{'type':'string'} for i in range(200)}}
        schema={'properties':{'metadata':{'$ref':'#/$defs/metadata'}},'$defs':{'metadata':target}}
        for kind in ('PRESENCE','CHOICE'):
            d=self.decision(kind,'/metadata',options=['omit','include'])
            result=lower_decision(self.case(schema),d,OptionRegistry())
            text=render_question(result.question)['content']
            self.assertNotIn('unneeded_',text)
            self.assertNotIn('source_reference_targets',text)
        result=lower_decision(self.case(schema),self.decision('CHOICE','',options=['a','b']),OptionRegistry())
        # The repair must not introduce a second full root schema.
        self.assertNotIn('source_reference_targets',render_question(result.question)['content'])

    def test_nonreference_role_projection_is_unchanged_and_cycles_stop(self):
        schema={'type':'object','properties':{'known':{'type':'string'}}}
        d=self.decision('VALUE','',role='additional_properties',excluded_keys=['known'],
                        schema_constraints={'type':'object','additionalProperties':{'type':'number'}})
        result=lower_decision(self.case(schema),d,OptionRegistry())
        self.assertNotIn('source_schema',result.question.field.restrictions)
        cycle={'properties':{'group':{'$ref':'#/$defs/loop'}},'$defs':{'loop':{'$ref':'#/$defs/loop'}}}
        result=lower_decision(self.case(cycle),self.decision('VALUE','/group/x',schema_constraints={'type':'string'}),OptionRegistry())
        self.assertEqual(result.question.field.description,'')

    def test_saved_benchson_map_requests_restore_descriptions_without_answers(self):
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]/'experiments/results/20261129_original60_semantic_maps/evaluations'
        for task in ('B-kb_159_Normalized','B-kb_859_Normalized'):
            path=root/(task+'.json')
            if not path.exists():
                self.skipTest('Saved scalar-map diagnostic cohort is not available')
            saved=json.loads(path.read_text())
            case=self.case(saved['schema'])
            seen=set()
            for trace in saved['generation']['trace']:
                decision=trace['decision']
                if decision['kind']=='MAP_VALUE' and decision['path'].endswith(('/annotations','/labels')):
                    result=lower_decision(case,decision,OptionRegistry())
                    field=decision['path'].rsplit('/',1)[1]
                    self.assertIn('Annotations' if field=='annotations' else 'Map of string keys',result.question.field.description)
                    self.assertEqual(result.mask_decision,decision)
                    seen.add(field)
            self.assertEqual(seen,{'annotations','labels'})

    def test_only_recovered_description_uses_leading_sentence(self):
        description='Map of field values. Additional details remain available.'
        schema={'properties':{'group':{'$ref':'#/$defs/group'},'direct':{'type':'string','description':description}},
                '$defs':{'group':{'properties':{'x':{'type':'string','description':description}}}}}
        d=self.decision('VALUE','/group/x',schema_constraints={'type':'string'})
        result=lower_decision(self.case(schema),d,OptionRegistry())
        self.assertEqual(result.question.field.description,'Map of field values.')
        self.assertEqual(result.mask_decision,d)
        self.assertNotIn('source_schema',result.question.field.restrictions)
        direct=lower_decision(self.case(schema),self.decision('VALUE','/direct',schema_constraints={'type':'string'}),OptionRegistry())
        self.assertEqual(direct.question.field.description,description)
        context=build_context('task','source',schema)
        self.assertIn(description,context[1]['content'])

    def test_leading_sentence_dotted_ids_abbreviations_and_paragraphs(self):
        from implementation.semantic_question_lowering import _leading_description
        for text, expected in [
            ('Version v1.2 is accepted. More details.', 'Version v1.2 is accepted.'),
            ('Use e.g. JSON values. More details.', 'Use e.g. JSON values.'),
            ('Ask Dr. Smith. More details.', 'Ask Dr. Smith.'),
            ('Leading paragraph without punctuation\n\nSecond paragraph.', 'Leading paragraph without punctuation'),
            ('First line\ncontinues here. More details.', 'First line\ncontinues here.'),
            ('What value? Return it.', 'What value?')]:
            self.assertEqual(_leading_description(text),expected)

    def test_unknown_native_kind_explicit(self):
        with self.assertRaisesRegex(ValueError,'UNSUPPORTED_SEMANTIC_DECISION'):
            lower_decision(self.case({}),self.decision('MYSTERY',''),OptionRegistry())


if __name__=='__main__':unittest.main()
