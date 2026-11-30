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

    def test_unknown_native_kind_explicit(self):
        with self.assertRaisesRegex(ValueError,'UNSUPPORTED_SEMANTIC_DECISION'):
            lower_decision(self.case({}),self.decision('MYSTERY',''),OptionRegistry())


if __name__=='__main__':unittest.main()
