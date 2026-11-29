"""Exact regular matching partitions, counts, ordering and reserved completion."""
import itertools
import unittest
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for
from implementation.run_semantic_tasks import prompt_packet
from implementation.model_prompt import matching_question


class RegularContainsTests(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def check(self,schema,values,budgets=(80,)):
        validator=validator_for(schema)
        for budget in budgets:
            for value in values:
                expected=validator.is_valid(value) and len(finite.canonical(value).encode())<=budget
                case=dict(id='regular-matches',schema=schema,task='',source='',max_output_bytes=budget)
                self.assertEqual(probe(case,value)['accepted_value'],expected,(schema,budget,value))

    def test_small_languages_every_count_and_order(self):
        values=[list(xs) for n in range(3) for xs in itertools.product(['a','b','aa','é'],repeat=n)]
        for low,high in [(0,0),(0,1),(1,1),(1,2),(2,2)]:
            schema={'type':'array','items':{'type':'string','pattern':'^[abé]+$','maxLength':2},
                    'contains':{'pattern':'^a'},'minContains':low,'maxContains':high,'maxItems':2}
            self.check(schema,values,(9,80))

    def test_empty_and_covering_partitions(self):
        base={'type':'array','items':{'type':'string','pattern':'^a+$'},'contains':{'pattern':'^z$'}}
        self.assertEqual(self.compile(base)['code'],'UNSATISFIABLE_SCHEMA')
        self.check(dict(base,minContains=0),[[],['a'],['aa','a'],['z']])
        self.check(dict(base,contains={'pattern':'a'},maxContains=1),[[],['a'],['aa'],['a','a']])
        self.assertEqual(self.compile(dict(base,contains={'pattern':'a'},maxContains=1,minItems=2))['code'],
                         'UNSATISFIABLE_SCHEMA')
        self.check(dict(base,contains={'type':'number'},minContains=0),[[],['a'],['aa','a']])

    def test_length_and_unicode_difference_with_budget_reservation(self):
        schema={'type':'array','items':{'type':'string'},'contains':{'minLength':2},
                'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        self.check(schema,[['aa',''],['','aa'],['😀é','a'],['é','😀é'],['a','b'],['aa','bb'],
                           ['a'*40,'']],(9,12,100))
        schema['contains']={'pattern':'^[a-z]+$'}
        self.check(schema,[['a','é'],['é','a'],['😀','a'],['a','b'],['','é']])

    def test_required_record_field_and_other_payloads(self):
        schema={'type':'array','items':{'type':'object','properties':{
                    'tag':{'type':'string'},'payload':{'type':'string'}},
                    'required':['tag','payload'],'additionalProperties':False},
                'contains':{'properties':{'tag':{'pattern':'^primary_'}},'required':['tag']},
                'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        self.check(schema,[[{'tag':'primary_a','payload':'one'},{'tag':'other','payload':'two'}],
                           [{'tag':'other','payload':'one'},{'tag':'primary_b','payload':'two'}],
                           [{'tag':'other','payload':'one'},{'tag':'other','payload':'two'}]],(200,))

    def test_handoff_describes_schema_predicate_and_rejects_bad_metadata(self):
        schema={'type':'array','items':{'type':'string'},'contains':{'pattern':'^a'},
                'minItems':2,'maxItems':2,'minContains':0,'maxContains':2}
        artifact=self.compile(schema)['artifact']
        decision=self.call(finite.RUNTIME,artifact,[])
        self.assertEqual(decision['role'],'contains_count')
        self.assertEqual(decision['matching_schema'],schema['contains'])
        self.assertNotIn('matching_values',decision)
        case=dict(id='matching',schema=schema,task='Return names',source='',max_output_bytes=100)
        question=matching_question(prompt_packet(case,decision,0))
        self.assertIn('How many',question);self.assertIn('^a',question)
        decision=self.call(finite.RUNTIME,artifact,[1])
        self.assertEqual(decision['role'],'contains_partition')
        question=matching_question(prompt_packet(case,decision,1))
        self.assertIn('satisfy this schema',question);self.assertNotIn('How many',question)
        artifact['plan']['matching_schema']=3
        self.assertEqual(self.call(finite.RUNTIME,artifact,[])['code'],'INVALID_ARTIFACT')

    def test_selected_predicate_reaches_value_prompts_in_every_interface(self):
        from implementation.model_prompt import render_prefix,render_compact,render_concise,render_conformance
        schema={'type':'array','items':{'type':'string'},'contains':{'pattern':'^a'},
                'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        artifact=self.compile(schema)['artifact']
        case=dict(id='selected-branch',schema=schema,task='Return a then b',source='',max_output_bytes=100)
        for answers,expected in [([1],{'pattern':'^a'}),([1,'a'],{'not':{'pattern':'^a'}})]:
            decision=self.call(finite.RUNTIME,artifact,answers)
            self.assertEqual(decision['kind'],'VALUE')
            self.assertEqual(decision['selected_contains_constraint'],expected)
            packet=prompt_packet(case,decision,len(answers))
            self.assertEqual(packet['domain_restrictions'][0]['selected_contains_constraint'],expected)
            for render in [render_prefix,render_compact,render_concise,render_conformance]:
                self.assertIn('selected_contains_constraint',render(packet))
                self.assertIn('^a',render(packet))
        self.assertEqual(self.call(finite.RUNTIME,artifact,[1,'a','b'])['value'],['a','b'])

    def test_selected_field_scope_does_not_leak_into_other_fields(self):
        schema={'type':'array','items':{'type':'object','properties':{
                    'tag/~':{'type':'string'},'payload':{'type':'string'}},
                    'required':['tag/~','payload'],'additionalProperties':False},
                'contains':{'properties':{'tag/~':{'pattern':'^primary_'}},'required':['tag/~']},
                'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        artifact=self.compile(schema)['artifact']
        decision=self.call(finite.RUNTIME,artifact,[1])
        self.assertEqual(decision['path'],'/0/tag~1~0')
        self.assertEqual(decision['selected_contains_constraint'],{'pattern':'^primary_'})
        decision=self.call(finite.RUNTIME,artifact,[1,'primary_a'])
        self.assertEqual(decision['path'],'/0/payload')
        self.assertNotIn('selected_contains_constraint',decision)

    def test_finite_value_choice_is_not_mistaken_for_partition_choice(self):
        schema={'type':'array','items':{'type':'string'},'contains':{'enum':['a','b']},
                'minItems':2,'maxItems':2,'minContains':1,'maxContains':1}
        decision=self.call(finite.RUNTIME,self.compile(schema)['artifact'],[1])
        self.assertEqual(decision['kind'],'CHOICE')
        self.assertEqual(decision['options'],['a','b'])
        self.assertEqual(decision['selected_contains_constraint'],{'enum':['a','b']})
        case=dict(id='finite-value',schema=schema,task='',source='',max_output_bytes=100)
        self.assertIsNone(matching_question(prompt_packet(case,decision,1)))
