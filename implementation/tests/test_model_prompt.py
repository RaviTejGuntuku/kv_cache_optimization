import unittest
from implementation.model_prompt import render_compact,partial_document
from implementation.run_semantic_tasks import prompt_packet
from implementation.run_benchmark_tasks import scores_case

class ModelPromptTests(unittest.TestCase):
    def test_generic_array_target_and_value_only_instruction(self):
        case=scores_case();packet=prompt_packet(case,dict(kind='VALUE',path='/1/score',committed={},schema_constraints={'type':'number'},max_value_bytes=100),0)
        text=render_compact(packet)
        self.assertIn('second array item in source order',text)
        self.assertIn('field "score"',text)
        self.assertIn(case['task'],text)
        self.assertIn('Do not wrap it in an object',text)
        self.assertNotIn('script',packet);self.assertNotIn('reference',packet)

    def test_partial_json_preserves_arrays_and_numeric_object_keys(self):
        packet={'target':'/1/score','schema_constraints':{'document':{'type':'array'}},
                'committed':{'/@count':3,'/0':{'serialized_json':'{"score":1}'},'/1/role':{'serialized_json':'"member"'}}}
        self.assertEqual(partial_document(packet),[{'score':1},{'role':'member','score':'<CURRENT_HOLE>'}])
        packet={'target':'/record/0','schema_constraints':{'document':{'type':'object'}},'committed':{}}
        self.assertEqual(partial_document(packet),{'record':{'0':'<CURRENT_HOLE>'}})

    def test_extra_fields_keep_existing_context(self):
        from implementation.model_prompt import render_prefix
        case=dict(id='extra',schema={'type':'object','properties':{'id':{'type':'string'}}},task='Extract id x',source='',max_output_bytes=100)
        packet=prompt_packet(case,dict(kind='VALUE',path='',role='additional_properties',
            committed={'/id':{'serialized_json':'"x"'}},schema_constraints={'type':'object'},
            excluded_keys=['id'],max_value_bytes=90),1)
        rendered=render_prefix(packet)
        self.assertIn('"id":"x"',rendered)
        self.assertIn('ONLY those missing fields',rendered)
        self.assertNotIn('"<CURRENT_HOLE>"',rendered)

    def test_all_interfaces_preserve_exact_decimal_constraints(self):
        from decimal import Decimal
        from implementation.model_prompt import render_prefix,render_concise
        from implementation.run_semantic_tasks import exact_json
        from benchmarking.grammar_headroom.hole_prompt_templates import render
        schema=dict(type='number',minimum=Decimal('0.000000000000000000123'))
        case=dict(id='exact',schema=schema,task='Copy the measurement.',source='',max_output_bytes=100)
        packet=prompt_packet(case,dict(kind='VALUE',path='',committed={},schema_constraints=schema,max_value_bytes=100),0)
        for renderer in [render_prefix,render_concise,render_compact,lambda p:render(p,encoder=exact_json)]:
            self.assertIn('1.23E-19',renderer(packet))

    def test_extra_fields_question_and_local_record_context_across_interfaces(self):
        from implementation.model_prompt import render_prefix,render_concise,EXTRA_FIELDS_QUESTION
        schema={'type':'array','items':{'type':'object'}}
        case=dict(id='extras',schema=schema,task='Extract the records',source='',max_output_bytes=100)
        packet=prompt_packet(case,dict(kind='VALUE',path='/1',role='additional_properties',
            committed={'/0/id':{'serialized_json':'"first"'},'/1/id':{'serialized_json':'"second"'}},
            schema_constraints={'type':'object'},excluded_keys=['id'],max_value_bytes=90),1)
        for renderer in [render_prefix,render_concise,render_compact]:
            self.assertIn(EXTRA_FIELDS_QUESTION,renderer(packet))
        concise=render_concise(packet)
        self.assertIn('Other fields already chosen in this SAME record: {"id":"second"}',concise)
        self.assertNotIn('"first"',concise)

    def test_conformance_policy_is_explicit_and_preserves_original_context(self):
        from implementation.model_prompt import render_conformance
        from implementation.live_comparison import baseline_prompt
        case=scores_case()
        packet=prompt_packet(case,dict(kind='VALUE',path='/1/score',committed={},schema_constraints={'type':'number'},max_value_bytes=100),0)
        text=render_conformance(packet)
        self.assertIn(case['task'],text)
        self.assertIn('Semantic abstention is disabled',text)
        self.assertNotIn('!FAIL',text)
        task={'input':{'prompt_or_description':case['task']},'schema':case['schema']}
        self.assertIn('Semantic abstention is disabled',baseline_prompt(task,True))
        self.assertNotIn('Semantic abstention is disabled',baseline_prompt(task))

    def test_conformance_dynamic_key_roles_survive_packet_construction(self):
        from implementation.model_prompt import render_conformance
        case=dict(id='open',schema={'type':'object'},task='Create a builder named terrain',source='',max_output_bytes=100)
        for role,phrase in [('additional_field_presence','finish object'),
                            ('additional_field_key','NAME of the next requested field'),
                            ('json_type','not the containing document')]:
            packet=prompt_packet(case,dict(kind='CHOICE',path='/builder',role=role,
                committed={},schema_constraints={'type':'object'},options=[],blocked_keys=[],max_unconstrained_nesting=4,unconstrained_nesting=1),0)
            self.assertEqual(packet['hole_role'],role)
            self.assertIn(phrase,render_conformance(packet))
            self.assertIn('/builder',render_conformance(packet))

    def test_baseline_brevity_ablation_is_explicit_and_keeps_task(self):
        from implementation.live_comparison import baseline_prompt,BASELINE_BREVITY
        task=dict(input={'prompt_or_description':'Create a record for job 7'},schema={'type':'object'},reference={'secret':True})
        original=baseline_prompt(task,True)
        brief=baseline_prompt(task,True,True)
        self.assertNotIn(BASELINE_BREVITY,original)
        self.assertIn(BASELINE_BREVITY,brief)
        self.assertIn(task['input']['prompt_or_description'],brief)
        self.assertNotIn('secret',brief)

    def test_matching_count_and_partition_questions_are_distinct(self):
        from implementation.model_prompt import render_prefix,render_concise,render_conformance
        case=dict(id='matching',schema={'type':'array','items':{'type':'object'}},task='Choose records',source='',max_output_bytes=100)
        for field in [None,'name']:
            for role in ['contains_count','contains_partition']:
                decision=dict(kind='CHOICE',path='',role=role,committed={},matching_values=['primary'],
                              options=[{'matching_items':1}] if role=='contains_count' else [{'matches_contains':True}])
                if field:decision['matching_field']=field
                if role=='contains_count':decision['total_items']=2
                packet=prompt_packet(case,decision,0)
                for renderer in [render_prefix,render_compact,render_concise,render_conformance]:
                    question=next(line for line in renderer(packet).splitlines() if line.startswith('QUESTION:'))
                    self.assertEqual('How many' in question,role=='contains_count')
                    self.assertEqual('matches_contains' in question,role=='contains_partition')
                    self.assertEqual('field "name"' in question,field=='name')
                    self.assertIn('option index',question)
