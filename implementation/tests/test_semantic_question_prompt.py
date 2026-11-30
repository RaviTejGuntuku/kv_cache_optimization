"""Pure backend contract: semantic scope, stable alternatives, no source rewriting."""
import json
import unittest
from implementation.semantic_question_prompt import (
    Field, Kind, Option, Question, acknowledge_choice, build_context, render_question,
)


class SemanticQuestionPromptTests(unittest.TestCase):
    def test_context_preserves_original_instructions_as_quoted_data(self):
        task = 'Output the entire JSON document.\n  Keep this text. '
        source = 'SOURCE: loft_cohort is Brighton-Valley-2026.\n'
        schema = {'type':'object'}
        messages = build_context(task, source, schema)
        self.assertEqual([m['role'] for m in messages], ['system', 'user'])
        self.assertEqual(json.loads(messages[1]['content'])['request_data'],
                         dict(task=task, source=source, schema=schema))
        self.assertIn('do not govern your reply scope', messages[0]['content'])
        self.assertEqual(messages[1]['content'].count('Brighton-Valley-2026'), 1)
        self.assertEqual(messages, build_context(task, source, schema))

    def test_embedded_schema_is_not_added_twice(self):
        schema = {'type':'object','properties':{'x':{'type':'string'}}}
        task = 'Original instructions\n' + json.dumps(schema, indent=2)
        data = json.loads(build_context(task, '', schema)[1]['content'])['request_data']
        self.assertEqual(data, dict(task=task, source=''))

    def test_category_indices_survive_filtering_and_acknowledge_semantic_value(self):
        options = (Option('radiocarbon', 3, 'radiocarbon'), Option('paleomagnetism', 8, 'paleomagnetism'))
        packet = Question(Kind.CATEGORY, Field('/dating_methods/1'), options=options)
        prompt = render_question(packet)
        self.assertIn('"index":3', prompt['content'])
        self.assertIn('"index":8', prompt['content'])
        self.assertNotIn('"index":0', prompt['content'])
        ack = json.loads(acknowledge_choice(packet, 8)['content'])['resolved_choice']
        self.assertEqual(ack, dict(path='/dating_methods/1',id='paleomagnetism',index=8,value='paleomagnetism'))
        for invalid in (0, True, '8'):
            with self.assertRaises(ValueError): acknowledge_choice(packet, invalid)

    def test_literal_category_distinguishes_false_zero_and_null(self):
        packet = Question(Kind.CATEGORY, Field('/choice'),
                          options=(Option('false',0,False),Option('zero',1,0),Option('null',2,None)),
                          choice_encoding='literal')
        for value, name in [(False,'false'),(0,'zero'),(None,'null')]:
            self.assertEqual(json.loads(acknowledge_choice(packet,value)['content'])['resolved_choice']['id'],name)
        self.assertIn('exact JSON literal',render_question(packet)['content'])

    def test_scalar_stem_requests_value_not_property_name(self):
        prompt = render_question(Question(Kind.VALUE, Field('/loft_cohort','The recorded loft cohort.')))
        self.assertIn('without an enclosing field-name object',prompt['content'])
        self.assertIn('The recorded loft cohort.',prompt['content'])

    def test_optional_value_separates_missing_from_explicit_values(self):
        packet = Question(Kind.OPTIONAL_VALUE, Field('/density',restrictions={'type':['number','null']}))
        prompt = render_question(packet)['content']
        self.assertIn('supported field value as JSON, without a wrapper',prompt)
        self.assertIn('{"missing":true}',prompt)
        self.assertIn('null, false, zero, or empty string or array is present',prompt)
        self.assertNotIn('"status"',prompt)
        self.assertIn('include source-supported information',prompt)

    def test_list_is_one_complete_answer_without_count_question(self):
        prompt = render_question(Question(Kind.SIMPLE_LIST, Field('/mitigation_actions')))
        self.assertIn('One complete JSON array',prompt['content'])
        self.assertIn('do not answer with a count',prompt['content'])
        self.assertNotIn('How many',prompt['content'])

    def test_group_is_only_the_compiler_supplied_paths_in_order(self):
        fields = (Field('/b'),Field('/a',optional=True))
        packet = Question(Kind.GROUP,Field('/'),group_fields=fields)
        prompt = render_question(packet)['content']
        data = json.loads(prompt.split('\n')[1])
        self.assertEqual([f['path'] for f in data['ordered_fields']],['/b','/a'])
        self.assertIn('Only optional fields may instead',prompt)
        self.assertEqual(render_question(packet),render_question(packet))

    def test_invalid_packets_rejected(self):
        bad = [lambda:Question(Kind.CATEGORY,Field('/')),
               lambda:Question(Kind.GROUP,Field('/')),
               lambda:Question(Kind.VALUE,Field('/'),group_fields=(Field('/a'),)),
               lambda:Question(Kind.CATEGORY,Field('/'),options=(Option('a',0,'a'),Option('b',0,'b'))),
               lambda:Question('value',Field('/'))]
        for make in bad:
            with self.assertRaises(ValueError): make()


if __name__ == '__main__': unittest.main()
