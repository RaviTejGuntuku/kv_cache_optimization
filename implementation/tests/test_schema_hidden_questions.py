import json
import unittest
from implementation.semantic_question_prompt import Field,Kind,Option,Question,render_question,acknowledge_choice,build_context
from implementation.semantic_question_lowering import lower_decision,OptionRegistry


class HiddenSchemaQuestions(unittest.TestCase):
    def test_predicate_options_and_ack_are_textual_without_identity_changes(self):
        branch={'allOf':[{'properties':{'mode':{'const':'precision'}},'required':['mode']},
                         {'not':{'properties':{'score':{'maximum':0}}}}]}
        value={'schema_json':json.dumps(branch)}
        q=Question(Kind.CATEGORY,Field('/mode',restrictions={'schema':{'type':'string'}}),
                   options=(Option('stable:7',7,value),Option('stable:9',9,{'schema_json':'false'})))
        text=render_question(q,schema_context='omit')['content']
        self.assertIn('7:',text);self.assertIn('precision',text);self.assertIn('must not satisfy',text)
        self.assertNotIn('schema_json',text);self.assertNotIn('"properties"',text)
        ack=acknowledge_choice(q,7,schema_context='omit')['content']
        self.assertIn('accepted option 7',ack);self.assertNotIn('schema_json',ack)
        self.assertEqual(q.options[0].value,value)
        self.assertEqual(render_question(q),render_question(q,schema_context='include'))

    def test_lowered_mask_and_answer_contract_are_unchanged(self):
        schema={'type':'object','properties':{'x':{'type':'array','items':{'type':'string'},'uniqueItems':True}}}
        decision={'kind':'LIST_VALUE','path':'/x','committed':{},'schema_constraints':schema['properties']['x']}
        case=dict(id='cpu',schema=schema,task='',source='',max_output_bytes=4096)
        lowered=lower_decision(case,decision,OptionRegistry())
        text=render_question(lowered.question,schema_context='omit')['content']
        self.assertIn('all items must be distinct',text)
        self.assertIn('One complete JSON array',text)
        self.assertNotIn('"uniqueItems"',text)
        self.assertEqual(lowered.mask_decision,decision)

    def test_schema_in_compiler_description_is_also_translated(self):
        restrictions={'schema':{'type':'object','description':'Canonical constraints: '+json.dumps({'type':'object','properties':{'x':{'type':'string'}}})}}
        text=render_question(Question(Kind.VALUE,Field('/item',restrictions=restrictions)),schema_context='omit')['content']
        self.assertNotIn('"properties":',text)
        self.assertIn('field "x"',text)

    def test_no_schema_json_in_initial_or_local_prompts(self):
        schema={'type':'string','pattern':'^[AB]+$','minLength':1}
        context=build_context('Produce JSON. '+json.dumps(schema),'Source A.',schema,schema_context='omit')
        question=render_question(Question(Kind.VALUE,Field('/name',restrictions={'schema':schema})),schema_context='omit')
        text='\n'.join(m['content'] for m in context+[question])
        self.assertNotIn('"pattern"',text)
        self.assertNotIn('"minLength"',text)
        self.assertIn('regular expression',text)
        self.assertIn('^[AB]+$',text)
        self.assertIn('minimum character count',text)


if __name__=='__main__':unittest.main()
