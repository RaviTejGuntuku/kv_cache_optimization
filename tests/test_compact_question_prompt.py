import unittest
from implementation.compact_question_prompt import render_question, render_ack, build_messages, rendered_content_bytes
from implementation.semantic_question_prompt import Question,Field,Option,Kind

class CompactQuestionTests(unittest.TestCase):
    def test_all_kinds_deterministic(self):
        for kind in Kind:
            q=Question(kind,Field('/a'),options=(Option('x',7,'yes'),) if kind==Kind.CATEGORY else (),group_fields=(Field('/a/b',optional=True),) if kind==Kind.GROUP else ())
            self.assertEqual(render_question(q),render_question(q))
            self.assertIn('Answer:',render_question(q)['content'])
    def test_stable_options_and_literal_contract(self):
        options=(Option('a',8,'red'),Option('b',2,'blue'))
        q=Question(Kind.CATEGORY,Field('/color'),options)
        self.assertIn('8: "red"\n2: "blue"',render_question(q)['content'])
        self.assertIn('blue',render_ack(q,2)['content'])
        with self.assertRaises(ValueError):render_ack(q,0)
        self.assertIn('exact JSON value',render_question(Question(Kind.CATEGORY,Field('/c'),options,choice_encoding='literal'))['content'])
    def test_dedup_without_dropping_unavailable_values(self):
        q=Question(Kind.VALUE,Field('/key',restrictions={'schema':{'type':'string'},'source_schema':{'type':'string'},'domain_restrictions':[{'blocked_keys':['x','y']},{'excluded_json_wires':['"x"','"z"']}]}))
        text=render_question(q)['content']
        self.assertEqual(text.count('value type: string'),1)
        self.assertIn('Unavailable values/keys: "x", "y", "z"',text)
    def test_independent_no_history_and_explicit_dependencies(self):
        initial=[dict(role='user',content='SOURCE')];q=Question(Kind.VALUE,Field('/a'))
        result=build_messages(initial,q,accepted_state=[('/choice','air')])
        self.assertEqual(initial,[dict(role='user',content='SOURCE')])
        self.assertEqual(result[0]['content'].count('SOURCE'),1)
        self.assertIn('/choice: "air"',result[0]['content'])
        self.assertEqual(rendered_content_bytes(result),len(result[0]['content'].encode()))
        with self.assertRaises(ValueError):build_messages(initial,q,history=[{'role':'assistant','content':'old'}])
    def test_sequential_and_long_values_never_truncated(self):
        q=Question(Kind.VALUE,Field('/long'));value='雪'*10000
        r=build_messages([],q,mode='sequential',history=[dict(role='assistant',content='old')],accepted_state=[('/x',value)])
        self.assertEqual(r[0]['content'],'old');self.assertIn(value,r[-1]['content'])
        self.assertGreater(rendered_content_bytes(r),30000)

if __name__=='__main__':unittest.main()
