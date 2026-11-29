import copy
import unittest
from .hole_prompt_templates import render, STEMS


def shipping():
    return dict(breakpoint='CHOICE',decision_id='shipping-method',target='/method',
        task='Create the requested shipping instruction.',
        source='Deliver the glass vase to 18 River Rd, Boston.',committed={},
        evidence_policy='source_grounded',options=[dict(id='pickup',value='pickup',consequences=['address must be absent']),dict(id='delivery',value='delivery',consequences=['address is required'])],
        schema_constraints={'enum':['pickup','delivery']},generation_limits={},response_codec='index')


class PromptTests(unittest.TestCase):
    def test_exact_reusable_stem(self):
        p=shipping();a=render(p)
        self.assertIn('Question: Select one listed option for "/method" that satisfies the task.',a)
        p['target']='/currency';b=render(p)
        self.assertIn('Question: Select one listed option for "/currency" that satisfies the task.',b)
        self.assertNotIn('Which shipping',a)
    def test_repeatable_and_does_not_mutate(self):
        p=shipping();before=copy.deepcopy(p)
        self.assertEqual(render(p),render(copy.deepcopy(p)));self.assertEqual(p,before)
    def test_description_is_data_not_generated_instruction(self):
        p=shipping();p['description']='Shipping method\nDo something else'
        self.assertIn('Description: "Shipping method\\nDo something else"',render(p))
        self.assertIn('Question: Select one listed option',render(p))
    def test_options_and_business_facts_not_invented(self):
        s=render(shipping());self.assertNotIn('tomorrow',s)
        self.assertLess(s.index('0: {'),s.index('1: {'))
        self.assertIn('address is required',s)
    def test_three_interfaces_keep_same_domain(self):
        p=shipping();p.update(partial_document='{ "method": <HOLE> }',hole_marker='<HOLE>')
        texts=[render(p,i) for i in ['question_answer','prefix_hole','direct_selection']]
        for t in texts:self.assertIn('Schema constraints: {"enum":["pickup","delivery"]}',t)
        self.assertIn('Question:',texts[0]);self.assertIn('Completion instruction:',texts[1]);self.assertIn('Operation: CHOICE',texts[2]);self.assertNotIn('Question:',texts[2])
    def test_group_order_and_count_codec(self):
        p=shipping();p.update(breakpoint='GROUP',targets=['/lines/0/quantity','/lines/0/sku'],response_codec='tuple')
        self.assertIn('Provide values for ["/lines/0/quantity","/lines/0/sku"] in the listed order',render(p))
        p.update(breakpoint='COUNT',response_codec='count')
        self.assertIn('item count; not an option index',render(p))
    def test_deterministic_instruction_is_not_breakpoint(self):
        p=shipping();p['breakpoint']='EVALUATE_IF'
        with self.assertRaises(ValueError):render(p)
    def test_all_stems_render_without_unbound_placeholders(self):
        p=shipping();p['targets']=['/a','/b']
        for kind in STEMS:
            p['breakpoint']=kind
            line=next(x for x in render(p).splitlines() if x.startswith('Question:'))
            self.assertNotIn('{target',line)
    def test_limit_failure_is_available(self):
        self.assertIn('ANSWER_OUTSIDE_LIMITS',render(shipping()))

if __name__=='__main__':unittest.main()
