"""Admission must precede generation and preserve the original v3 token sequence."""
import ast
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from implementation.context_admission import ByteChatTokenizer, ContextAdmissionError
from implementation.prepared_schema import PreparedSchema
from implementation.tests.test_literal_choice_prompt import BUNDLE
from implementation.tests.test_semantic_question_generation import ScriptedAnswers
from implementation.tests.test_context_admission import ResistantAnswers


def conditional_instructions(choice):
    if choice:
        return 'first branch instruction'
    else:
        return 'second branch instruction'


def conditional_expression(choice):
    return 'longer instruction' if choice else 'short'


class PreservedAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.vocab=Path(self.tmp.name)/'vocab.json'
        self.vocab.write_text(json.dumps(dict(vocabulary=[[i] for i in range(256)]+[[]],eos_id=256)))
        self.tokenizer=ByteChatTokenizer()

    def prepare(self,schema):
        handle=PreparedSchema.prepare(schema,self.vocab,self.tokenizer,257,measure_mass=False,
            completion_policy=dict(max_value_bytes=16,max_items=3,max_properties=3,max_key_bytes=8))
        self.addCleanup(handle.close);return handle

    def certificate(self,handle,limit=10**15):
        return handle.preflight_context('Extract the supplied values.',context_limit=limit,
            mode='preserve',template_bundle=BUNDLE)

    def generate(self,handle,session,mode):
        return handle.generate_semantic(session,'Extract the supplied values.',schema_context='omit',
            template_bundle=BUNDLE,context_mode=mode)

    def test_prepared_envelope_matches_fresh_and_keeps_request_state_separate(self):
        from implementation.preserved_context_admission import PreservedPromptAdmission
        h=self.prepare(dict(type='array',items=dict(enum=['雪','x']),maxItems=3))
        path=Path(self.tmp.name)/'prepared.json';h.save(path)
        loaded=PreparedSchema.load(path,self.vocab,self.tokenizer,257)
        self.addCleanup(loaded.close)
        for handle in (h,loaded):
            for source in ('', '雪 '+('__PRESERVED_CONTEXT_QUESTION__ '*10)):
                case=dict(handle._prepared['case'],task='Extract.',source=source)
                args=(handle._masks.artifact,handle._masks.manifest['semantic_index_capacity'],
                      case,self.tokenizer,10**15)
                expected=PreservedPromptAdmission(*args,template_bundle=BUNDLE).certificate
                with patch('implementation.preserved_context_admission.PreparedPromptEnvelope',
                           side_effect=AssertionError('runtime schema/profile reconstruction')):
                    actual=handle.preflight_context('Extract.',source,context_limit=10**15,
                        mode='preserve',template_bundle=BUNDLE)
                    first=PreservedPromptAdmission(*args,template_bundle=BUNDLE,
                        _envelope=handle._preserved_envelope)
                    second=PreservedPromptAdmission(*args,template_bundle=BUNDLE,
                        _envelope=handle._preserved_envelope)
                self.assertEqual(expected,actual)
                self.assertEqual(expected,first.certificate)
                first.check_call([],1)
                self.assertEqual(second.calls,0)
                first.certificate['per_hole_bounds'].clear()
                self.assertEqual(expected,second.certificate)
                with self.assertRaises(ContextAdmissionError) as caught:
                    handle.preflight_context('Extract.',source,context_limit=actual['required_context_tokens'],
                        mode='preserve',template_bundle=BUNDLE)
                self.assertEqual(caught.exception.certificate['status'],'rejected')
        with patch('implementation.preserved_context_admission.PreparedPromptEnvelope',
                   side_effect=AssertionError('runtime schema/profile reconstruction')):
            for handle in (h,loaded):
                session=ScriptedAnswers(self.tokenizer,['[]']);session.context=10**15
                self.assertTrue(self.generate(handle,session,'preserve')['schema_valid'])

    def test_static_envelope_uses_maximum_of_exclusive_branches(self):
        from implementation.preserved_context_admission import fixed_text
        for function in (conditional_instructions,conditional_expression):
            old=sum(len(n.value.encode())+1 for n in ast.walk(ast.parse(inspect.getsource(function)))
                    if isinstance(n,ast.Constant) and isinstance(n.value,str))
            bound=fixed_text(function)
            self.assertLess(bound,old)
            for choice in (False,True):
                self.assertGreaterEqual(bound,len(function(choice).encode()))

    def test_exact_boundary_rejects_before_native_or_model(self):
        h=self.prepare(dict(type='array',items=dict(type='string'),minItems=2,maxItems=2))
        cert=self.certificate(h);needed=cert['required_context_tokens']
        for limit in (1,needed-1,needed):
            session=ScriptedAnswers(self.tokenizer,[]);session.context=limit
            with patch('implementation.semantic_question_generation.RuntimeSession') as native:
                with self.assertRaises(ContextAdmissionError) as raised:self.generate(h,session,'preserve')
                native.assert_not_called()
            self.assertEqual(session.calls,[])
            self.assertEqual(raised.exception.certificate['required_context_tokens'],needed)

    def test_prompt_tokens_masks_answers_and_acknowledgments_are_unchanged(self):
        schemas_answers=[
            ({'type':'number','minimum':0,'maximum':10},['2']),
            ({'type':'object','properties':{'é/☃':{'type':'string','minLength':3,'maxLength':8}},'required':['é/☃'],'additionalProperties':False},['"雪abc"']),
            ({'type':'object','additionalProperties':False,'properties':{'a':{'enum':['x','y']},'b':{'enum':['r','s']}},'required':['a','b']},['"x"','"r"']),
            ({'type':'array','items':{'type':'object','properties':{'x':{'type':'string','maxLength':3}},'required':['x'],'additionalProperties':False},'minItems':2,'maxItems':2,'uniqueItems':True},['"a"','"b"']),
            ({'type':'object','additionalProperties':{'type':'string'}},['1','"key"','"v"','0']),
        ]
        for schema,answers in schemas_answers:
            h=self.prepare(schema);cert=self.certificate(h);results=[];calls=[]
            for mode in (None,'preserve'):
                session=ScriptedAnswers(self.tokenizer,answers);session.context=cert['required_context_tokens']+1
                result=self.generate(h,session,mode);results.append(result)
                calls.append([(c['input_ids'],c['output_ids'],c['mask_metrics']) for c in session.calls])
            self.assertEqual(calls[0],calls[1]);self.assertEqual(results[0]['output'],results[1]['output'])
            self.assertTrue(results[1]['schema_valid'])
            for row in results[1]['trace']:
                bounds=[r for r in cert['per_hole_bounds'] if r['kind']==row['decision']['kind']]
                self.assertLessEqual(len(row['question'].encode()),max(r['question_max_bytes']+r['acknowledgment_max_bytes'] for r in bounds))
                self.assertTrue(row['context_budget']['full_hole_reservation'])

    def test_static_scalar_record_is_not_charged_for_every_renderer_branch(self):
        schema=dict(type='object',properties={f'value{i}':dict(type='string',maxLength=4)
                    for i in range(12)},required=[f'value{i}' for i in range(12)],additionalProperties=False)
        handle=self.prepare(schema)
        certificate=self.certificate(handle,limit=10000)
        self.assertEqual(certificate['maximum_holes'],12)
        self.assertTrue(all(r['question_bound_kind']=='rendered-static' for r in certificate['per_hole_bounds']))
        self.assertLess(max(r['question_max_bytes'] for r in certificate['per_hole_bounds']),500)
        session=ResistantAnswers(self.tokenizer);session.context=10000
        self.assertTrue(self.generate(handle,session,'preserve')['schema_valid'])

    def test_static_questions_cover_actual_native_metadata_and_choice_encodings(self):
        cases=[
            (dict(type='number',minimum=-2,maximum=2,multipleOf=0.25),['1.25']),
            (dict(type='object',properties={'n':dict(type='number',minimum=0,maximum=2)},additionalProperties=False),['1']),
            (dict(enum=['finish object','add field','other']),['"other"']),
            (dict(enum=[False,None,'yes']),['0']),
            (dict(type='array',items=dict(type='number',minimum=0,maximum=2),maxItems=3),['[1,2]']),
            (dict(type='object',properties={'雪/~':dict(type='string',maxLength=3,description='Quoted “text”. '+('x'*500))},required=['雪/~'],additionalProperties=False),['"雪"']),
            (dict(type='object',properties={'record':dict(type='object',properties={'v':dict(type='string',maxLength=3)},required=['v'],additionalProperties=False)},additionalProperties=False),['1','"x"']),
        ]
        for schema,answers in cases:
            with self.subTest(schema=schema):
                h=self.prepare(schema);cert=self.certificate(h)
                session=ScriptedAnswers(self.tokenizer,answers);session.context=cert['required_context_tokens']+1
                result=self.generate(h,session,'preserve')
                self.assertTrue(result['schema_valid'])
                previous_ack=0
                for row in result['trace']:
                    candidates=[r for r in cert['per_hole_bounds'] if r['kind']==row['decision']['kind'] and r['path']==row['decision']['path']]
                    self.assertTrue(candidates)
                    self.assertTrue(all(r['question_bound_kind']=='rendered-static' for r in candidates))
                    self.assertLessEqual(len(row['question'].encode()),max(r['question_max_bytes'] for r in candidates)+previous_ack)
                    previous_ack=max(r['acknowledgment_max_bytes'] for r in candidates)

    def test_bounded_record_array_questions_cover_all_indices_and_reference_items(self):
        record=dict(type='object',properties={'v':dict(type='string',maxLength=3)},
                    required=['v'],additionalProperties=False)
        for item in (record,{'$ref':'#/$defs/record'}):
            schema=dict(type='array',items=item,maxItems=3)
            schema['$defs']={'record':record}
            h=self.prepare(schema);cert=self.certificate(h)
            self.assertTrue(all(r['question_bound_kind']=='rendered-static' for r in cert['per_hole_bounds']))
            session=ScriptedAnswers(self.tokenizer,['3','"a"','"b"','"c"'])
            session.context=cert['required_context_tokens']+1
            result=self.generate(h,session,'preserve')
            self.assertTrue(result['schema_valid'])
            for row in result['trace']:
                bounds=[r for r in cert['per_hole_bounds'] if r['kind']==row['decision']['kind']]
                self.assertLessEqual(len(row['question'].encode()),max(r['question_max_bytes'] for r in bounds),repr(row))

    def test_dynamic_metadata_keeps_generic_fallback(self):
        for schema in [dict(type='object',additionalProperties=dict(type='string'))]:
            h=self.prepare(schema);cert=self.certificate(h)
            self.assertTrue(all(r['question_bound_kind']=='generic' for r in cert['per_hole_bounds']))

    def test_root_branch_choices_and_scalar_children_use_static_bounds(self):
        h=self.prepare(dict(anyOf=[dict(type='string',maxLength=3),dict(type='integer',minimum=0,maximum=3)]))
        cert=self.certificate(h)
        self.assertTrue(any(r['kind']=='CHOICE' and r['question_bound_kind']=='rendered-static' for r in cert['per_hole_bounds']))
        self.assertTrue(any(r['kind']=='VALUE' and r['question_bound_kind']=='rendered-static' for r in cert['per_hole_bounds']))
        session=ResistantAnswers(self.tokenizer);session.context=cert['required_context_tokens']+1
        result=self.generate(h,session,'preserve')
        self.assertTrue(result['schema_valid'])


    def test_shared_procedure_does_not_reuse_one_source_path_envelope(self):
        schema=dict(type='object',properties={
            'a':dict(type='number',minimum=0,maximum=100,description='First source value.'),
            'b':dict(type='number',minimum=0,maximum=100,description='Second source value. '+('long '*200)),
            'c':dict(type='string',maxLength=3)},required=['a','b','c'],additionalProperties=False)
        h=self.prepare(schema);cert=self.certificate(h)
        self.assertTrue(any(r['question_bound_kind']=='rendered-static' for r in cert['per_hole_bounds']))
        session=ScriptedAnswers(self.tokenizer,['1','1','"x"']);session.context=cert['required_context_tokens']+1
        result=self.generate(h,session,'preserve')
        self.assertTrue(result['schema_valid'])
        for row in result['trace']:
            bounds=[r for r in cert['per_hole_bounds'] if r['kind']==row['decision']['kind']]
            self.assertLessEqual(len(row['question'].encode()),max(r['question_max_bytes'] for r in bounds))

    def test_eos_resistant_answers_fit_admitted_context(self):
        h=self.prepare({'type':'string'});cert=self.certificate(h)
        session=ResistantAnswers(self.tokenizer);session.context=cert['required_context_tokens']+1
        result=self.generate(h,session,'preserve')
        self.assertTrue(result['schema_valid'])
        self.assertLessEqual(len(session.calls),cert['maximum_holes'])


if __name__=='__main__':unittest.main()
