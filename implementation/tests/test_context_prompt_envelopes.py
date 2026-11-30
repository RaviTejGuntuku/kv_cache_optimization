"""Adversarial envelopes checked against actual compiler/native semantic events."""
from unittest.mock import patch
import unittest

from implementation.context_admission import ContextAdmission, ByteChatTokenizer, short_question, short_ack
from implementation.semantic_question_lowering import OptionRegistry, lower_decision
from implementation.run_semantic_tasks import parse_json
from implementation.prepared_schema import PreparedSchema
from implementation.tests import test_semantic_question_generation as fixtures


class NativePromptEnvelopeTests(fixtures.SemanticGenerationTests):
    def run_case(self, schema, answers, expected, **kwargs):
        captured=[]
        original=PreparedSchema.prepare
        def prepare(*a,**k):
            handle=original(*a,**k)
            captured.append((handle.artifact,handle.manifest['semantic_index_capacity']))
            return handle
        with patch.object(PreparedSchema,'prepare',side_effect=prepare):
            result,session=super().run_case(schema,answers,expected,**kwargs)
        case=dict(schema=schema,task='Extract the supplied record. Produce JSON.',source='SOURCE MUST REMAIN IN CONTEXT')
        for mode in ('sequential','independent'):
            admission=ContextAdmission(*captured[0],case,ByteChatTokenizer(),10**12,mode=mode)
            registry=OptionRegistry();previous=None;ack=''
            for row,call in zip(result['trace'],session.calls):
                decision=row['decision'];lowered=lower_decision(case,decision,registry)
                question=short_question(case,decision,lowered)
                candidates=[r for r in admission.rows if r['kind']==decision['kind'] and
                            r['path_max_bytes']>=len(decision['path'].encode())]
                self.assertTrue(candidates,(decision,admission.rows))
                self.assertLessEqual(len(question.encode()),max(r['question_max_bytes'] for r in candidates))
                ids=admission.prompt_ids(ack+question,previous)
                admission.check_call(ids,row['hole_token_allowance'])
                previous=ids+call['output_ids'][:-1]
                ack=''
                if lowered.question.options and mode=='sequential':
                    ack=short_ack(decision,lowered,parse_json(row['wire']))
                    self.assertLessEqual(len(ack.encode()),max(r['acknowledgment_tokens'] for r in candidates))
        return result,session

    def test_escaped_unicode_keys_and_descriptions(self):
        key='line\n/tilde~雪'
        schema=dict(type='object',properties={key:dict(type='string',maxLength=4,
                    description='Use the source’s quoted value. '+('x'*800))},required=[key],additionalProperties=False)
        self.run_case(schema,['"雪"'],{key:'雪'})

    def test_complex_array_variable_count(self):
        item=dict(type='object',properties={'a':dict(type='string',maxLength=3)},required=['a'],additionalProperties=False)
        self.run_case(dict(type='array',items=item,minItems=1,maxItems=2),['2','"x"','"y"'],[{'a':'x'},{'a':'y'}])

    def test_dynamic_escaped_key_and_blocked_names(self):
        child=dict(type='object',properties={'v':dict(type='string',maxLength=2)},required=['v'],additionalProperties=False)
        schema=dict(type='object',additionalProperties=child)
        self.run_case(schema,['1','"a\\n~"','"x"','0'],{'a\n~':{'v':'x'}})

    def test_structured_matching_partition(self):
        child=dict(type='object',properties={'kind':dict(enum=['a','b']),'v':dict(type='integer',minimum=0,maximum=1)},
                   required=['kind','v'],additionalProperties=False)
        schema=dict(type='array',items=child,contains=dict(type='object',properties={'kind':dict(const='a')},required=['kind']),
                    minContains=1,maxContains=2,minItems=2,maxItems=2)
        self.run_case(schema,['0','0','0','1'],[{'kind':'b','v':0},{'kind':'a','v':1}])

    def test_grouped_matching_scalar_list(self):
        schema=dict(type='array',items=dict(type='integer',minimum=0,maximum=3),
                    contains=dict(const=2),minContains=1,maxContains=1,minItems=2,maxItems=2)
        self.run_case(schema,['[1,2]'],[1,2])


if __name__=='__main__':unittest.main()
