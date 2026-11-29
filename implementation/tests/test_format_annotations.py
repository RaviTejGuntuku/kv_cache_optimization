"""Explicit annotation-only format policy in supported dialect adapters."""
import unittest
from implementation.tests import test_finite as finite
from implementation.probe_generation import probe
from implementation.schema_validation import validator_for

class FormatAnnotations(unittest.TestCase):
    setUp=finite.Pipeline.setUp
    call=finite.Pipeline.call
    compile=finite.Pipeline.compile

    def test_format_annotation_is_not_an_assertion(self):
        for uri in ['http://json-schema.org/draft-04/schema#','http://json-schema.org/draft-07/schema#','https://json-schema.org/draft/2020-12/schema']:
            for format_name in ['date-time','email','textarea','unknown-application-format']:
                schema={'$schema':uri,'type':'string','minLength':2,'format':format_name}
                result=self.compile(schema)
                self.assertEqual(result['status'],'compiled',result)
                self.assertEqual(result['artifact']['format_mode'],'annotation')
                self.assertEqual(result['artifact']['source_schema'],schema)
                for value in ['not a date or email','x',None]:
                    case=dict(id='format-annotation',schema=schema,task='',source='',max_output_bytes=100)
                    self.assertEqual(probe(case,value)['accepted_value'],validator_for(schema).is_valid(value))

    def test_invalid_attribute_and_opaque_instance_payload(self):
        for uri in ['http://json-schema.org/draft-04/schema#','http://json-schema.org/draft-07/schema#','https://json-schema.org/draft/2020-12/schema']:
            self.assertEqual(self.compile({'$schema':uri,'format':4})['code'],'INVALID_SCHEMA')
            schema={'$schema':uri,'enum':[{'format':4}]}
            self.assertEqual(self.call(finite.RUNTIME,self.compile(schema)['artifact'],[])['value'],{'format':4})

    def test_assertion_vocabulary_is_not_silently_downgraded(self):
        schema={'$schema':'https://json-schema.org/draft/2020-12/schema',
                '$vocabulary':{'https://json-schema.org/draft/2020-12/vocab/format-assertion':True},
                'type':'string','format':'email'}
        self.assertEqual(self.compile(schema)['status'],'error')
