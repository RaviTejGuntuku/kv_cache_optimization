import unittest
from experiments.analysis.headroom_regex_preflight import check, patterns


class RegexPreflightTests(unittest.TestCase):
    def test_schema_locations_only_and_pointer_escaping(self):
        schema={'const':{'pattern':'['},'examples':[{'pattern':'['}],
                'properties':{'pattern':{'type':'string','pattern':'^a$'}},
                'patternProperties':{'a/b~':{'pattern':'x'}}}
        self.assertEqual(list(patterns(schema)),[
            {'path':'#/properties/pattern/pattern','pattern':'^a$'},
            {'path':'#/patternProperties/a~1b~0','pattern':'a/b~'},
            {'path':'#/patternProperties/a~1b~0/pattern','pattern':'x'}])

    def test_unicode_incompatible_escape_is_diagnostic_not_instance_failure(self):
        tasks=[{'id':'bad','schema':{'type':'string','pattern':r'^\@$'}},
               {'id':'good','schema':{'type':'string','pattern':r'^[@]$'}}]
        report=check(tasks)
        self.assertEqual(report['affected_schema_count'],1)
        self.assertEqual(report['issues'][0]['task_id'],'bad')
        self.assertEqual(report['issues'][0]['status'],'oracle_regex_incompatible')
        self.assertEqual(tasks[0]['schema']['pattern'],r'^\@$')
