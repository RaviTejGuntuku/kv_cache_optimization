import copy
import unittest
from implementation.model_prompt import render_conformance, render_conformance_local
from implementation.run_semantic_tasks import exact_json


class ConformanceLocalPrompt(unittest.TestCase):
    def packet(self):
        return dict(task='Extract facts exactly.\nDo not sort.', source='alpha = 3\nbeta = 4',
            target='/items/1/name', breakpoint='VALUE', response_codec='json_value',
            schema_constraints=dict(document={'type':'object','title':'Document title',
                'properties':{'items':{'type':'array','description':'Preserve source order',
                    'items':{'type':'object','properties':{'name':{'type':'string','description':'Official name'}}}}}},
                local={'type':'string','minLength':2}),
            description='Requested field description', generation_limits={'max_value_bytes':20},
            domain_restrictions=[{'excluded_keys':['earlier'],'instruction':'obsolete source policy'}],
            committed={'/items/@count':2, '/items/0/name':{'serialized_json':'"alpha"'},
                '/unrelated':{'serialized_json':'0.000000000000000000123'},
                '/items/1/@schema':{'schema_json':'{"type":"object","description":"Selected branch detail","required":["name"]}'}})

    def test_retains_context_values_and_descriptions_without_full_schema(self):
        packet=self.packet();original=copy.deepcopy(packet)
        text=render_conformance_local(packet)
        self.assertIn(packet['task'],text);self.assertIn(packet['source'],text)
        self.assertIn('"/items/0/name":"alpha"',text)
        self.assertIn('"/unrelated":1.23E-19',text)
        self.assertIn('"/items/@count":2',text)
        for description in ['Document title','Preserve source order','Official name',
                            'Requested field description','Selected branch detail']:
            self.assertIn(description,text)
        self.assertIn('Local constraints: '+exact_json(packet['schema_constraints']['local']),text)
        self.assertIn('"excluded_keys":["earlier"]',text)
        self.assertIn('"max_value_bytes":20',text)
        self.assertNotIn('Document schema:',text)
        self.assertNotIn('schema_json',text)
        self.assertNotIn('obsolete source policy',text)
        self.assertEqual(packet,original)
        self.assertIn('Document schema:',render_conformance(packet))

    def test_real_schema_named_property_is_not_removed(self):
        packet=self.packet()
        packet['committed']['/record/@schema']={'serialized_json':'"a real user field"'}
        self.assertIn('"/record/@schema":"a real user field"',render_conformance_local(packet))

    def test_options_and_role_stems_match_existing_renderer(self):
        for role in ['additional_field_presence','additional_field_key','json_type',None]:
            packet=self.packet();packet.update(breakpoint='CHOICE',hole_role=role,
                response_codec='index',options=[{'value':'ground'},{'value':'air'}])
            full=render_conformance(packet);local=render_conformance_local(packet)
            question=lambda text:next(line for line in text.splitlines() if line.startswith('QUESTION:'))
            self.assertEqual(question(full),question(local))
            self.assertIn('0: "ground"',local);self.assertIn('1: "air"',local)
            self.assertIn('Semantic abstention is disabled',local)

    def context(self,committed):
        import json
        packet=self.packet();packet['committed']=committed
        text=render_conformance_local(packet)
        return json.loads(next(line[len('Already decided: '):] for line in text.splitlines()
                               if line.startswith('Already decided: ')))

    def test_completed_ancestor_preserves_descendant_values_once(self):
        context=self.context({'/a/0/name':{'serialized_json':'"x"'},
            '/a/0':{'serialized_json':'{"name":"x"}'},
            '/a':{'serialized_json':'[{"name":"x"}]'},'/a/@count':1})
        self.assertEqual(context,{'/a':[{'name':'x'}],'/a/@count':1})

    def test_pointer_escapes_root_and_array_indices(self):
        context=self.context({'':{'serialized_json':'{"a/b":{"~key":[null]}}'},
            '/a~1b/~0key/0':{'serialized_json':'null'},
            '/a~1b/~0key/01':{'serialized_json':'null'},
            '/a~1b/~0key/2':{'serialized_json':'null'}})
        self.assertEqual(context,{'':{'a/b':{'~key':[None]}},
            '/a~1b/~0key/01':None,'/a~1b/~0key/2':None})

    def test_conflicts_types_and_nonvalue_metadata_are_retained(self):
        context=self.context({'/a':{'serialized_json':'{"n":1,"flag":true,"@count":2,"obj":{"x":1}}'},
            '/a/n':{'serialized_json':'true'},'/a/flag':{'serialized_json':'1'},
            '/a/@count':2,'/a/obj':{'serialized_json':'{"x":2}'},
            '/a/missing':{'serialized_json':'null'}})
        self.assertIn('/a/n',context);self.assertIn('/a/flag',context)
        self.assertIn('/a/@count',context);self.assertIn('/a/obj',context)
        self.assertIn('/a/missing',context)

    def test_genuine_schema_named_value_is_deduplicated_only_by_exact_match(self):
        context=self.context({'/record':{'serialized_json':'{"@schema":"x"}'},
            '/record/@schema':{'serialized_json':'"x"'}})
        self.assertEqual(context,{'/record':{'@schema':'x'}})
