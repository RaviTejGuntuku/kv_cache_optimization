"""Oracle probes for the manually written completed-subtree checks."""
import copy
import json
from pathlib import Path
import unittest
from jsonschema.validators import validator_for
from . import manual_lmql_checks_c as checks

BASE=Path('experiments/specs/20261108__schema_stress_24/schemas')


def oracle(number):
    schema=json.loads((BASE/f'benchmark-stress-{number}.schema.json').read_text())
    return validator_for(schema)(schema)


class HandwrittenChecksTests(unittest.TestCase):
    def test36_menu_branches_and_open_exclusivity(self):
        reply={'reply':{'displayText':'x'}}
        action=lambda payload:{'action':{'displayText':'x',**payload}}
        examples=[{'entries':[reply]}, {'entries':[]}, {'entries':[reply]*6},
            {'entries':[{'reply':{'displayText':'x'},'action':{}}]},
            {'entries':[{'reply':{'displayText':'x'},'action':{'displayText':'x','deviceAction':{'requestDeviceSpecifics':{}}}}]},
            {'entries':[action({'urlAction':{'openUrl':{'url':'','application':'browser','viewMode':False}}})]},
            {'entries':[action({'mapAction':{'showLocation':{'location':{'query':'x','latitude':1}}}})]},
            {'entries':[action({'mapAction':{'showLocation':{'location':{'query':'x','latitude':1,'longitude':2}}}})]},
            {'entries':[action({'dialerAction':{'dialPhoneNumber':{'phoneNumber':''},'dialVideoCall':False}})]},
            {'entries':[{'menu':{'displayText':'x','entries':[{'menu':{'displayText':'y','entries':[reply]}}]}}]}]
        validator=oracle(36)
        for menu in examples:
            with self.subTest(menu=menu):
                self.assertEqual(checks.check36_menu(json.dumps(menu)),validator.is_valid({'menu':menu}))

    def test37_nested_uniqueness_types_and_branch_overlap(self):
        examples=[[{'name':''}],[],[{'name':'','type':'any','constraints':{'enum':[True,1]}}],
            [{'name':'','type':'any','constraints':{'enum':[{'a':1,'b':2},{'b':2,'a':1}]}}],
            [{'name':'','type':'any','constraints':{'enum':[[True],[1]]}}],
            [{'name':'','type':'any','constraints':{'enum':[[1],[1.0]]}}],
            [{'name':'','type':'any','constraints':{'enum':[1.0000000000000001,1]}}],
            [{'name':'','type':'integer','constraints':{'minimum':1.0}}],
            [{'name':'','type':'date','format':{'anything':[]}}],
            [{'name':'','type':'boolean','constraints':{'unique':{'extra':True}}}],
            [{'name':'','title':None}], [{'name':'','description':5}]]
        validator=oracle(37)
        for fields in examples:
            with self.subTest(fields=fields):self.assertEqual(checks.check37_fields(json.dumps(fields)),validator.is_valid({'fields':fields}))
        for foreign in ([{'fields':[],'reference':{'resource':'','fields':['']}}],
                [{'fields':['',''],'reference':{'resource':'','fields':['x']}}],
                [{'fields':'','reference':{'resource':'','fields':''}}],
                [{'fields':[],'reference':{'resource':'','fields':[]}}]):
            with self.subTest(foreign=foreign):self.assertEqual(checks.check37_foreign(json.dumps(foreign)),validator.is_valid({'fields':[{'name':''}],'foreignKeys':foreign}))

    def test44_conditionals_open_records_and_bounds(self):
        base={key:[] for key in ('areas','buildings','decorations','events','nodes','series','streams','links')}
        base['configuration']={'module-version':{'major':0,'minor':0,'patch':0,'suffix':''}}
        axis={'bound-mode':'fixed','max':0,'min':0,'name':'','scale':'linear'}
        combined={'auto-update':False,'color':{'alpha':255,'red':0,'green':0,'blue':0},'connection':'none','id':0,
            'labels':'hidden','legend':'','name':'','visible':False,'x-axis':axis,'y-axis':{**axis,'values':[]},'child-series':[]}
        examples=[('series',[{'type':None}]),('series',[{}]),('series',[combined]),
            ('series',[{'type':'unknown','color':False}]),
            ('events',[{'type':'unknown','nanoseconds':-1,'color':False}]),
            ('events',[{'type':'node-color','nanoseconds':0,'id':0,'color-type':'base','color':{'red':256,'green':0,'blue':0}}]),
            ('events',[{'type':'node-color','nanoseconds':0,'id':0,'color-type':'base'}]),
            ('links',[{'type':'unknown','id':False}]),('links',[{'type':'logical','id':-1,'color':{'red':0,'green':0,'blue':0},'active':True,'diameter':0,'nodes':[]}]),
            ('decorations',[{'target-scale':{'keep-ratio':True},'id':0,'model':'','opacity':{'anything':[]},'orientation':{'x':0,'y':0,'z':0},'position':{'x':0,'y':0,'z':0},'scale':0,'type':'decoration'}])]
        validator=oracle(44)
        for field,value in examples:
            document=copy.deepcopy(base);document[field]=value
            with self.subTest(field=field,value=value):
                check=getattr(checks,'check44_'+field)
                self.assertEqual(check(json.dumps(value)),validator.is_valid(document))




class BiologicalChecksTests(unittest.TestCase):
    def test39_nested_conditions_and_original_pattern_semantics(self):
        base={'mibig_accession':'','biosyn_class':['Other'],'compounds':[{}],
            'organism_name':'','ncbi_tax_id':'','minimal':False,'status':'pending'}
        change=[{'comments':[],'contributors':[],'version':'next'}]
        examples=[base, {**base,'status':'active'}, {**base,'status':'active','publications':['pubmed:١\n']},
            {**base,'status':'retired','retirement_reasons':['']}, {**base,'retirement_reasons':['x']},
            {**base,'genes':{'annotations':[{}]}},
            {**base,'genes':{'annotations':[{'domains':[{'name':'','location':{'begin':0,'end':1},
                'substrates':[{'name':'','structure':'C','publications':[{'arbitrary':[]}]}]}]}]}},
            {**base,'loci':{'completeness':'Unknown','accession':'abc.1trailing'}},
            {**base,'loci':{'completeness':'Unknown','accession':'prefixMIBIG.BGC0000000.1'}},
            {**base,'polyketide':{'synthases':[{'genes':[]}]}},
            {**base,'ripp':{'precursor_genes':[{'gene_id':'','core_sequence':[]}]}}]
        for proteinogenic,name in [(True,'alanine'),(False,'alanine'),(False,'modified'),(True,'modified')]:
            examples.append({**base,'nrp':{'nrps_genes':[{'modules':[{'a_substr_spec':{'substrates':[
                {'name':name,'proteinogenic':proteinogenic,'structure':'C'}]}}]}]}})
        validator=oracle(39)
        self.assertTrue(checks.check39_changelog(json.dumps(change)))
        self.assertFalse(checks.check39_changelog('[]'))
        for cluster in examples:
            with self.subTest(cluster=cluster):
                self.assertEqual(checks.check39_cluster(json.dumps(cluster)),validator.is_valid({'changelog':change,'cluster':cluster}))


if __name__=='__main__':unittest.main()
