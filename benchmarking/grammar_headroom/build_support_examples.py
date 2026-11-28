"""Extract unchanged corpus subschemas and validate separating JSON instances."""
import json
from pathlib import Path
from jsonschema.validators import validator_for
from .audit_conservative_conditionals import schemas

CASES=[
 ('progress_with_common_fields','JSONSchemaBench-test','Github_trivial/o64859','','support',[{'state':'stopped','builder':{},'id':1},{'state':'running','builder':{},'id':1,'current':2}],[{'state':'stopped','id':1},{'state':'running','builder':{},'id':1,'current':-1}]),
 ('geojson_required_tag','JSONSchemaBench-test','Github_medium/o19022','','support',[{'type':'Point','coordinates':[1,2]},{'type':'LineString','coordinates':[[1,2],[3,4]]}],[{'type':'LineString','coordinates':[[1,2]]}]),
 ('integer_ids','mdonigian','eval-032','/properties/telemetry_tags','support',[[1,2,7]],[[1,1],[0]]),
 ('optional_record_fields','mdonigian','eval-401','/properties/composition','support',[[{'component_code':'A-1','percent_by_mass':10},{'component_code':'A-1','percent_by_mass':20}]],[[{'component_code':'A-1','percent_by_mass':10},{'component_code':'A-1','percent_by_mass':10}]]),
 ('nested_record_fields','mdonigian','eval-478','/properties/cut_units','support',[[{'unit_id':'CU-01','unit_area_ha':1},{'unit_id':'CU-01','unit_area_ha':1,'slopes':{'average_percent':2}}]],[[{'unit_id':'CU-01','unit_area_ha':1},{'unit_id':'CU-01','unit_area_ha':1}]]),
 ('record_with_list','mdonigian','eval-476','/properties/hives','defer',[[{'hive_tag':'HIVE-001','frames_with_brood':1,'varroa_count_per_100':1}]],[[{'hive_tag':'HIVE-001','frames_with_brood':1,'varroa_count_per_100':1},{'hive_tag':'HIVE-001','frames_with_brood':1,'varroa_count_per_100':1}]]),
 ('matching_object_name','SchemaBench-Complex-subset','watchdogpolska_fajne-dane_campaign_template-schema.json','/properties/document/properties/core_fields','support',[[{'name':'institution_id','type':'string'},{'name':'other','type':'string'}]],[[{'name':'other','type':'string'}]]),
 ('type_then_presence_choice','JSONSchemaBench-test','Github_hard/o84205','/definitions/license','support',['MIT',{'url':'https://example.org/license'},{'type':'MIT','url':'https://example.org/license'}],[{},3]),
]

def main():
    by={(m['benchmark'],m['id']):(m,s) for m,s in schemas() if any((m['benchmark'],m['id'])==(c[1],c[2]) for c in CASES)}
    out=[]
    for name,bench,id,path,decision,valid,invalid in CASES:
        m,root=by[bench,id];s=root
        for p in path.strip('/').split('/') if path else []:s=s[p.replace('~1','/').replace('~0','~')]
        cls=validator_for(root);v=cls(s);cls.check_schema(s)
        assert all(v.is_valid(x) for x in valid),(name,'valid')
        assert all(not v.is_valid(x) for x in invalid),(name,'invalid')
        out.append(dict(name=name,benchmark=bench,id=id,source_schema_sha256=m['schema_sha256'],pointer=path,decision=decision,schema=s,valid=valid,invalid=invalid,validator=cls.__name__))
    Path('docs/compiler_support_examples.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Validated',len(out),'unchanged corpus excerpts and',sum(len(r['valid'])+len(r['invalid']) for r in out),'instances')

if __name__=='__main__':main()
