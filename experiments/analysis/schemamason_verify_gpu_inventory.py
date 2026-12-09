"""Verify synced GPU inventory and exact paired smoke behavior on the Mac."""
import argparse,hashlib,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--mode',choices=['smoke','measured'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--expected-cells',type=int);p.add_argument('--inventory');a=p.parse_args()
    inventory=json.loads((a.root/(a.inventory or a.mode+'-inventory.json')).read_text())
    for name,expected in inventory['files'].items():
        assert hashlib.sha256((a.root/name).read_bytes()).hexdigest()==expected,name
    rows=[json.loads(p.read_text()) for p in sorted((a.root/a.mode).rglob('evaluations/*.json'))]
    pairs={}
    for r in rows:
        assert r['status']=='valid_completion' and r['schema_valid']
        key=(r['task'],r['regime'],r['repetition']);pairs.setdefault(key,{})[r['arm']]=r
    assert len(rows)==(a.expected_cells or (4 if a.mode=='smoke' else 120))
    for key,arms in pairs.items():
        assert set(arms)=={'control','optimized'},key
        left,right=arms['control'],arms['optimized']
        assert left['output']==right['output'],key
        for k in ('input_ids','output_ids','mask_metrics'):
            assert [c.get(k) for c in left['calls']]==[c.get(k) for c in right['calls']],(key,k)
        assert left['semantic_score']==right['semantic_score'],(key,'semantic_score')
    a.output.write_text(json.dumps(dict(mode=a.mode,verified_files=len(inventory['files']),cells=len(rows),all_schema_valid=True,
        paired_output_prompt_ids_output_ids_mask_diagnostics_and_semantic_equal=True),indent=2)+'\n')
    print(a.output.read_text())

if __name__=='__main__':main()
