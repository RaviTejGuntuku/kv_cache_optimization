"""Sequential, resumable single-GPU study phases; no remote analysis."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--spec',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--deadline',type=float,required=True);ap.add_argument('--phase',choices=['pilot','core','extension'],required=True);a=ap.parse_args()
    study=json.loads((a.spec/'study.json').read_text());a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'study.json').write_text(json.dumps(study,indent=2))
    phase_dir=a.output/a.phase;phase_dir.mkdir(exist_ok=True)
    for item in study['models']:
        if time.time()+60>=a.deadline:break
        tag=item['model'].split('/')[-1]
        cohort=json.loads((a.spec/(tag+'.json')).read_text())
        if a.phase=='pilot':
            # One native short control and one adapted long pressure workload/model.
            cohort['tasks']=[cohort['tasks'][0],cohort['tasks'][3]]
            cohort['decode_budgets']=[512]
            cohort['case_seconds_by_band']={'short':60,'medium':120,'long':180}
        else:cohort['tasks']=[t for t in cohort['tasks'] if t['cohort']==a.phase]
        config=phase_dir/(tag+'.cohort.json');config.write_text(json.dumps(cohort))
        print('STAGE phase',a.phase,'model',tag,'seconds_remaining',round(a.deadline-time.time()),flush=True)
        subprocess.run([sys.executable,'-u','-m','benchmarking.grammar_headroom.run','--cohort',str(config),'--output',str(phase_dir/tag),
                        '--deadline',str(a.deadline),'--resume'],check=True)
    (phase_dir/'phase_finished.json').write_text(json.dumps({'phase':a.phase,'finished_at':time.time(),'deadline':a.deadline}))

if __name__=='__main__':main()
