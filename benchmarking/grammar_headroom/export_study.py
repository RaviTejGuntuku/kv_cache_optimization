"""Export verified model directories and combine into one local UI bundle."""
import argparse
import json
from pathlib import Path
from benchmarking.grammar_headroom.analyze import export
from benchmarking.grammar_headroom.study_metrics import write_metrics


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    tasks=[];unique=reused=0;manifests=[]
    for run in sorted(a.run_dir.glob('Qwen*')):
        if not run.is_dir() or not (run/'manifest.json').exists():continue
        payload=export(run,a.output,publish=False)
        for task in payload['tasks']:
            task['source_task_id']=task['task_id'];task['task_id']+=' / '+task['model'].split('/')[-1]
            tasks.append(task)
        unique+=payload['study']['completed_unique_cases'];reused+=payload['study']['reused_unpressured_cases'];manifests.append(payload['study']['manifest'])
    budgets=sorted({b for m in manifests for b in m['cohort']['decode_budgets']})
    result={'tasks':tasks,'study':{'capacity_mode':'prompt_plus_budget','decode_budgets':budgets,'phase':a.run_dir.name,
                                 'completed_unique_cases':unique,'reused_unpressured_cases':reused,'completed_records':unique+reused,'manifests':manifests}}
    a.output.mkdir(parents=True,exist_ok=True);temp=a.output/'latest.tmp';temp.write_text(json.dumps(result));temp.replace(a.output/'latest.json')
    write_metrics(tasks,a.output)
    print('Combined',len(tasks),'model/tasks',unique,'GPU cases',reused,'controls',flush=True)

if __name__=='__main__':main()
