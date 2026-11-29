"""CPU timing of actual Qwen vocabulary masks; no model generation or GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from implementation.run_semantic_tasks import RUNTIME


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tasks',nargs='+',default=['M-eval-140','M-eval-176','B-kb_97_Normalized'])
    p.add_argument('--repetitions',type=int,default=3);args=p.parse_args()
    previous=Path('experiments/results/20261129_targeted60_l40s')
    vocabulary=json.loads((previous/'shard-0/vocabulary.json').read_text())
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for identity in args.tasks:
            bundle=sorted(previous.glob('shard-*/bundles/'+identity+'__ours__*.json'))[-1]
            artifact=json.loads(bundle.read_text())['payload']['artifact']
            path=Path(tmp)/'plan.json';path.write_text(json.dumps(artifact))
            start=time.perf_counter()
            process=subprocess.Popen([str(RUNTIME),str(path),'--interactive-stream'],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            def command(value):
                start=time.perf_counter();process.stdin.write(json.dumps(value)+'\n');process.stdin.flush()
                result=json.loads(process.stdout.readline());return result,time.perf_counter()-start
            try:
                initial=json.loads(process.stdout.readline());setup=time.perf_counter()-start
                if initial['status']!='need_stream_input':raise RuntimeError(initial)
                registration,register_seconds=command(dict(op='register_vocabulary',vocabulary=vocabulary['vocabulary'],eos_id=vocabulary['eos_id']))
                durations=[];counts=[]
                for _ in range(args.repetitions):
                    result,seconds=command(dict(op='mask'));durations.append(seconds);counts.append(sum(result['allowed']))
                    print(identity,'mask_seconds',seconds,'legal_tokens',counts[-1],flush=True)
                rows.append(dict(id=identity,bundle=str(bundle),setup_seconds=setup,registration_seconds=register_seconds,
                    registration=registration,prefix_bytes=initial['prefix_bytes'],mask_seconds=durations,allowed_counts=counts))
            finally:
                process.stdin.close();process.terminate();process.wait(timeout=5);process.stdout.close();process.stderr.close()
    result=dict(kind='native-mask-cpu-wall-time-including-ipc',runtime_sha256=hashlib.sha256(RUNTIME.read_bytes()).hexdigest(),
        source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),vocabulary_size=len(vocabulary['vocabulary']),
        single_byte_coverage=len({token[0] for i,token in enumerate(vocabulary['vocabulary']) if len(token)==1 and i!=vocabulary['eos_id']}),rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
