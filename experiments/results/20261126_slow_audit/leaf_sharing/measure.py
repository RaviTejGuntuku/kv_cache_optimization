"""Small/mid unchanged fixture comparison; no CloudFormation run."""
import hashlib,json,subprocess,time,gzip
from pathlib import Path
OUT=Path(__file__).parent
before=OUT.parent/'singleton_types/compiler-frozen'
after=Path('implementation/_build/default/compiler/compile.exe')
profile=dict(significant_digits=16,min_order=-12,max_order=12)
properties={f'n{i}':dict(type='number') for i in range(32)}
properties.update({f's{i}':dict(type='string',pattern='^[ab]+$',minLength=1,maxLength=8) for i in range(32)})
schema=dict(type='object',properties=properties,required=list(properties),additionalProperties=False)
source=OUT/'fixture.json';source.write_text(json.dumps(schema,indent=2)+'\n')
answers=OUT/'answers.json';answers.write_text(json.dumps(['1']*32+['a']*32)+'\n')
rows=[]
for name,binary in [('before',before),('after',after)]:
    start=time.perf_counter();process=subprocess.run([str(binary),str(source),'8192',json.dumps(profile),'{"max_recursive_calls":0}'],capture_output=True)
    elapsed=time.perf_counter()-start;assert process.returncode==0,process.stdout
    result=json.loads(process.stdout);assert result['status']=='compiled';artifact=result['artifact']
    data=json.dumps(artifact,separators=(',',':')).encode();artifact_file=OUT/(name+'-artifact.json');artifact_file.write_bytes(data)
    runtime=subprocess.run(['implementation/build/schema-runtime',str(artifact_file),str(answers)],capture_output=True,text=True)
    assert runtime.returncode==0,runtime.stdout
    rows.append(dict(label=name,compiler_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),compile_wall_seconds=elapsed,artifact_bytes=len(data),artifact_sha256=hashlib.sha256(data).hexdigest(),procedures=len(artifact['procedures']),runtime_result=json.loads(runtime.stdout)))
    (OUT/(name+'-artifact.json.gz')).write_bytes(gzip.compress(data,mtime=0));artifact_file.unlink()
assert rows[0]['runtime_result']==rows[1]['runtime_result']
result=dict(scope='One synthetic 64-field fixture; same source/profile/zero recursion allowance, no GPU or broad benchmark claim',max_output_bytes=8192,max_recursive_calls=0,numeric_profile=profile,rows=rows,byte_reduction_fraction=1-rows[1]['artifact_bytes']/rows[0]['artifact_bytes'],output_equal=True)
(OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
print([(r['label'],r['artifact_bytes'],r['compile_wall_seconds'],r['procedures']) for r in rows],flush=True)
print('reduction',result['byte_reduction_fraction'],flush=True)
