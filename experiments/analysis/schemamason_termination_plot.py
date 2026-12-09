"""Plot verified CPU termination evidence without conflating refusal with success."""
from pathlib import Path
import json,collections,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    base=Path('experiments/results');out=base/'schemamason-termination-audit-20261209'
    rows=[]
    for name in ('schemamason-termination-stress-20261209','schemamason-termination-stress-20261209-remaining'):
        rows += [json.loads(p.read_text()) for p in (base/name).glob('[0-9]*.json')]
    models=['mistralai/Mistral-7B-Instruct-v0.3','mistralai/Mistral-Nemo-Instruct-2407','Qwen/Qwen3-8B','Qwen/Qwen3-14B']
    labels=['Mistral 7B','Mistral Nemo','Qwen3 8B','Qwen3 14B']
    counts=collections.Counter((r['model'],r['status']) for r in rows if r.get('cohort')!='original-failures')
    coverage=json.loads((base/'schemamason-admission-coverage-v4-20261209/coverage.json').read_text())['rows']
    fig,axes=plt.subplots(1,2,figsize=(13,5.4))
    a=axes[0];valid=[counts[m,'valid_termination'] for m in models];refused=[counts[m,'aot_rejection'] for m in models]
    a.barh(labels,valid,color='#23866a',label='Schema-valid termination');a.barh(labels,refused,left=valid,color='#e3a53a',label='AOT context refusal')
    for i,(v,r) in enumerate(zip(valid,refused)):
        a.text(v/2,i,str(v),ha='center',va='center',color='white',weight='bold')
        if r:a.text(v+r/2,i,str(r),ha='center',va='center')
    a.set_xlim(0,60);a.set_xlabel('Executions: 15 prepared fixtures × 4 adversaries')
    a.set_title('Stress at actual model context limits\n0 failures among 188 admitted executions')
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.20),fontsize=9)
    b=axes[1];admitted=[sum(r['model']==m and r['status']=='admitted' for r in coverage) for m in models]
    context=[59-v for v in admitted]
    b.barh(labels,admitted,color='#23866a',label='Admitted');b.barh(labels,context,left=admitted,color='#e3a53a',label='Context refusal');b.barh(labels,[1]*4,left=[59]*4,color='#716781',label='Structural rejection')
    for i,(v,r) in enumerate(zip(admitted,context)):
        if v:b.text(v/2,i,str(v),ha='center',va='center',color='white',weight='bold')
        b.text(v+r/2,i,str(r),ha='center',va='center')
    b.set_xlim(0,60);b.set_xlabel('Original benchmark tasks per model')
    b.set_title('Admission coverage on original 60 tasks\nNemo improved from 14 to 18; others remain 0')
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.20),fontsize=9,ncol=2)
    fig.suptitle('SchemaMason: termination evidence and remaining coverage limits',fontsize=15)
    fig.text(.5,.015,'One additional stress fixture structurally rejects per model. Original eight overflows + timeout refuse on all four profiles.\nAlso valid: 64/64 large-window + 192/192 generated-schema + 4/4 production-size4096-byte holes. Finite testing, not a proof.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.12,1,.94])
    for ext in ('png','svg'):fig.savefig(out/('termination-and-admission.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    (out/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>SchemaMason termination stress</title><style>body{font:17px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#172638}img{width:100%}p{line-height:1.6}.note{background:#fff0cc;padding:16px;border-radius:8px}</style><a href="/schemamason-results">← Original results</a><h1>Termination stress and admission coverage</h1><p><strong>448 admitted stress executions terminated with schema-valid JSON. Zero admitted execution failures or timeouts.</strong> This is finite testing, not a formal proof or semantic-accuracy benchmark.</p><img src="termination-and-admission.png" alt="Stress execution outcomes and original benchmark admission coverage"><p class="note">Coverage remains limited: Nemo admits 18/60 original tasks; Qwen8, Qwen14 and Mistral7 admit none under these conservative bounds. Refusals are not successful outputs and do not prove unsatisfiability.</p><p>The total448 includes188 normal-window real-tokenizer executions,64 explicit large-window diagnostics 192 generated-schema/reference-tokenizer executions and4 full4096-byte-hole executions. Unsupported preparations and context refusals remain visible separately.</p><p><a href="REPORT.md">Full protocol, caveats and raw-data paths</a> · <a href="verification.json">Verification summary</a> · <a href="termination-and-admission.svg">Presentation figure (SVG)</a></p><p>The separate GPU performance validation is in progress. Original 960-cell results remain unchanged.</p></html>''')
    for dest in (base/'schemamason-20261208/analysis/termination-audit',Path('/Users/tejguntuku/Desktop/SchemaMason Results - 2026-12-08/Termination Stress Audit')):
        dest.mkdir(exist_ok=True)
        for p in out.iterdir():shutil.copy2(p,dest/p.name)

if __name__=='__main__':main()
