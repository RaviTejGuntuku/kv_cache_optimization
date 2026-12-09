"""Presentation plots for locally verified paired pilot measurements."""
import argparse
import html
import json
from pathlib import Path


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    report=json.loads((root/'summary.json').read_text());stats=report['statistics']
    tasks=sorted({r['task'] for r in stats})
    fig,axes=plt.subplots(1,2,figsize=(15,6.7))
    colors={'control':'#64748b','optimized':'#148a82'}
    for ax,regime,title in zip(axes,['compile_included','precompiled'],['Compilation included','Schema precompiled']):
        y=np.arange(len(tasks))
        for arm,offset in [('control',-.18),('optimized',.18)]:
            rows=[next(s for s in stats if s['task']==task and s['regime']==regime and s['arm']==arm) for task in tasks]
            ax.barh(y+offset,[s['mean'] for s in rows],height=.32,color=colors[arm],label=arm.title(),
                    xerr=[s['stddev'] for s in rows],error_kw=dict(ecolor='#334155',capsize=3,lw=1))
            ax.scatter([s['median'] for s in rows],y+offset,marker='|',s=100,color='black',zorder=3,label='Median' if arm=='control' else None)
        ax.set_yticks(y,tasks);ax.invert_yaxis();ax.set_xlabel('End-to-end seconds, including final validation')
        ax.set_title(title,fontweight='bold');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(loc='lower right')
    fig.suptitle('SchemaMason operational optimizations · Mistral Nemo · '+report.get('gpu','L40S'),fontsize=16,fontweight='bold')
    counts=sorted({s['n'] for s in stats})
    count_label=str(counts[0]) if len(counts)==1 else f'{min(counts)}–{max(counts)}'
    fig.text(.5,.02,f'Bars: means · Whiskers: ±1 standard deviation · Black ticks: medians\n{count_label} timed repetitions per version/regime. Model loading and warm-up excluded.',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.08,1,.94])
    for suffix in ['png','svg']:fig.savefig(root/('end-to-end-performance.'+suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)
    blockers='<p><strong>Full rerun not started.</strong> '+html.escape('; '.join(report.get('full_rerun_blockers',[])))+'</p>' if report.get('full_rerun_blockers') else ''
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [s['task'],s['regime'],s['arm'],s['n'],f"{s['mean']:.4f}",f"{s['median']:.4f}",f"{s['stddev']:.4f}",f"{s['cv']:.1%}"] )+'</tr>' for s in stats)
    (root/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>SchemaMason matched GPU performance</title><style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:0 20px;color:#172033}img{width:100%}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}h1{font-size:30px}</style><h1>Matched GPU performance pilot</h1><p>Same pinned Mistral Nemo model, L40S GPU, v3 prompts, greedy decoding and admission checks. Six original tasks selected by admission and task-ID order. All repetitions retained.</p>'''.replace('L40S GPU',html.escape(report.get('gpu','L40S'))+' GPU')+f'<p>Measured requests: {report["records"]}. All valid: {report["all_valid"]}. Paired trajectory mismatches: {len(report["trajectory_mismatches"])}. Full-rerun performance gate: {report["full_run_performance_gate"]}.</p>'+blockers+'''<img src="end-to-end-performance.png" alt="Means, medians and standard deviations for both end-to-end regimes"><p><a href="REPORT.md">Full interpretation</a> · <a href="observations.csv">Every observation</a> · <a href="summary.json">Statistics and gate</a> · <a href="component-observations.csv">Component timings (overlapping)</a></p><table><thead><tr><th>Task</th><th>Regime</th><th>Version</th><th>n</th><th>Mean (s)</th><th>Median (s)</th><th>Std dev (s)</th><th>CV</th></tr></thead><tbody>'''+table+'</tbody></table>')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);render(p.parse_args().root)
