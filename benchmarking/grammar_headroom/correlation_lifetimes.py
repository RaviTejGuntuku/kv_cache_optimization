"""Local full-lifetime attention traces, parser event ledger, and output audit."""
import argparse
import bisect
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from jsonschema import FormatChecker
from jsonschema.validators import validator_for
from benchmarking.grammar_headroom.correlation_parser import observe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    args = ap.parse_args()
    analysis = args.run_dir / 'analysis'
    out = analysis / 'figures'
    bundle = json.loads((analysis / 'measured.json').read_text())
    specs = json.loads(Path('experiments/specs/cfg_json_attention/cohort.json').read_text())['tasks']
    audit, results = [], []
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    def save(fig, name):
        for ext in ['png', 'pdf']:
            fig.savefig(out / f'{name}.{ext}', dpi=220, bbox_inches='tight')
        plt.close(fig)

    for task, spec in zip(bundle['tasks'], specs):
        assert task['task_id'] == spec['task_id']
        for run in task['runs']:
            duplicates = []
            def pairs(items):
                d = {}
                for k, v in items:
                    if k in d:
                        duplicates.append(k)
                    d[k] = v
                return d
            def reject_constant(value):
                raise ValueError(value)
            data = json.loads(run['output'], object_pairs_hook=pairs, parse_constant=reject_constant)
            validator = validator_for(spec['schema'])(spec['schema'])
            schema_errors = [e.message for e in validator.iter_errors(data)]
            format_errors = [e.message for e in validator.evolve(format_checker=FormatChecker()).iter_errors(data)]
            if task['task_id'] == 'locks':
                contract = len(data['locks']) == 3 and 'next_cursor' in data and all(
                    all(k in x for k in ['id', 'path', 'locked_at', 'owner']) and 'name' in x['owner'] for x in data['locks'])
            else:
                contract = len(data) == spec['adaptation']['array_count']
            special = all(x['type'] == spec['special_token'] for x in data) if spec['special_token'] is not None else None
            audit.append({'task': task['task_id'], 'mode': run['mode'], 'syntax_and_json_only': True,
                          'unique_keys': not duplicates, 'schema': not schema_errors, 'schema_errors': schema_errors,
                          'format_checker': not format_errors, 'format_errors': format_errors,
                          'requested_count_and_fields': contract, 'special_string_exact': special,
                          'all_checks': not duplicates and not schema_errors and not format_errors and contract and special is not False})
        run = next(r for r in task['runs'] if r['mode'] == 'unconstrained')
        ss = run['steps']; n = len(ss); ends = [len(s['prefix']) for s in ss]
        parsed = observe(ss[-1]['prefix'], task['schema'])
        nodes = parsed['productions']
        completed_at = {v['id']: v['completed_step'] for v in run['productions'] if 'completed_step' in v}
        assert all(len(s['pooled_weights']) == i for i,s in enumerate(ss))
        def token_at(char):
            return bisect.bisect_right(ends, char)
        def weight(t, j):
            return float(ss[t]['pooled_weights'][j - 1]) if 1 <= j <= t else float('nan')
        containers = []
        for node in nodes:
            if node['rule'] not in ('object', 'array') or not node['complete']:
                continue
            opening = token_at(node['start']); close = bisect.bisect_left(ends, node['end'])
            curve = [weight(t, opening) for t in range(opening, n)]
            containers.append({'id': node['id'], 'path': node['path'], 'rule': node['rule'], 'opening': opening, 'close': close,
                               'curve': curve, 'active_mean': float(np.mean(curve[1:close-opening])) if close > opening+1 else None,
                               'at_close': weight(close, opening), 'post_mean': float(np.mean(curve[close-opening+1:])) if close+1 < n else None})
        # The fixed opener is followed until EOS, including long after its owner completes.
        matrix = np.full((len(containers), n), np.nan)
        for i, c in enumerate(containers):
            matrix[i, c['opening']:] = c['curve']
        fig, axs = plt.subplots(3, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [2.4, 1.1, 1]}, sharex=True)
        im = axs[0].imshow(np.log10(np.maximum(matrix, 1e-7)), aspect='auto', interpolation='nearest', cmap='viridis', vmin=-5, vmax=-1)
        for i, c in enumerate(containers):
            axs[0].plot([c['opening'], c['close']], [i, i], color='white', lw=.6, alpha=.6)
            axs[0].scatter(c['close'], i, marker='x', c='red', s=22)
        axs[0].set(yticks=range(len(containers)), yticklabels=[f'{c["rule"]} /'+ '/'.join(map(str,c['path'])) for c in containers], title='Every opener, from creation through EOS: white = still open; red × = matching close')
        fig.colorbar(im, cax=axs[0].inset_axes([1.01,0,.015,1]), label='log₁₀ attention to opening LLM token (absolute weight)')
        selected = [containers[0]] + [c for c in containers[1:] if c['rule'] == 'object'][:3]
        for c in selected:
            line, = axs[1].plot(range(c['opening'], n), c['curve'], label=f'{c["rule"]} /'+ '/'.join(map(str,c['path'])), lw=1)
            axs[1].axvline(c['close'], color=line.get_color(), ls=':', alpha=.6)
        axs[1].set(yscale='log', ylim=(1e-6, 1), ylabel='Absolute attention', title='First objects and root; dotted lines mark each matching close'); axs[1].legend(ncol=4, fontsize=8)
        axs[2].step(range(n), [s['parser']['depth'] for s in ss], where='post', label='Depth')
        axs[2].plot(range(n), [s['schema_state'].get('required_remaining', np.nan) for s in ss], label='Required names remaining in current object', alpha=.7)
        axs[2].set(xlabel='Consumed output-token count (step 0 is final prompt query)', ylabel='Count'); axs[2].legend(fontsize=8)
        fig.suptitle(task['task_id']+' — entire output, all 36 layers × 32 heads averaged\nToken shards may contain multiple grammar symbols. Closing changes status; it does not remove the key.')
        fig.tight_layout(); save(fig, 'lifetime_'+task['task_id'])
        # Tie lexical transitions to the same field's name tokens, not whichever key is most recent.
        fields = []; ledger = []
        for member in [v for v in nodes if v['rule'] == 'member' and v['complete']]:
            key = next((v for v in parsed['terminals'] if v['production_id'] == member['id'] and v['role'] == 'key'), None)
            value = next((v for v in nodes if v['rule'] == 'value' and v['path'][:-1] == member['path'] and member['start'] < v['start'] < member['end']), None)
            if key is None or value is None or not value['complete']:
                continue
            key_tokens = list(range(token_at(key['start']), bisect.bisect_left(ends, key['end'])+1))
            start = token_at(value['start']); finish = completed_at[value['id']]
            # Exclude self/shared shards: only key tokens strictly before value's first shard.
            key_tokens = [j for j in key_tokens if j < start]
            if not key_tokens:
                continue
            curve = [float(np.mean([weight(t,j) for j in key_tokens])) for t in range(start,n)]
            pre = float(np.mean(curve[:finish-start+1])); post = float(np.mean(curve[finish-start+1:finish-start+5])) if finish+4<n else None
            fields.append({'path':value['path'],'start':start,'finish':finish,'key_tokens':key_tokens,'value_mean':pre,'post4_mean':post,'post4_fold':post/pre if post is not None and pre else None,'curve':curve})
        for t in range(1,n):
            s=ss[t]; prev=ss[t-1]; a=s['schema_state']; b=prev['schema_state']
            active=[c for c in containers if c['opening']<t<c['close']]
            closed=[c for c in containers if c['close']<t]
            changes=[]
            if s['parser']['depth']!=prev['parser']['depth']: changes.append('depth_change')
            if s['parser']['state']!=prev['parser']['state']: changes.append('lexical_state_change')
            if a.get('required_remaining')!=b.get('required_remaining'): changes.append('required_count_change')
            if a.get('closure_allowed')!=b.get('closure_allowed'): changes.append('closure_eligibility_change')
            if a.get('branch_group')==b.get('branch_group') and a.get('branch_candidates')!=b.get('branch_candidates'): changes.append('branch_candidates_change')
            completed=[pid for pid, completed_step in completed_at.items() if completed_step == t]
            ledger.append({'step':t,'token':s['token'],'changes':changes,'completed':completed,'parser':s['parser'],'schema':a,'roles':s['token_annotations']['roles'],
                           'active_opener_mean':float(np.mean([weight(t,c['opening']) for c in active])) if active else None,
                           'closed_opener_mean':float(np.mean([weight(t,c['opening']) for c in closed])) if closed else None,
                           'entropy':s['probabilities']['entropy']})
        fig, axs=plt.subplots(1,2,figsize=(15,5))
        eligible=[f for f in fields if f['post4_fold'] is not None]
        axs[0].scatter([f['value_mean'] for f in eligible],[f['post4_mean'] for f in eligible],alpha=.6)
        axs[0].plot([1e-6,.1],[1e-6,.1],ls=':',c='gray');axs[0].set(xscale='log',yscale='log',xlabel='Mean attention / field-name key while generating its value',ylabel='Same key, next 4 steps after value completes',title='Does the field name remain attended after its value?')
        for state in sorted(set(s['parser']['state'] for s in ss)):
            points=[(v['step'],v['active_opener_mean']) for v in ledger if v['parser']['state']==state and v['active_opener_mean'] is not None]
            if points: axs[1].scatter(*np.array(points).T,s=12,alpha=.7,label=state)
        axs[1].set(yscale='log',xlabel='Generation step',ylabel='Mean attention / still-open ancestor token',title='Attention to enclosing structure across lexical states');axs[1].legend(fontsize=7)
        fig.suptitle(task['task_id']+' — field ownership and lexical state (pooled attention)');fig.tight_layout();save(fig,'fields_'+task['task_id'])
        # Separate late structural pulses from the matching-close neighborhood.
        first_object = next(c for c in containers if c['rule']=='object' and c['path'])
        late = [e for e in ledger if e['step'] >= first_object['close']+8]
        groups = {}
        for e in late:
            label = f"depth={e['parser']['depth']}, state={e['parser']['state']}"
            groups.setdefault(label, []).append(weight(e['step'], first_object['opening']))
        late_summary = {k:{'n':len(v),'median':float(np.median(v))} for k,v in groups.items()}
        result={'task':task['task_id'],'late_first_object_by_state':late_summary,'containers':containers,'fields':fields,'events':ledger,
                'field_post4_median_fold':float(np.median([f['post4_fold'] for f in eligible])) if eligible else None}
        results.append(result)
        print(task['task_id'],'containers',len(containers),'fields',len(fields),'field post/value',result['field_post4_median_fold'])
    (analysis/'output_audit.json').write_text(json.dumps(audit,indent=2))
    (analysis/'lifetime_analysis.json').write_text(json.dumps(results))
    print(json.dumps(audit,indent=2))

if __name__ == '__main__':
    main()
