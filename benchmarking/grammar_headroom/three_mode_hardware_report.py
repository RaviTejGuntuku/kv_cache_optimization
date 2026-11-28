"""Mac-only derived hardware timing report from an already verified three-mode run."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import statistics
from urllib.parse import urlencode
from benchmarking.setup.finalize_headroom_results import _inventory

MODES = ('unconstrained', 'xgrammar', 'llguidance')
EXCLUDED = {'unsupported_schema', 'runtime_failure'}
NOTES = [
    'H100 and H200 received different schema assignments; these panels do not estimate a controlled cross-GPU speedup.',
    'All-generated cold medians include valid, schema-error, serialization-error and incomplete attempts; unsupported and runtime-failure cells are excluded.',
    'Cold/warm comparisons use only matched schema, seed, model, revision, mode, GPU and node within one mode. Unmatched cold cases never enter paired bars.',
    'Cross-mode all-generated medians can use different supported subsets; inspect the shown sample counts.',
    'Token rates use actual model-generated work counters, including incomplete output, rather than returned-document token counts.',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def rates(row):
    work, timing = row['work'], row['timings']
    return dict(
        reasoning_model_tokens_per_second=ratio(work['reasoning_generated'], timing['T_reason']),
        final_model_tokens_per_second=ratio(work['final_generated'], timing['T_final']),
        request_model_tokens_per_second=ratio(work['reasoning_generated'] + work['final_generated'], timing['T_request']),
        compile_inclusive_final_tokens_per_second=ratio(work['final_generated'], timing['T_setup'] + timing['T_final']),
    )


def match_key(row):
    return tuple(row.get(key, '') for key in ('gpu', 'node', 'model', 'revision', 'system', 'task_id', 'seed'))


def summarize(records, cold_phase):
    groups = []
    for gpu in sorted({row['gpu'] for row in records}):
        for mode in MODES:
            own = [row for row in records if row['gpu'] == gpu and row['system'] == mode]
            cold = [row for row in own if row['phase'] == cold_phase]
            generated = [row for row in cold if row['status'] not in EXCLUDED]
            warm = [row for row in own if row['phase'] == 'warm' and row['status'] not in EXCLUDED]
            indexed = {}
            for row in generated:
                key = match_key(row)
                if key in indexed:
                    raise ValueError('Duplicate cold timing key; refusing to select a retry')
                indexed[key] = row
            pairs, seen_warm = [], set()
            for row in warm:
                key = match_key(row)
                if key in seen_warm:
                    raise ValueError('Duplicate warm timing key; refusing to select a retry')
                seen_warm.add(key)
                if key in indexed:
                    pairs.append((indexed[key], row))
            total_seconds = sum(row['timings']['T_request'] for row in generated)
            components = {key:sum(request_parts(row)[index] for row in generated)
                          for index,key in enumerate(('setup','reasoning','final_generation','other'))}
            groups.append(dict(
                gpu=gpu, mode=mode, cold_phase=cold_phase,
                assigned_cold_n=len(cold), all_generated_cold_n=len(generated),
                excluded_cold_statuses=dict(collections.Counter(row['status'] for row in cold if row['status'] in EXCLUDED)),
                cold_statuses=dict(collections.Counter(row['status'] for row in generated)),
                all_generated_cold_median_seconds=median(row['timings']['T_request'] for row in generated),
                cold_component_totals_seconds=dict(request=total_seconds,**components),
                cold_component_percentages={key:100*value/total_seconds if total_seconds>0 else None
                                            for key,value in components.items()},
                cold_rate_medians={key:median(rates(row)[key] for row in generated) for key in rates(records[0])},
                matched_n=len(pairs),
                matched_cold_median_seconds=median(a['timings']['T_request'] for a, _ in pairs),
                matched_warm_median_seconds=median(b['timings']['T_request'] for _, b in pairs),
                matched_median_warm_over_cold=median(ratio(b['timings']['T_request'], a['timings']['T_request']) for a, b in pairs),
                pairs=[dict(task_id=a['task_id'], seed=a['seed'], node=a.get('node'), model=a['model'],
                    cold_attempt_id=a['attempt_id'], warm_attempt_id=b['attempt_id'],
                    cold_status=a['status'], warm_status=b['status']) for a, b in pairs],
            ))
    return groups


def load_verified(root):
    validation = json.loads((root/'analysis/validation.json').read_text())
    if validation.get('passed') is not True:
        raise ValueError('Requires passed Mac analysis/validation.json')
    expected = json.loads((root/'artifact_inventory.json').read_text())['files']
    if _inventory(root) != expected:
        raise ValueError('Raw files do not match their canonical verified inventory')
    manifest = json.loads((root/'run_manifest.json').read_text())
    records = [json.loads(path.read_text()) for path in sorted((root/'raw').glob('*/final.json'))]
    if not records or {row['system'] for row in records} - set(MODES):
        raise ValueError('Requires nonempty three-mode raw records; LMQL cannot be pooled')
    if any(not any(name in row['gpu'] for name in ('H100', 'H200')) for row in records):
        raise ValueError('This report expects the approved H100/H200 hardware')
    cold_phase = 'pilot' if manifest['phase'] == 'pilot' else 'primary'
    if any(row['phase'] not in (cold_phase, 'warm') for row in records):
        raise ValueError('Mixed cold phases in one run')
    return manifest, records, cold_phase


def request_parts(row):
    timing = row['timings']
    parts = [timing[key] for key in ('T_setup', 'T_reason', 'T_final')]
    other = timing['T_request'] - sum(parts)
    if other < -.001:
        raise ValueError('Timing components exceed request duration')
    return [*parts, max(0., other)]


def status_marker(row):
    if row['status'] == 'unsupported_schema':
        return 'R'
    if row['status'] in ('incomplete', 'reasoning_incomplete', 'context_limit'):
        return 'B'
    return '' if row['status'] == 'valid' else '!'


def schema_sort(task):
    suffix = task.rsplit('-', 1)[-1]
    return (0, int(suffix)) if suffix.isdigit() else (1, task)


def plot_schemas(records, root, cold_phase):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    if len({row['model'] for row in records}) != 1:
        raise ValueError('Per-schema panels require one model')
    gpus = sorted({row['gpu'] for row in records})
    indexed = {}
    for row in records:
        key = (row['gpu'], row['phase'], row['task_id'], row['system'])
        if key in indexed:
            raise ValueError('Multiple attempts in one per-schema bar')
        indexed[key] = row
    ymax = max(row['timings']['T_request'] for row in records)*1.15
    colors = ['#e49c2a', '#94a9bd', '#168c87', '#d2d6da']
    labels = ['Setup / compile', 'Reasoning', 'JSON generation', 'Other overhead']
    names = ['Unconstrained', 'XGrammar', 'llguidance']
    for phase in (cold_phase, 'warm'):
        if not any(row['phase'] == phase for row in records):
            continue
        fig, axes = plt.subplots(len(gpus), len(MODES), figsize=(18, 4.1*len(gpus)),
                                 sharey=True, squeeze=False)
        for gpu_index, gpu in enumerate(gpus):
            tasks = sorted({row['task_id'] for row in records if row['gpu'] == gpu}, key=schema_sort)
            for mode_index, mode in enumerate(MODES):
                ax = axes[gpu_index, mode_index]
                for x, task in enumerate(tasks):
                    row = indexed.get((gpu, phase, task, mode))
                    if row is None:
                        continue
                    bottom = 0.
                    for seconds, color in zip(request_parts(row), colors):
                        ax.bar(x, seconds, bottom=bottom, color=color, width=.72)
                        bottom += seconds
                    marker = status_marker(row)
                    if marker:
                        ax.annotate(marker, (x, bottom), xytext=(0, 4), textcoords='offset points',
                                    ha='center', fontsize=10, fontweight='bold')
                hardware = 'H200' if 'H200' in gpu else 'H100'
                ax.set_title(hardware+' · '+names[mode_index], fontsize=12)
                ax.set_xticks(range(len(tasks)), [task.rsplit('-',1)[-1] for task in tasks], fontsize=9)
                ax.set(xlabel='Schema ID', ylim=(0,ymax))
                if mode_index == 0:
                    ax.set_ylabel('Request time (seconds)')
                ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
                ax.spines[['top','right']].set_visible(False)
                if not any(row['gpu']==gpu and row['phase']==phase for row in records):
                    ax.text(.5,.5,'No samples for this GPU / phase',transform=ax.transAxes,ha='center')
        fig.suptitle('Per-schema latency · '+('primary attempt' if phase==cold_phase else 'separate warm-cache generation')+
                     ' · '+records[0]['model'].split('/')[-1]+' · reasoning on', fontsize=15)
        fig.legend(handles=[Patch(color=color,label=label) for color,label in zip(colors,labels)],
                   loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
        fig.text(.5,.04,'! = completed but invalid   B = budget / context limit   R = schema rejected before generation; unmarked = valid.\n'
                 'Schemas differ across GPUs; compare modes within each GPU. Both figures use the same time scale.',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.1,1,.89))
        for suffix in ('png','pdf'):
            fig.savefig(root/'analysis'/('schema_timing_'+('primary' if phase==cold_phase else 'warm')+'.'+suffix),dpi=180)
        plt.close(fig)


def plot_schema_comparison(records, root, cold_phase):
    import matplotlib.pyplot as plt
    gpus = sorted({row['gpu'] for row in records})
    fig, axes = plt.subplots(len(gpus), 1, figsize=(15, 4.2*len(gpus)), sharey=True, squeeze=False)
    colors = ['#4477aa', '#ee9933', '#228833']
    ymax = max(row['timings']['T_request'] for row in records)*1.15
    for index, gpu in enumerate(gpus):
        ax = axes[index,0]
        own = [row for row in records if row['gpu']==gpu and row['phase']==cold_phase]
        tasks = sorted({row['task_id'] for row in own},key=schema_sort)
        for mode_index, mode in enumerate(MODES):
            values = {row['task_id']:row for row in own if row['system']==mode}
            for x, task in enumerate(tasks):
                if task not in values:
                    continue
                row = values[task]
                position = x+(mode_index-1)*.25
                seconds = row['timings']['T_request']
                ax.bar(position,seconds,width=.23,color=colors[mode_index],
                       label=['Unconstrained','XGrammar','llguidance'][mode_index] if x==0 else None)
                marker = status_marker(row)
                if marker:
                    ax.annotate(marker,(position,seconds),xytext=(0,4),textcoords='offset points',
                                ha='center',fontsize=9,fontweight='bold')
        ax.set_title(('H200' if 'H200' in gpu else 'H100')+' · primary attempts',fontsize=13)
        ax.set_xticks(range(len(tasks)),[task.rsplit('-',1)[-1] for task in tasks],fontsize=11)
        ax.set(xlabel='Schema ID',ylabel='Total request time (seconds)',ylim=(0,ymax))
        ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.suptitle('Per-schema end-to-end latency · reasoning on',fontsize=15)
    fig.text(.5,.035,'Each bar is one primary attempt, including setup, reasoning and final generation.\n'
             '! = finished but invalid   B = budget limit   R = schema rejected before generation; unmarked = valid.\n'
             'Schemas differ across GPUs; compare modes within each GPU.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.9))
    for suffix in ('png','pdf'):
        fig.savefig(root/'analysis'/('schema_latency.'+suffix),dpi=180)
    plt.close(fig)


def plot(groups, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    gpus = sorted({group['gpu'] for group in groups})
    fig, axes = plt.subplots(len(gpus), 2, figsize=(12, 4.1*len(gpus)), squeeze=False)
    for row_index, gpu in enumerate(gpus):
        own = {group['mode']:group for group in groups if group['gpu'] == gpu}
        left, right = axes[row_index]
        hardware = 'H200' if 'H200' in gpu else 'H100'
        for index, mode in enumerate(MODES):
            group = own[mode]
            value = group['all_generated_cold_median_seconds']
            if value is not None:
                left.bar(index, value, color='#2678b2', width=.6)
                left.annotate(f"n={group['all_generated_cold_n']}/{group['assigned_cold_n']}", (index, value), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=9)
            else:
                left.text(index, .02, 'n=0', transform=left.get_xaxis_transform(), ha='center')
            if group['matched_n']:
                for offset, key, color in [(-.18, 'matched_cold_median_seconds', '#7e8b98'), (.18, 'matched_warm_median_seconds', '#e49c2a')]:
                    right.bar(index+offset, group[key], width=.34, color=color,
                              label=('Matched cold' if offset < 0 else 'Matched warm') if index == 0 else None)
                right.annotate(f"matched n={group['matched_n']}", (index, max(group['matched_cold_median_seconds'], group['matched_warm_median_seconds'])), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=9)
            else:
                right.text(index, .03, 'matched n=0', transform=right.get_xaxis_transform(), ha='center', fontsize=9)
        left.set_title(f'{hardware} — cold: all generated attempts')
        right.set_title(f'{hardware} — cold vs warm: matched cases only')
        for axis in (left, right):
            axis.set_xticks(range(len(MODES)), ['Unconstrained', 'XGrammar', 'llguidance'])
            axis.set_ylabel('Median request time (seconds)')
            axis.set_xlim(-.6, len(MODES)-.4)
            axis.set_ylim(bottom=0)
            top = axis.get_ylim()[1]
            axis.set_ylim(top=top*1.19 if top else 1)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
            axis.grid(axis='y', alpha=.2)
            axis.set_axisbelow(True)
            axis.spines[['top', 'right']].set_visible(False)
        if not any(group['matched_n'] for group in own.values()):
            right.set_yticks([])
            right.text(.5, .5, 'No matched cold/warm cases for this GPU', transform=right.transAxes, ha='center', fontsize=10)
    if any(group['matched_n'] for group in groups):
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color='#7e8b98', label='Matched cold'), Patch(color='#e49c2a', label='Matched warm')], loc='upper center', bbox_to_anchor=(.75,.91), ncol=2, frameon=False, fontsize=10)
    fig.suptitle(f'{root.name}\nRequest time includes setup, reasoning and final generation', fontsize=12)
    fig.text(.5, .025, 'Different schema assignments across GPUs: no controlled H100–H200 speedup.\nCold n = generated / assigned; unsupported/runtime failures excluded. Warm bars use matching cases only.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .93))
    for suffix in ('png', 'pdf'):
        fig.savefig(root/'analysis'/('hardware_timing.'+suffix), dpi=180)
    plt.close(fig)


def plot_distributions(records, root, cold_phase):
    """Show every matched generated case, including invalid and incomplete outputs."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    gpus = sorted({row['gpu'] for row in records})
    fig, axes = plt.subplots(len(gpus), 2, figsize=(13, 4.4*len(gpus)), squeeze=False)
    summaries = []
    colors = ['#2678b2', '#e49c2a']
    for gpu_index, gpu in enumerate(gpus):
        for mode_index, mode in enumerate(MODES):
            own = [row for row in records if row['gpu'] == gpu and row['system'] == mode
                   and row['status'] not in EXCLUDED]
            cold = {match_key(row):row for row in own if row['phase'] == cold_phase}
            warm = {match_key(row):row for row in own if row['phase'] == 'warm'}
            keys = sorted(cold.keys() & warm.keys())
            for phase_index, (phase, indexed) in enumerate((('cold', cold), ('warm', warm))):
                for metric_index, metric in enumerate(('T_request', 'T_setup')):
                    values = [indexed[key]['timings'][metric] for key in keys]
                    if not values:
                        continue
                    summaries.append(dict(gpu=gpu, mode=mode, phase=phase, metric=metric,
                        n=len(values), minimum=min(values), median=float(np.median(values)),
                        p90=float(np.quantile(values, .9)), maximum=max(values)))
                    ax = axes[gpu_index, metric_index]
                    position = mode_index + (-.19 if phase_index == 0 else .19)
                    box = ax.boxplot([values], positions=[position], widths=.29,
                                     patch_artist=True, showfliers=False, manage_ticks=False,
                                     medianprops=dict(color='#333333', linewidth=1.8))
                    box['boxes'][0].set(facecolor=colors[phase_index], alpha=.35)
                    ax.scatter(position+np.linspace(-.075,.075,len(values)), values,
                               color=colors[phase_index], s=22, alpha=.85, zorder=3)
            axes[gpu_index, 0].text(mode_index, .97, f'n={len(keys)} pairs',
                transform=axes[gpu_index, 0].get_xaxis_transform(), ha='center', va='top', fontsize=9)
        hardware = 'H200' if 'H200' in gpu else 'H100'
        for metric_index, ax in enumerate(axes[gpu_index]):
            ax.set_title(hardware+' · '+('Total request latency' if metric_index == 0 else 'Setup / compilation latency'))
            ax.set_xticks(range(3), ['Unconstrained', 'XGrammar', 'llguidance'])
            ax.set_ylabel('Seconds' if metric_index == 0 else 'Seconds (log scale)')
            if metric_index == 1:
                ax.set_yscale('log')
                ax.set_ylim(.0001, 100)
            else:
                ax.set_ylim(0, max(row['timings']['T_request'] for row in records)*1.18)
            ax.set_xlim(-.6, 2.6)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Cold versus warm distributions · Qwen3-8B · reasoning on', fontsize=15)
    fig.legend(handles=[Patch(color=color,label=label) for color,label in zip(colors, ['Cold','Warm'])],
               loc='upper center', bbox_to_anchor=(.5,.95), ncol=2, frameon=False)
    fig.text(.5,.035,'Each dot = one schema attempt; box = middle 50%, line = median, whiskers = 1.5×IQR.\n'
             'Matched cases only; invalid / incomplete attempts included; rejected schemas excluded.\n'
             'Cold = uncached schema setup with model loaded; warm = separate generation reusing setup. GPUs received different schemas.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.12,1,.91))
    for suffix in ('png','pdf'):
        fig.savefig(root/'analysis'/('latency_distributions.'+suffix), dpi=180)
    plt.close(fig)
    (root/'analysis/latency_distributions.json').write_text(json.dumps(dict(
        quantiles='p90 uses linear interpolation; small schema samples, not repeated-run tail estimates',
        groups=summaries), indent=2)+'\n')


def report(root):
    root = Path(root)
    manifest, records, cold_phase = load_verified(root)
    groups = summarize(records, cold_phase)
    dest = root/'analysis'
    columns = ['gpu', 'node', 'model', 'revision', 'task_id', 'mode', 'phase', 'seed', 'status', 'attempt_id',
               'T_request', 'T_setup', 'T_reason', 'T_final', 'reasoning_generated', 'final_generated', *rates(records[0]), 'results_url']
    with (dest/'hardware_attempts.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow(dict(gpu=row['gpu'], node=row.get('node', ''), model=row['model'], revision=row['revision'], task_id=row['task_id'], mode=row['system'],
                phase=row['phase'], seed=row['seed'], status=row['status'], attempt_id=row['attempt_id'],
                **{key:row['timings'][key] for key in ('T_request','T_setup','T_reason','T_final')},
                reasoning_generated=row['work']['reasoning_generated'], final_generated=row['work']['final_generated'], **rates(row),
                results_url='http://127.0.0.1:8771/?v=11#'+urlencode(dict(study=root.name, attempt=row['attempt_id']))))
    payload = dict(run=root.name, phase=manifest['phase'], notes=NOTES,
        inventory_sha256=sha(root/'artifact_inventory.json'), validation_sha256=sha(dest/'validation.json'),
        report_source_sha256=sha(Path(__file__)), groups=groups)
    (dest/'hardware_groups.json').write_text(json.dumps(payload, indent=2)+'\n')
    plot(groups, root)
    plot_schemas(records, root, cold_phase)
    plot_schema_comparison(records, root, cold_phase)
    plot_distributions(records, root, cold_phase)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    payload = report(args.run_dir)
    print(json.dumps(dict(run=payload['run'], groups=len(payload['groups']), output=str(args.run_dir/'analysis'))))


if __name__ == '__main__':
    main()
