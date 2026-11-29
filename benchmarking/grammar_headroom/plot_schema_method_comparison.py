"""Plot weekend schema conformance by model, with full-suite and shared-schema views."""
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .analyze_schema_stress import verify


def main():
    root = Path('experiments/results/20261109T091632Z__schema_stress_full')
    verify(root)
    rows = [json.loads(p.read_text()) for p in (root/'raw').glob('*/final.json')]
    models = ['Qwen/Qwen3-8B', 'Qwen/Qwen3-14B',
              'mistralai/Mistral-7B-Instruct-v0.3',
              'mistralai/Mistral-Small-24B-Instruct-2501']
    support_sets = [{r['task']['task_id'] for r in rows
                     if r['model']['id'] == model and r['setting']['id'] == 'd1-s0'
                     and r['status'] != 'unsupported_schema'} for model in models]
    assert all(tasks == support_sets[0] for tasks in support_sets)
    supported = support_sets[0]
    categories = ['Valid', 'Schema violation', 'Malformed JSON', 'Unfinished', 'Unsupported schema']
    colors = ['#16856b', '#dc8c32', '#ad5795', '#609dca', '#b7bec5']
    summaries = {}
    fig, axes = plt.subplots(len(models), 2, figsize=(14, 10))
    fig.suptitle('Schema conformance by model · weekend study · reasoning on', fontsize=15, y=.98)
    fig.legend(handles=[Patch(facecolor=c, label=k) for k, c in zip(categories, colors)],
               loc='upper center', bbox_to_anchor=(.5, .95), ncol=5, frameon=False, fontsize=10)
    for model_index, model in enumerate(models):
        for column, tasks in enumerate((None, supported)):
            ax = axes[model_index, column]
            total = 24 if tasks is None else len(tasks)
            panel = {}
            for y, setting, label in [(1, 'd0-s0', 'Unconstrained'), (0, 'd1-s0', 'llguidance')]:
                counts = collections.Counter()
                for r in rows:
                    if r['model']['id'] != model or r['setting']['id'] != setting:
                        continue
                    if tasks is not None and r['task']['task_id'] not in tasks:
                        continue
                    status = r['status']
                    category = {'valid': 'Valid', 'incomplete': 'Unfinished',
                                'unsupported_schema': 'Unsupported schema'}.get(status)
                    if category is None:
                        assert status in ['schema_error', 'escape_value_error']
                        category = 'Schema violation' if r['json_syntax_ok'] else 'Malformed JSON'
                    counts[category] += 1
                assert sum(counts.values()) == total
                panel[label] = dict(counts)
                left = 0
                for category, color in zip(categories, colors):
                    value = counts[category]
                    if value:
                        ax.barh(y, value, left=left, color=color, height=.48)
                        ax.text(left+value/2, y, str(value), ha='center', va='center', fontsize=10)
                    left += value
            scope = 'All 24 schemas' if tasks is None else f'Same {len(tasks)} accepted schemas'
            summaries.setdefault(model, {})[scope] = panel
            ax.set(title=model.split('/')[-1]+' · '+scope, xlim=(0, total), ylim=(-.5, 1.5))
            ax.set_xticks(range(0, total+1, 4 if tasks is None else 1))
            ax.set_yticks([1, 0], ['Unconstrained', 'llguidance'])
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.tick_params(axis='y', length=0)
            ax.set_axisbelow(True)
            ax.grid(axis='x', alpha=.16)
            if model_index == len(models)-1:
                ax.set_xlabel('Number of schemas')
    fig.text(.5, .025, 'One attempt per model / schema / mode. Left: all 24 schemas; right: identical 7-schema subset for both modes.\n'
             'Unsupported = rejected before generation; unfinished = generation did not complete. Custom filler excluded.',
             ha='center', fontsize=10)
    fig.subplots_adjust(left=.11, right=.98, top=.87, bottom=.10, wspace=.35, hspace=.65)
    dest = root/'analysis'
    for extension in ['png', 'pdf']:
        fig.savefig(dest/f'method_comparison.{extension}', dpi=180)
    plt.close(fig)
    (dest/'method_comparison.json').write_text(json.dumps(summaries, indent=2)+'\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
