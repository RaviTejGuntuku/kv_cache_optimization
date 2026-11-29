"""Full-context performance figures using the user-reviewed SchemaBench CSV."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from benchmarking.grammar_headroom.plot_study_summary import (
    BENCHMARKS, COLORS, NAMES, eligible, full_context, plt, np, save, taxonomy,
)
from benchmarking.grammar_headroom.study_catalog import load_catalog

KINDS = ['Correct', 'Escape-value error', 'Schema error', 'JSON syntax error', 'BFCL answer error']
PALETTE = ['#009E73', '#E6AB02', '#D55E00', '#CC79A7', '#0072B2']


def classify(row, labels):
    if row['benchmark'] == 'SchemaBench' and row['success'] is not True:
        label = labels[row['study_id'], row['attempt_id']]
        return {'schema_error': 'Schema error', 'escape_value_error': 'Escape-value error'}[label]
    return taxonomy(row)


def performance(base, models, labels, out, filename, title):
    fig, ax = plt.subplots(figsize=(max(11, 3.4 * len(models)), 7))
    x = np.arange(len(models))
    for j, benchmark in enumerate(BENCHMARKS):
        subsets = [[r for r in base if r['condition']['model']['id'] == model
                    and r['benchmark'] == benchmark] for model in models]
        correct = [sum(r['success'] for r in subset) for subset in subsets]
        escapes = [sum(classify(r, labels) == 'Escape-value error' for r in subset) for subset in subsets]
        denominators = [len(subset) for subset in subsets]
        heights = [100 * n / d if d else 0 for n, d in zip(correct, denominators)]
        extra = [100 * n / d if d else 0 for n, d in zip(escapes, denominators)]
        positions = x + (j - 1) * .25
        color = COLORS[j]
        bars = ax.bar(positions, heights, .20, color=color, label=benchmark)
        ax.bar(positions, extra, .20, bottom=heights, facecolor='white',
               edgecolor=color, hatch='////', linewidth=1)
        for bar, n, e, d, h in zip(bars, correct, escapes, denominators, extra):
            text = f'{n}/{d}' + (f'\n+{e} escape' if e else '')
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + h + 1.5,
                    text, ha='center', va='bottom', fontsize=9)
    handles, legend_labels = ax.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#555555', hatch='////'))
    legend_labels.append('Escape-value-only failure (not a pass)')
    ax.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(.5, -.10),
              ncol=3, frameon=False, fontsize=10)
    ax.set(xticks=x, xticklabels=[NAMES[m] for m in models], ylim=(0, 118),
           yticks=range(0, 101, 20), ylabel='Share of completed tasks (%)', title=title)
    ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
    fig.text(.03, .025, 'Solid = strict passes. Hatched = SchemaBench escape-value-only failures; these remain failures.\n'
             'BFCL passes require valid schema and correct calls. Full context, no constrained decoding; unequal task coverage.', fontsize=10)
    fig.subplots_adjust(bottom=.25, top=.9, left=.08, right=.98)
    save(fig, out, filename)


def breakdown(base, models, labels, out, benchmarks, filename):
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(18 if len(benchmarks) == 3 else 12, 7.2), squeeze=False)
    for ax, benchmark in zip(axes[0], benchmarks):
        for i, model in enumerate(models):
            subset = [r for r in base if r['condition']['model']['id'] == model and r['benchmark'] == benchmark]
            counts = Counter(classify(r, labels) for r in subset)
            left = 0
            for kind, color in zip(KINDS, PALETTE):
                count = counts[kind]; width = 100 * count / len(subset) if subset else 0
                ax.barh(i, width, left=left, color=color, height=.65)
                if count and (width >= 4 or len(benchmarks) == 1):
                    ax.text(left + width / 2, i, str(count), ha='center', va='center', fontsize=9,
                            color='black' if kind == 'Escape-value error' else 'white')
                left += width
            ax.text(101, i, f'n={len(subset)}', va='center', fontsize=9)
        ax.set(title=benchmark, xlim=(0, 112), xticks=[0, 25, 50, 75, 100], xlabel='% of completed tasks',
               yticks=range(len(models)), yticklabels=[NAMES[m] for m in models])
        ax.invert_yaxis()
    fig.suptitle('Full-context task outcomes · reviewed SchemaBench classifications', fontsize=16)
    shown = [k for k in KINDS if any(classify(r, labels) == k for r in base if r['benchmark'] in benchmarks)]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=PALETTE[KINDS.index(k)]) for k in shown], shown,
               loc='lower center', bbox_to_anchor=(.5, .09), ncol=3, frameon=False)
    fig.text(.03, .025, 'Segments are exclusive; labels show counts where space permits. Mixed SchemaBench errors count as schema errors.\n'
             'Markdown fences ignored. Escape-value errors include malformed escaping and wrong copied values. Coverage differs by model.', fontsize=10)
    fig.subplots_adjust(left=.13, right=.95, bottom=.24, top=.86, wspace=.45)
    save(fig, out, filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=Path('experiments/results'))
    parser.add_argument('--classifications', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    with args.classifications.open(encoding='utf-8-sig', newline='') as f:
        reviewed = list(csv.DictReader(f))
    from urllib.parse import urlparse, parse_qs
    labels = {}
    for row in reviewed:
        study = parse_qs(urlparse(row['results_page_link']).fragment)['study'][0]
        key = study, row['attempt_id']
        assert key not in labels and row['Classification'] in ['schema_error', 'escape_value_error']
        labels[key] = row['Classification']
    base = full_context([r for r in load_catalog(args.results)['rows'] if eligible(r)])
    assert all(r['completion'] == 'complete' for r in base)
    # An absent classification is an error, never a guessed or silently omitted label.
    outcomes = [dict(study=r['study_id'], attempt=r['attempt_id'], model=r['condition']['model']['id'],
                     task=r['condition']['task_id'], benchmark=r['benchmark'], outcome=classify(r, labels),
                     strict_pass=r['success']) for r in base]
    counts = []
    for model in NAMES:
        for benchmark in BENCHMARKS:
            subset = [r for r in outcomes if r['model'] == model and r['benchmark'] == benchmark]
            counts.append(dict(model=model, benchmark=benchmark, completed=len(subset),
                               outcomes=dict(Counter(r['outcome'] for r in subset))))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    models = list(NAMES)
    performance(base, models[:4], labels, args.out, 'full_context_open', 'Open models · strict passes and escape-value failures')
    performance(base, models[4:], labels, args.out, 'full_context_closed', 'Closed models · strict passes and escape-value failures')
    breakdown(base, models, labels, args.out, BENCHMARKS, 'error_taxonomy')
    breakdown(base, models, labels, args.out, ['SchemaBench'], 'schemabench_outcomes')
    (args.out / 'statistics.json').write_text(json.dumps(dict(
        classification_csv=str(args.classifications.resolve()),
        classification_sha256=hashlib.sha256(args.classifications.read_bytes()).hexdigest(),
        selection='Latest run per model/task; full context; no constrained decoding; no pilots, reused controls or superseded attempts.',
        scoring='Strict scores unchanged. Reviewed escape errors remain failures. Mixed errors use schema_error. Compression figures are not revised.',
        counts=counts, provenance=outcomes), indent=2) + '\n')
    print(json.dumps([r for r in counts if r['benchmark'] == 'SchemaBench'], indent=2))


if __name__ == '__main__':
    main()
