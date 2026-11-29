"""Plot each original attempt once, replacing cutoff outcomes with continuations."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SYSTEMS = ['unconstrained', 'xgrammar', 'llguidance']
NAMES = ['Unconstrained', 'XGrammar', 'llguidance']
OUTCOMES = ['Schema-valid', 'Schema-invalid', 'Invalid JSON / framing',
            'Final-output timeout', 'Reasoning timeout', 'Schema rejected']
COLORS = ['#20856c', '#b94d67', '#e58b38', '#5277b5', '#8b6aac', '#a7afb9']
MODELS = {
    'Qwen/Qwen3-8B': 'Qwen3-8B',
    'Qwen/Qwen3-14B': 'Qwen3-14B',
    'mistralai/Mistral-7B-Instruct-v0.3': 'Mistral-7B',
    'mistralai/Mistral-Small-24B-Instruct-2501': 'Mistral-Small-24B',
}
CAUSES = {
    'final_whitespace_loop': 'Timeout: whitespace only',
    'final_repeated_property_names': 'Timeout: repeated property names',
    'final_regex_missing_version_segment': 'Timeout: regex string trap',
    'final_regex_wrong_closing_marker': 'Timeout: regex string trap',
    'final_escaped_property_name_loop': 'Timeout: corrupted property name',
    'final_comment_inside_property_name': 'Timeout: corrupted property name',
    'final_nested_growth_after_property_corruption': 'Timeout: nested / array growth',
    'final_array_growth_after_property_corruption': 'Timeout: nested / array growth',
    'reasoning_base64_expansion': 'Timeout: base64 reasoning expansion',
    'reasoning_repetitive_schema_walk': 'Timeout: repetitive schema reasoning',
    'reasoning_exhaustive_schema_walk': 'Timeout: exhaustive walkthrough → final',
}


def sealed_rows(root, pattern):
    seals = {r['path']: r['sha256'] for r in json.loads(
        (root/'artifact_inventory.json').read_text())['files']}
    rows = []
    for path in sorted(root.glob(pattern)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == seals[str(path.relative_to(root))]
        rows.append(json.loads(path.read_text()))
    return rows


def main(source, followup):
    original = sealed_rows(source, 'raw/*/final.json')
    resumed = {r['attempt_id']: r for r in sealed_rows(followup, 'worker-*/raw/*/final.json')}
    scored = {r['attempt_id']: r for r in json.loads((followup/'analysis/cases.json').read_text())}
    assert len(original) == 528 and len(resumed) == len(scored) == 53
    assert set(resumed) == set(scored)
    causes = {r['attempt_id']: r['cause'] for r in csv.DictReader(
        (source/'analysis/completion_dive/cases.csv').open())}
    initial = {'valid': OUTCOMES[0], 'schema_error': OUTCOMES[1],
               'json_error': OUTCOMES[2], 'unsupported_schema': OUTCOMES[5]}
    rows = []
    for row in original:
        attempt = row['attempt_id']
        if attempt in resumed:
            result = scored[attempt]
            assert row['status'] in ('incomplete', 'reasoning_incomplete')
            assert result['system'] == row['system']
            outcome = result['outcome']
            if outcome == 'completed_invalid':
                # Syntax/framing errors have a kind; schema violations a validator.
                outcome = OUTCOMES[2] if any('kind' in e for e in result['errors']) else OUTCOMES[1]
            else:
                outcome = {'valid_completion': OUTCOMES[0], 'final_wall_timeout': OUTCOMES[3],
                           'reasoning_wall_timeout': OUTCOMES[4]}[outcome]
        else:
            outcome = initial[row['status']]
        category = CAUSES[causes[attempt]] if outcome in OUTCOMES[3:5] else outcome
        rows.append(dict(attempt_id=attempt, model=row['model'], task_id=row['task_id'],
                         system=row['system'], outcome=outcome,
                         taxonomy=category, used_followup=attempt in resumed))
    counts = Counter((r['system'], r['outcome']) for r in rows)
    taxonomy = Counter((r['system'], r['taxonomy']) for r in rows if r['outcome'] != OUTCOMES[0])
    assert all(sum(counts[s, o] for o in OUTCOMES) == 176 for s in SYSTEMS)
    assert sum(counts[s, OUTCOMES[0]] for s in SYSTEMS) == 371
    assert sum(taxonomy.values()) == 157
    dest = followup/'analysis/combined_outcomes'
    dest.mkdir(exist_ok=True)
    with (dest/'attempts.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {s: {o: counts[s, o] for o in OUTCOMES} for s in SYSTEMS}
    (dest/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                         'axes.spines.top': False, 'axes.spines.right': False})

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(left=.16, right=.97, top=.76, bottom=.32)
    fig.suptitle('Outcomes after the continuation experiment', x=.16, ha='left',
                 y=.97, fontsize=20, fontweight='bold')
    fig.text(.16, .87, '176 attempts per system · 4 models × 44 schemas · each attempt counted once', color='#505761')
    left = np.zeros(3)
    for outcome, color in zip(OUTCOMES, COLORS):
        values = np.array([counts[s, outcome] for s in SYSTEMS])
        ax.barh(np.arange(3), values, left=left, height=.6, label=outcome, color=color)
        for i, value in enumerate(values):
            if value:
                ax.text(left[i]+value/2, i, str(value), ha='center', va='center',
                        color='white' if color != COLORS[-1] else '#19212a', fontsize=11, fontweight='bold')
        left += values
    ax.set(yticks=np.arange(3), yticklabels=NAMES, xlim=(0, 176), xlabel='Number of attempts')
    ax.invert_yaxis()
    ax.set_xticks([0, 44, 88, 132, 176])
    ax.legend(loc='upper left', bbox_to_anchor=(-.01, -.25), ncol=3, frameon=False, fontsize=11)
    fig.text(.16, .025, 'Cutoff outcomes replaced with follow-up results: no new-token cap; 5 additional minutes per request.', fontsize=10, color='#505761')
    save(fig, dest, 'outcomes_by_system')

    labels = [OUTCOMES[1], OUTCOMES[2], OUTCOMES[5]] + list(dict.fromkeys(CAUSES.values()))
    matrix = np.array([[taxonomy[s, label] for s in SYSTEMS] for label in labels])
    fig, ax = plt.subplots(figsize=(12, 9))
    fig.subplots_adjust(left=.46, right=.89, top=.82, bottom=.17)
    fig.suptitle('Error taxonomy after follow-up', x=.05, ha='left', y=.97,
                 fontsize=21, fontweight='bold')
    fig.text(.05, .91, 'All 157 unsuccessful attempts · mutually exclusive categories · cell values are counts', color='#505761')
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max(matrix.max(), 1), aspect='auto')
    ax.set(xticks=np.arange(3), xticklabels=NAMES, yticks=np.arange(len(labels)), yticklabels=labels)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0, pad=12)
    for i in range(len(labels)):
        for j in range(3):
            value = matrix[i, j]
            ax.text(j, i, str(value), ha='center', va='center', fontsize=14,
                    color='white' if value > matrix.max()*.5 else '#15344b', fontweight='bold')
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.05, .09, 'Timeout mechanisms use the initial prefix diagnosis; follow-up measures whether generation finished.\nWhitespace-only persistence was verified directly for all 24 whitespace cases.\nTimeout means unfinished after five additional minutes, not proven infinite generation.',
             fontsize=11, color='#505761', linespacing=1.6)
    save(fig, dest, 'error_taxonomy_by_system')
    plot_models(rows, labels, counts, taxonomy, dest)
    print(json.dumps(summary, indent=2))


def plot_models(rows, labels, aggregate, aggregate_taxonomy, dest):
    counts = Counter((r['model'], r['system'], r['outcome']) for r in rows)
    taxonomy = Counter((r['model'], r['system'], r['taxonomy'])
                       for r in rows if r['outcome'] != OUTCOMES[0])
    assert {r['model'] for r in rows} == set(MODELS)
    for model in MODELS:
        for system in SYSTEMS:
            group = [r for r in rows if r['model'] == model and r['system'] == system]
            assert len(group) == len({r['task_id'] for r in group}) == 44
    assert all(sum(counts[m, s, o] for m in MODELS) == aggregate[s, o]
               for s in SYSTEMS for o in OUTCOMES)
    assert all(sum(taxonomy[m, s, label] for m in MODELS) == aggregate_taxonomy[s, label]
               for s in SYSTEMS for label in labels)
    summary = {m: {s: {'outcomes': {o: counts[m, s, o] for o in OUTCOMES},
                       'taxonomy': {label: taxonomy[m, s, label] for label in labels}}
                   for s in SYSTEMS} for m in MODELS}
    (dest/'per_model_summary.json').write_text(json.dumps(summary, indent=2)+'\n')

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.subplots_adjust(left=.12, right=.97, top=.81, bottom=.22, wspace=.4, hspace=.6)
    fig.suptitle('Outcomes by model after follow-up', x=.06, ha='left', y=.97,
                 fontsize=24, fontweight='bold')
    fig.text(.06, .91, '44 schemas per model and system · original cutoff outcomes replaced with continuation results',
             fontsize=14, color='#505761')
    for ax, (model, name) in zip(axes.flat, MODELS.items()):
        left = np.zeros(3)
        for outcome, color in zip(OUTCOMES, COLORS):
            values = np.array([counts[model, s, outcome] for s in SYSTEMS])
            ax.barh(np.arange(3), values, left=left, height=.6, label=outcome, color=color)
            for i, value in enumerate(values):
                if value:
                    ax.text(left[i]+value/2, i, str(value), ha='center', va='center',
                            color='white' if color != COLORS[-1] else '#19212a',
                            fontsize=10, fontweight='bold')
            left += values
        ax.set(yticks=np.arange(3), yticklabels=NAMES, xlim=(0, 44), xticks=[0, 11, 22, 33, 44])
        ax.invert_yaxis()
        ax.set_title(name, loc='left', fontweight='bold', fontsize=16, pad=15)
        ax.set_xlabel('Number of attempts', fontsize=11)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, .075),
               ncol=3, frameon=False, fontsize=13)
    fig.text(.06, .025, 'Timeout = unfinished after 5 additional minutes, without a new-token cap. Each original attempt is counted once.',
             fontsize=12, color='#505761')
    save(fig, dest, 'outcomes_by_model')

    columns = [(m, s) for m in MODELS for s in SYSTEMS]
    matrix = np.array([[taxonomy[m, s, label] for m, s in columns] for label in labels])
    fig, ax = plt.subplots(figsize=(17, 10))
    fig.subplots_adjust(left=.37, right=.97, top=.76, bottom=.17)
    fig.suptitle('Error taxonomy by model after follow-up', x=.035, ha='left', y=.97,
                 fontsize=24, fontweight='bold')
    fig.text(.035, .91, 'Counts per 44 attempts · mutually exclusive categories · U = Unconstrained, X = XGrammar, L = llguidance',
             fontsize=13, color='#505761')
    maximum = max(matrix.max(), 1)
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=maximum, aspect='auto')
    ax.set(xticks=np.arange(12), xticklabels=['U', 'X', 'L']*4,
           yticks=np.arange(len(labels)), yticklabels=labels)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0, pad=10)
    for index, name in enumerate(MODELS.values()):
        ax.text(index*3+1, 1.105, name, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=13, fontweight='bold')
    for i in range(len(labels)):
        for j in range(12):
            value = matrix[i, j]
            ax.text(j, i, str(value), ha='center', va='center', fontsize=12,
                    color='white' if value > maximum*.5 else '#15344b', fontweight='bold')
    ax.set_xticks(np.arange(-.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='minor', length=0)
    for boundary in [2.5, 5.5, 8.5]:
        ax.axvline(boundary, color='white', linewidth=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.035, .065, 'Timeout mechanisms retain the initial prefix diagnosis; all 24 whitespace cases were verified to add only whitespace.\nReasoning runs without JSON constraints. Five-minute timeouts do not prove infinite generation.\nSchema rejection is a coverage category; schema-invalid means a completed JSON document failed validation.',
             fontsize=12, color='#505761', linespacing=1.6)
    save(fig, dest, 'error_taxonomy_by_model')


def save(fig, dest, name):
    for ext in ['png', 'pdf']:
        fig.savefig(dest/(name+'.'+ext), dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--followup', type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.followup)
