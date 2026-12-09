"""Show overlapping runtime component measurements without stacking them."""
import argparse
import csv
from pathlib import Path
import statistics


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((root / 'component-observations.csv').open()))
    rows = [r for r in rows if r['regime'] == 'precompiled']
    tasks = sorted({r['task'] for r in rows})
    fields = [('components.final_decode_gpu_seconds', 'GPU decode'),
              ('components.final_prefill_gpu_seconds', 'GPU prefill'),
              ('components.mask_host_seconds', 'Host mask'),
              ('semantic_mask_setup_seconds', 'Mask setup'),
              ('timing.context_admission_seconds', 'Admission'),
              ('timing.validation_seconds', 'Validation')]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, task in zip(axes.flat, tasks):
        for arm, offset, color in [('control', -.18, '#64748b'), ('optimized', .18, '#148a82')]:
            subset = [r for r in rows if r['task'] == task and r['arm'] == arm]
            means = [statistics.mean(float(r[k]) for r in subset if r.get(k)) for k, _ in fields]
            ax.barh([i + offset for i in range(len(fields))], means, height=.32, color=color, label=arm.title())
        ax.set_yticks(range(len(fields)), [label for _, label in fields])
        ax.invert_yaxis()
        ax.set_title(task, fontweight='bold')
        ax.set_xlabel('Mean seconds per request')
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    axes.flat[0].legend()
    fig.suptitle('Precompiled runtime diagnostics · Mistral Nemo · A40', fontsize=17, fontweight='bold')
    fig.text(.5, .015, 'Timers overlap and are not additive. Bars show measured means, not a disjoint latency breakdown.', ha='center')
    fig.tight_layout(rect=[0, .04, 1, .95])
    for suffix in ['png', 'svg']:
        fig.savefig(root / ('runtime-components.' + suffix), dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    render(parser.parse_args().root)
