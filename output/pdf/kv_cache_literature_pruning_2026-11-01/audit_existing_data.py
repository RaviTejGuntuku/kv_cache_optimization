"""CPU-only audit of already-synced results; no model or remote execution."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
oracle_path = ROOT / 'studies/results/runpod-paired-main-20260930T1448Z_analysis/point_summary.csv'
rows = list(csv.DictReader(oracle_path.open()))
selected = []
for b, k in [(1, 16), (1, 1008), (4, 1008), (16, 128), (16, 256), (32, 128)]:
    pair = {r['server']: r for r in rows if r['sweep'] == 'monotonic' and int(r['B']) == b and int(r['K']) == k}
    h, o = pair['instrumented_sglang_hicache'], pair['hbm_oracle']
    hv, ov = float(h['prefill_ms_mean']), float(o['prefill_ms_mean'])
    selected.append(dict(B=b, K=k, hicache_ms=hv, oracle_ms=ov,
                         gap_ms=hv-ov, reduction_pct=100*(hv-ov)/hv,
                         gap_ci95=[float(h['oracle_prefill_latency_gap_ms_ci95_low']), float(h['oracle_prefill_latency_gap_ms_ci95_high'])],
                         reported_stall_ms=float(h['stall_ms_mean'])))

trace_root = ROOT / 'experiments/results/20261020T123200Z__cfg_attention_study'
screens = []
for run_path in sorted(trace_root.glob('*-constrained/run.json')):
    run = json.loads(run_path.read_text())
    raw_margins, legal_margins, sizes = [], [], []
    rejected_top = 0
    chosen_checked = 0
    for mask_path in sorted(run_path.parent.glob('*.mask.npy')):
        step = int(mask_path.name.split('.')[0])
        logits = np.load(mask_path.with_name(f'{step:06d}.logits.npy'), mmap_mode='r').reshape(-1)
        words = np.load(mask_path).reshape(-1).astype(np.uint32)
        legal = ((words[:, None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(-1).astype(bool)[:len(logits)]
        assert len(legal) == len(logits) and legal.any()
        top = int(np.argmax(logits))
        rejected_top += int(not legal[top])
        if step < len(run['output_ids']):
            assert legal[run['output_ids'][step]], (run['task_id'], step)
            chosen_checked += 1
        sizes.append(int(legal.sum()))
        best = np.partition(logits, -2)[-2:]
        raw_margins.append(float(best.max()-best.min()))
        if legal.sum() > 1:
            best = np.partition(logits[legal], -2)[-2:]
            legal_margins.append(float(best.max()-best.min()))
    screens.append(dict(task=run['task_id'], steps=len(sizes), chosen_token_mask_checks=chosen_checked,
                        raw_top_excluded=rejected_top, singleton_steps=sum(n == 1 for n in sizes),
                        median_legal_tokens=float(np.median(sizes)),
                        median_raw_margin=float(np.median(raw_margins)),
                        median_legal_margin_non_singleton=float(np.median(legal_margins))))

audit = dict(execution='Local CPU arithmetic on stored artifacts only. No model execution.',
             oracle_csv_sha256=hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
             oracle_selected_monotonic=selected,
             all_hicache_capacity_deferrals_zero=all(float(r['capacity_deferrals_mean']) == 0 for r in rows if r['server'] == 'instrumented_sglang_hicache'),
             grammar_mask_screen=screens,
             limitations=['Oracle gap is not causally attributed to transfer.',
                          'Mask margins do not measure KV perturbations or end-to-end semantic quality.',
                          'Five deterministic tasks are an exploratory screen, not an independent sample of tasks.'])
(HERE / 'existing_data_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
print(json.dumps(audit, indent=2))
