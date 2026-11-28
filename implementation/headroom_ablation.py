"""Explicit, immutable configurations for prompt/budget experiments."""
import json
from pathlib import Path

ANSWER_BUDGETS = (4096, 8192, 16384)
INTERFACES = ('full', 'concise-v1', 'sequential-holes-v1')


def configure_cells(cells, experiment_id=None, answer_tokens=4096, interface='full', *, mask_mode=2, measure_mass=True):
    from implementation.headroom_replay import digest
    if answer_tokens not in ANSWER_BUDGETS or interface not in INTERFACES:
        raise ValueError('Unsupported ablation configuration')
    if type(mask_mode) is not int or mask_mode not in (0, 1, 2):
        raise ValueError('mask_mode must be 0, 1, or 2')
    if interface != 'sequential-holes-v1' and (mask_mode != 2 or not measure_mass):
        raise ValueError('Mask options require sequential-holes-v1')
    if not experiment_id:
        if answer_tokens != 4096 or interface != 'full':
            raise ValueError('Changed prompts/budgets require --experiment-id and a separate output ledger')
        return cells
    if not experiment_id.strip():
        raise ValueError('Experiment ID must not be blank')
    configured = []
    for cell in cells:
        if cell['phase'] != 'primary':
            raise ValueError('Ablation cannot be combined with post-fix reruns')
        config = dict(experiment_id=experiment_id, answer_tokens=answer_tokens,
                      reasoning_tokens=4096, request_seconds=600,
                      hole_prompt_interface=interface if cell['system'] == 'ours' else 'not_applicable')
        if interface == 'sequential-holes-v1' and cell['system'] == 'ours':
            config.update(reasoning_tokens=0, mask_mode=mask_mode, measure_mass=measure_mass)
        configured.append(dict(cell, phase='prompt_budget_ablation',
            primary_attempt_id=cell['attempt_id'], experiment_config=config,
            attempt_id=digest(['headroom-prompt-budget-ablation-v1', cell['attempt_id'], config])[:24]))
    return configured


def check_output_ledger(root, experiment_id, hashes, *, create=False):
    """Ablation and primary records must never share an output directory."""
    from implementation.headroom_replay import write_immutable
    root = Path(root)
    marker = root / 'ablation-contract.json'
    if not experiment_id:
        if marker.exists():
            raise ValueError('Primary replay cannot write into an ablation ledger')
        return
    contract = dict(experiment_id=experiment_id, **hashes, answer_budgets=list(ANSWER_BUDGETS),
                    reasoning_tokens=4096, request_seconds=600, retries=0)
    if marker.exists():
        if json.loads(marker.read_text()) != contract:
            raise ValueError('Ablation ledger contract mismatch')
    else:
        if any((root / name).exists() for name in ('attempts', 'started', 'runs', 'session.json')):
            raise ValueError('Use a separate fresh ablation output directory')
        if create:
            write_immutable(marker, contract)
