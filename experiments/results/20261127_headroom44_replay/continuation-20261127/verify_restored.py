"""Read-only verification before resuming the immutable remote ledger."""
import hashlib
import json
from pathlib import Path
from implementation.headroom_replay import MODEL_REGISTRY, attempt_state, load_inputs, plan

root = Path('/workspace/headroom-replay')
inventory = json.loads((root / 'continuation-20261127/baseline-artifact-hashes.json').read_text())
for item in inventory['artifacts']:
    data = (root / item['path']).read_bytes()
    assert len(data) == item['bytes'], item['path']
    assert hashlib.sha256(data).hexdigest() == item['sha256'], item['path']
_, manifest, _, hashes = load_inputs()
total = dict(pending=0, completed=0, interrupted_unmeasured=0)
for model, _ in MODEL_REGISTRY:
    counts = dict.fromkeys(total, 0)
    for cell in plan(manifest, model, hashes):
        counts[attempt_state(root, cell)] += 1
    print(model, counts, flush=True)
    for name, count in counts.items():
        total[name] += count
assert total == dict(pending=511, completed=365, interrupted_unmeasured=4), total
print('RESTORED_LEDGER_VERIFIED', len(inventory['artifacts']), total, flush=True)
