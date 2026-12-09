"""Prepare manifests for the existing comparison runner; does not launch a GPU."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('output', type=Path)
a = p.parse_args()
base = Path('experiments/specs/revised_semantic60')
manifest = json.loads((base / 'tasks.json').read_text())
split = json.loads((base / 'split.json').read_text())
task = json.loads(Path(__file__).with_name('task.json').read_text())
assert task['id'] not in {t['id'] for t in manifest['tasks']}
manifest['tasks'].append(task)
# The existing runner requires three nonempty partitions even for --stage compare.
# Preserve the corpus split; --ids selects the single flight request for execution.
split['screen'].append(task['id'])
if split.get('family_by_id'):
    split['family_by_id'][task['id']] = task['id']
a.output.mkdir(parents=True, exist_ok=False)
raw = (json.dumps(manifest, indent=2) + '\n').encode()
(a.output / 'tasks.json').write_bytes(raw)
split['task_manifest_sha256'] = hashlib.sha256(raw).hexdigest()
(a.output / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
print(a.output)
