"""Durable per-attempt raw journal; no GPU analysis or fake KV resume."""
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as f:
        json.dump(value, f, separators=(',', ':'))
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def condition_id(condition):
    return hashlib.sha256(json.dumps(condition, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class Journal:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def records(self):
        records = []
        for path in sorted(self.root.glob('*/final.json')):
            seal = path.with_suffix('.sha256')
            if not seal.exists():
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != seal.read_text().strip():
                raise ValueError(f'Checksum mismatch: {path}')
            records.append(json.loads(path.read_text()))
        return records

    def finalized(self, condition):
        ident = condition_id(condition)
        return any(r['condition_id'] == ident for r in self.records())

    def start(self, condition, retry_of=None):
        if retry_of is None and self.finalized(condition):
            raise ValueError('Condition already finalized; explicit retry provenance required')
        ident = condition_id(condition)
        attempt = ident[:16] + '-' + uuid.uuid4().hex[:12]
        directory = self.root / attempt
        directory.mkdir()
        record = dict(condition=condition, condition_id=ident, attempt_id=attempt,
                      retry_of=retry_of, state='running', started_at=time.time())
        atomic_json(directory / 'checkpoint.json', dict(record, output_ids=[]))
        return Attempt(directory, record)

    def reconcile(self):
        """Call only at process startup after proving the previous worker exited."""
        recovered = []
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir() or (directory / 'final.sha256').exists():
                continue
            checkpoint = directory / 'checkpoint.json'
            if checkpoint.exists():
                record = json.loads(checkpoint.read_text())
                attempt = Attempt(directory, record)
                attempt.finish(record.get('output_ids', []), 'infrastructure_error',
                               recovery='Previous worker exited without a sealed final record')
                recovered.append(record['attempt_id'])
        return recovered


class Attempt:
    def __init__(self, directory, record):
        self.directory, self.record = directory, record
        self.last_checkpoint = 0

    def checkpoint(self, output_ids, step=None, force=False):
        now = time.time()
        if force or now - self.last_checkpoint >= 15:
            atomic_json(self.directory / 'checkpoint.json',
                        dict(self.record, output_ids=list(output_ids), updated_at=now, step=step))
            self.last_checkpoint = now

    def finish(self, output_ids, completion, **extra):
        record = dict(self.record, output_ids=list(output_ids), completion=completion,
                      state='completed' if completion == 'complete' else 'interrupted',
                      finished_at=time.time(), **extra)
        path = self.directory / 'final.json'
        atomic_json(path, record)
        # A record is committed only after its checksum is atomically installed.
        seal = path.with_suffix('.sha256')
        temporary = seal.with_suffix('.tmp')
        with temporary.open('w') as f:
            f.write(hashlib.sha256(path.read_bytes()).hexdigest() + '\n')
            f.flush()
            os.fsync(f.fileno())
        temporary.replace(seal)
        return record
