"""Serialized CPU IPC adapter for persistent native mask sessions.

This replaces per-token subprocess construction in integration tests. A direct
serving-engine binding and batched logits application are separate work.
"""
import json
from pathlib import Path
import subprocess
from implementation.run_semantic_tasks import RUNTIME


class MaskClient:
    def __init__(self,vocabulary_file,executable=None):
        binary=Path(executable) if executable else RUNTIME.with_name('mask-server')
        self.process=subprocess.Popen([str(binary),str(vocabulary_file)],stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1)

    def command(self,**request):
        self.process.stdin.write(json.dumps(request)+'\n')
        self.process.stdin.flush()
        line=self.process.stdout.readline()
        if not line:
            raise RuntimeError('Mask server exited: '+self.process.stderr.read())
        return json.loads(line)

    def close(self):
        if self.process.stdin and not self.process.stdin.closed: self.process.stdin.close()
        try: self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill(); self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
