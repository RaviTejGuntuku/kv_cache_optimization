"""One native execution stack per document, suspended at synchronous holes."""
import subprocess
from implementation.run_semantic_tasks import RUNTIME, exact_json, parse_final


class RuntimeSession:
    def __init__(self, artifact, executable=RUNTIME, on_ready=None, *, expose_prefix=False, stream=False, semantic=False):
        if semantic and (stream or expose_prefix):
            raise ValueError('INCOMPATIBLE_RUNTIME_INTERFACES')
        mode = '--interactive-semantic' if semantic else '--interactive-stream' if stream else '--interactive-prefix' if expose_prefix else '--interactive'
        if on_ready is not None:
            mode += '-ready'
        self.process = subprocess.Popen(
            [str(executable), str(artifact), mode],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1)
        if on_ready is not None:
            try:
                ready = self.receive()
                if ready.get('status') != 'ready':
                    raise RuntimeError('Runtime initialization failed: '+str(ready))
                on_ready()
                self.send({'op':'start'})
            except BaseException:
                self.close()
                raise

    def receive(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Native runtime exited without a response: ' +
                               self.process.stderr.read())
        return parse_final(line)

    def send(self, answer):
        self._send_serialized(exact_json(answer))

    def _send_serialized(self, payload):
        """Send trusted, already serialized compiler-owned protocol data."""
        self.process.stdin.write(payload + '\n')
        self.process.stdin.flush()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
