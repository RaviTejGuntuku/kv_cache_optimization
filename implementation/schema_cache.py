"""Bounded process-local cache for successful native schema compilations.

Keys preserve exact source/argument bytes, including property order and dialect.
Serialized values are private in-memory snapshots, never untrusted disk input.
Mutable request state must not be stored in this cache.
"""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from pathlib import Path
import pickle
from threading import Lock


class CompiledSchemaCache:
    def __init__(self, max_entries=128, max_bytes=64 * 1024 * 1024):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError('Cache limits must be nonnegative')
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._entries = OrderedDict()
        self._lock = Lock()
        self._disabled = ContextVar('schema_cache_disabled', default=False)
        self.clear()

    def clear(self):
        """Drop entries and reset counters; call between cold measurements."""
        with self._lock:
            self._entries.clear()
            self._bytes = 0
            self._hits = self._misses = self._evictions = self._bypasses = 0

    def info(self):
        with self._lock:
            return dict(hits=self._hits, misses=self._misses, evictions=self._evictions,
                        bypasses=self._bypasses, entries=len(self._entries), bytes=self._bytes,
                        max_entries=self.max_entries, max_bytes=self.max_bytes)

    @contextmanager
    def disabled(self):
        """Bypass reads and writes in this context, preserving warm entries."""
        token = self._disabled.set(True)
        try:
            yield
        finally:
            self._disabled.reset(token)

    @staticmethod
    def _identity(compiler, source, arguments):
        # Hash contents on every lookup: replacing a compiler in place must not
        # reuse plans, even when file size and timestamps happen to be unchanged.
        return (hashlib.sha256(Path(compiler).read_bytes()).digest(),
                hashlib.sha256(Path(source).read_bytes()).digest(), tuple(arguments))

    def compile(self, compiler, source, arguments, produce, *, enabled=True):
        if not enabled or self._disabled.get():
            with self._lock:
                self._bypasses += 1
            return produce()
        key = self._identity(compiler, source, arguments)
        with self._lock:
            if key in self._entries:
                payload, _ = self._entries[key]
                self._entries.move_to_end(key)
                self._hits += 1
                return pickle.loads(payload)
            self._misses += 1
        result = produce()
        if result.get('status') != 'compiled':
            return result
        # Do not publish an entry if a build/source edit occurred while compiling.
        if key != self._identity(compiler, source, arguments):
            return result
        payload = pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)
        size = len(payload) + len(pickle.dumps(key, protocol=pickle.HIGHEST_PROTOCOL))
        if not self.max_entries or size > self.max_bytes:
            return result
        with self._lock:
            if key in self._entries:
                self._bytes -= self._entries.pop(key)[1]
            while self._entries and (len(self._entries) >= self.max_entries or
                                     self._bytes + size > self.max_bytes):
                _, (_, old_size) = self._entries.popitem(last=False)
                self._bytes -= old_size
                self._evictions += 1
            self._entries[key] = (payload, size)
            self._bytes += size
        return result
