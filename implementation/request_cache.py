"""Bounded idle-object cache with exclusive mutable request leases.

Callers key every compilation input (schema, engine/options, tokenizer/vocabulary)
and reset request state on reuse. A leased object is absent from the cache, so
nested/concurrent requests for one key receive different objects. Capacity bounds
idle retained objects, not live requests. Factories/reset callbacks run unlocked.
"""
from collections import OrderedDict
from contextlib import contextmanager
from threading import Lock


class RequestCache:
    def __init__(self, max_entries=32):
        if max_entries < 0:
            raise ValueError('Cache capacity must be nonnegative')
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._lock = Lock()
        self._epoch = 0
        self._active = 0
        self.clear()

    def info(self):
        with self._lock:
            return dict(hits=self._hits, misses=self._misses, evictions=self._evictions,
                        bypasses=self._bypasses, entries=len(self._entries),
                        active=self._active, capacity=self.max_entries)

    def clear(self):
        """Drop idle objects/counters; outstanding leases cannot repopulate them."""
        with self._lock:
            self._entries.clear()
            self._epoch += 1
            self._hits = self._misses = self._evictions = self._bypasses = 0

    @contextmanager
    def get(self, key, factory, reset, enabled=True):
        """Lease an object; reset callback must raise if it cannot restore state.

        A request exception does not poison the cache: the object is reset before
        its next lease. Construction/reset failures are never retained.
        """
        retain = enabled and self.max_entries > 0
        with self._lock:
            epoch = self._epoch
            hit = retain and key in self._entries
            if hit:
                value = self._entries.pop(key)
                self._hits += 1
            elif retain:
                self._misses += 1
            else:
                self._bypasses += 1
            self._active += 1
        ready = False
        try:
            if hit:
                reset(value)
            else:
                value = factory()
            ready = True
            yield value
        finally:
            with self._lock:
                self._active -= 1
                if ready and retain and epoch == self._epoch:
                    # Another same-key lease may have returned first. Retain one
                    # object only, using the most recently returned request.
                    self._entries.pop(key, None)
                    if len(self._entries) >= self.max_entries:
                        self._entries.popitem(last=False)
                        self._evictions += 1
                    self._entries[key] = value
