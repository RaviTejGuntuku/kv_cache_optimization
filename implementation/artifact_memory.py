"""Process-tree memory estimates, including native children; no Python-only proxy."""
import os
import threading
import psutil


def snapshot(full=True):
    root = psutil.Process(os.getpid())
    rows = []
    for process in [root] + root.children(recursive=True):
        try:
            row = dict(pid=process.pid, rss_bytes=process.memory_info().rss)
            if full:
                try:
                    detail = process.memory_full_info()
                    for field in ('uss', 'pss'):
                        if hasattr(detail, field):row[field+'_bytes'] = getattr(detail, field)
                except psutil.AccessDenied:
                    pass  # RSS remains useful when private-page details are unavailable.
            rows.append(row)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    result = dict(processes=rows, summed_rss_bytes=sum(r['rss_bytes'] for r in rows))
    for field in ('uss_bytes', 'pss_bytes'):
        if rows and all(field in row for row in rows):
            result['summed_'+field] = sum(row[field] for row in rows)
    return result


class MemoryProbe:
    def __init__(self, interval=.1):
        self.before = snapshot()
        self.peak = self.before['summed_rss_bytes']
        self.interval, self.samples = interval, 1
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._sample, daemon=True)
        self.worker.start()

    def _sample(self):
        while not self.stop.wait(self.interval):
            self.peak = max(self.peak, snapshot(full=False)['summed_rss_bytes'])
            self.samples += 1

    def finish(self):
        self.stop.set()
        self.worker.join()
        after = snapshot()
        return dict(before=self.before, after=after,
            retained_rss_delta_bytes=after['summed_rss_bytes']-self.before['summed_rss_bytes'],
            sampled_peak_summed_rss_bytes=max(self.peak, after['summed_rss_bytes']),
            interval_seconds=self.interval, samples=self.samples,
            note='Process-tree RSS may double-count shared pages; deltas include allocator retention. '
                 'Short peaks may be missed. USS/PSS snapshots are included when available.')
