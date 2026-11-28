import tempfile
import unittest
from pathlib import Path
from benchmarking.grammar_headroom.journal import Journal


class JournalTests(unittest.TestCase):
    def test_interruption_does_not_rerun_completed_cells(self):
        with tempfile.TemporaryDirectory() as root:
            journal = Journal(root)
            for i in range(2):
                journal.start({'task': i}).finish([10+i], 'complete')
            before = {p: p.read_bytes() for p in Path(root).glob('*/final*')}
            third = journal.start({'task': 2})
            third.checkpoint([12, 13], force=True)
            (third.directory / 'final.json.tmp').write_text('{broken')
            self.assertEqual(len(journal.records()), 2)
            restarted = Journal(root)
            self.assertEqual(restarted.reconcile(), [third.record['attempt_id']])
            for p, value in before.items():
                self.assertEqual(p.read_bytes(), value)
            with self.assertRaises(ValueError):
                restarted.start({'task': 0})
            retry = restarted.start({'task': 2}, retry_of=third.record['attempt_id'])
            retry.finish([12, 13, 14], 'complete')
            records = restarted.records()
            self.assertEqual(len(records), 4)
            self.assertEqual(sum(r['completion'] == 'complete' for r in records), 3)
            partial = next(r for r in records if r['completion'] != 'complete')
            self.assertEqual(partial['output_ids'], [12, 13])

    def test_corruption_is_never_silently_reused(self):
        with tempfile.TemporaryDirectory() as root:
            journal = Journal(root)
            attempt = journal.start({'task': 0})
            attempt.finish([1], 'complete')
            (attempt.directory / 'final.json').write_text('{}')
            with self.assertRaises(ValueError):
                journal.records()


if __name__ == '__main__':
    unittest.main()
