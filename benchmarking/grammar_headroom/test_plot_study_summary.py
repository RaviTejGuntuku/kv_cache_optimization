import unittest
from benchmarking.grammar_headroom.plot_study_summary import taxonomy, full_context, pair_stats, eviction_summary, FOLLOWUP


def row(task='a', policy='full_kv', success=True, complete=True, model='m', decoder='none'):
    return dict(study_id=FOLLOWUP, condition=dict(model={'id':model},task_id=task,policy=policy,
                constraint_engine=decoder,retention=1 if policy=='full_kv' else .5),
                benchmark='BFCL',attempt_id=task+policy,finished_at=1,success=success,
                completion='complete' if complete else 'deadline',json_syntax_ok=True,
                schema_ok=True,bfcl_task_ok=success)


class FigureTests(unittest.TestCase):
    def test_latest_dedup_does_not_select_on_success(self):
        old=row();new=dict(row(success=False),finished_at=2)
        self.assertEqual(full_context([new,old]),[new])

    def test_pairing_excludes_incomplete_without_calling_it_wrong(self):
        rows=[row(),row(policy='fifo',success=False),row(task='b'),
              row(task='b',policy='fifo',success=False,complete=False)]
        s=pair_stats(rows)[0]
        self.assertEqual((s['matched'],s['both_complete'],s['lost'],s['full_pass'],s['evicted_pass']),(2,1,1,1,0))

    def test_schema_pool_sums_counts_not_percentages(self):
        stats = [dict(model='m', benchmark=b, decoder='none', policy='fifo', retention=.5,
                      matched=n+1, both_complete=n, full_pass=n, evicted_pass=k, lost=n-k, gained=0)
                 for b,n,k in [('SchemaBench',2,0),('JSONSchemaBench',8,6),('BFCL',4,1)]]
        pooled = next(s for s in eviction_summary(stats,'none')
                      if s['metric']=='Schema conformance' and s['policy']=='fifo' and s['retention']==.5)
        self.assertEqual((pooled['both_complete'],pooled['evicted_pass'],pooled['matched']), (10,6,12))

    def test_taxonomy_separates_semantics_from_serialization(self):
        r=row(success=False)
        self.assertEqual(taxonomy(r),'BFCL answer error')
        r['schema_ok']=False
        self.assertEqual(taxonomy(r),'Schema error')
        r['json_syntax_ok']=False
        self.assertEqual(taxonomy(r),'JSON syntax error')
        r['completion']='deadline'
        self.assertEqual(taxonomy(r),'Incomplete')


if __name__=='__main__':unittest.main()
