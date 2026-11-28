"""Check chart denominators and evidence rules independently of rendering."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class HeadroomChartsTests(unittest.TestCase):
    def test_failure_evidence_and_paired_denominators(self):
        subprocess.run(['node', '-e', r'''
const assert=require('node:assert/strict');
const {aggregate,compileState}=require('./tools/grammar_headroom_viewer/headroom-charts.js');
assert.equal(compileState({system:'ours',active_phase:'T_setup',timings:{T_setup:600}}),'unknown');
assert.equal(compileState({system:'ours',compiler_result:{status:'compiled'},active_phase:'T_setup'}),'accepted');
assert.equal(compileState({system:'llguidance',failure_kind:'compile_rejection'}),'rejected');
assert.equal(compileState({system:'xgrammar',active_phase:'T_reason'}),'accepted');
const systems=['unconstrained','xgrammar','xgrammar_any_order','llguidance','ours'];
const rows=systems.map(system=>({system,cohort:'continuation',model:'m',task_id:'shared',finalized:true,outcome:'valid',seconds:system==='ours'?20:10,active_phase:'T_final'}));
rows.push({system:'ours',cohort:'continuation',model:'m',task_id:'unmatched',finalized:true,outcome:'valid',seconds:1,active_phase:'T_final'});
rows.push({system:'xgrammar',cohort:'continuation',model:'m',task_id:'unmatched',finalized:true,outcome:'rejection',seconds:.01,failure_kind:'compile_rejection'});
rows.push({system:'ours',cohort:'original',model:'m',task_id:'shared',finalized:true,outcome:'invalid',seconds:1});
const a=aggregate(rows,'continuation');
assert.equal(a.cases,1); assert.equal(a.outcomes.find(x=>x.system==='ours').counts.valid,1);
assert.equal(a.coverage.find(x=>x.system==='ours').total,1);
assert.equal(a.coverage.find(x=>x.system==='xgrammar').counts.accepted,1);
const timing=a.latency.find(x=>x.system==='xgrammar');assert.equal(timing.n,1);assert.equal(timing.median,2);
assert.equal(aggregate(rows,'continuation','missing').cases,0);
'''], cwd=ROOT, check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
