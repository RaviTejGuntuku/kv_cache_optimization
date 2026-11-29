import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from .study_catalog import RUNS, load_catalog


class HardwareFollowupTests(unittest.TestCase):
    def test_catalog_publishes_optional_flag_only_for_available_hardware_figure(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            name='20261110T142924Z__structured_generation_headroom_pilot'
            root=base/name
            (root/'analysis').mkdir(parents=True)
            cell=dict(attempt_id='a'*24,model='Qwen/Qwen3-8B',task_id='benchmark-stress-35')
            (root/'run_manifest.json').write_text(json.dumps(dict(experiment='structured_generation_headroom',phase='pilot',planned_cells=[cell])))
            (root/'analysis/latest.json').write_text(json.dumps(dict(rows=[dict(**cell,phase='pilot',status='valid')])))
            (root/'analysis/validation.json').write_text('{"passed":true}')
            entry=lambda:next(s for s in load_catalog(base)['studies'] if s['id']==name)
            self.assertNotIn('hardware_report',entry())
            figure=root/'analysis/hardware_timing.png'
            figure.mkdir()
            self.assertNotIn('hardware_report',entry())
            figure.rmdir();figure.write_bytes(b'PNG fixture')
            self.assertIs(entry()['hardware_report'],True)
            for file in ['schema_latency.png','schema_timing_primary.png']:
                (root/'analysis'/file).write_bytes(b'PNG fixture')
            self.assertNotIn('schema_timing_report',entry())
            (root/'analysis/schema_timing_warm.png').write_bytes(b'PNG fixture')
            self.assertIs(entry()['schema_timing_report'],True)
            figure.unlink()
            self.assertNotIn('hardware_report',entry())
            old=base/next(iter(RUNS));(old/'analysis').mkdir(parents=True)
            (old/'latest.json').write_text('{"rows":[{"attempt_id":"old"}]}')
            (old/'analysis/hardware_timing.png').write_bytes(b'ignored legacy fixture')
            legacy=next(s for s in load_catalog(base)['studies'] if s['id']==old.name)
            self.assertNotIn('hardware_report',legacy)

    @unittest.skipUnless(shutil.which('node'),'Node is needed for viewer JavaScript checks')
    def test_viewer_switches_only_hardware_studies_and_keeps_legacy_timing(self):
        html=Path('tools/grammar_headroom_viewer/followup.html').read_text()
        script=html.split('<script>',1)[1].split('</script>',1)[0]
        subprocess.run(['node','--check'],input=script,text=True,check=True,capture_output=True)
        render=script[script.index('function renderStudyReports()'):script.index('function rate(')]
        harness=r'''
const vm=require('vm'),assert=require('assert');
function element(tag){return{tag,children:[],style:{},append(...nodes){this.children.push(...nodes)},replaceChildren(){this.children=[]}}}
function display(flag,schemas=false){const root=element('section');const study={id:'run',label:'study',phase:'primary',valid:1,planned:1,statuses:{valid:1},experiment:'structured_generation_headroom',artifact_base:'/artifact?file='};if(flag)study.hardware_report=true;if(schemas)study.schema_timing_report=true;
 const context={studyReports:[study],document:{createElement:element,createTextNode:text=>({textContent:text})},$:id=>id==='studyReports'?root:{value:id==='scope'?'all':''}};
 vm.runInNewContext(RENDER+';renderStudyReports()',context);
 return{images:root.children.filter(e=>e.tag==='img').map(e=>e.src),links:root.children.flatMap(e=>e.children||[]).filter(e=>e.tag==='a').map(e=>e.href),text:root.children.map(e=>e.textContent||'').join(' ')};}
const hardware=display(true),legacy=display(false);
assert(hardware.images.includes('/artifact?file=hardware_timing.png'));
assert(!hardware.images.includes('/artifact?file=timing.png'));
assert(hardware.links.includes('/artifact?file=hardware_attempts.csv'));
assert(hardware.links.includes('/artifact?file=hardware_timing.pdf'));
assert(hardware.text.includes('different schemas'));
assert(legacy.images.includes('/artifact?file=timing.png'));
assert(!legacy.links.some(link=>link.includes('hardware_')));
const schemas=display(true,true);
assert(schemas.images.includes('/artifact?file=schema_latency.png'));
assert(schemas.links.includes('/artifact?file=schema_timing_primary.pdf'));
assert(schemas.links.includes('/artifact?file=schema_timing_warm.pdf'));
assert(!legacy.images.some(link=>link.includes('schema_latency')));
'''
        subprocess.run(['node','-e','const RENDER='+json.dumps(render)+';'+harness],text=True,check=True,capture_output=True)


if __name__=='__main__':unittest.main()
