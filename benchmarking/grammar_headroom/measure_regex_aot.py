"""DFA construction microbenchmark, not full JSON Schema compilation.

Requires interegular 0.3.3. Audit limits produce inconclusive records, not compiler
support decisions. The regex adapter's ECMA/Unicode compatibility is not certified.
"""
import gc
import json
import signal
import time
from pathlib import Path

import interegular
from .audit_key_overlaps import search_expression


def measure(pattern):
    def expired(*_): raise TimeoutError('audit_timeout')
    previous=signal.signal(signal.SIGALRM,expired)
    start=time.perf_counter();signal.setitimer(signal.ITIMER_REAL,0.5)
    try:
        f=interegular.parse_pattern(search_expression(pattern)).to_fsm()
        return {'pattern':pattern,'status':'compiled','seconds':time.perf_counter()-start,
                'states':len(f.states),'transitions':sum(len(v) for v in f.map.values())}
    except Exception as e:
        return {'pattern':pattern,'status':'timeout' if isinstance(e,TimeoutError) else 'unsupported_adapter',
                'seconds':time.perf_counter()-start,'error':str(e)}
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)


def main():
    for p,yes,no in [('^[A-Z]{2}-[0-9]{4}$','AB-1234','AB-12345'),('^x-','x-foo','foo-x-'),('foo','afoob','bar')]:
        f=interegular.parse_pattern(search_expression(p)).to_fsm()
        assert f.accepts(yes) and not f.accepts(no)
    x=json.loads(Path('docs/scope_design_space_audit.json').read_text())
    patterns=sorted({p for r in x['rows'] for _,p,c in r['patterns'] if c!='extended'})
    results=[];start=time.perf_counter()
    for i,p in enumerate(patterns):
        results.append(measure(p))
        if (i+1)%100==0:
            gc.collect();print(f'{i+1}/{len(patterns)} patterns; {time.perf_counter()-start:.1f}s',flush=True)
    Path('docs/regex_aot_measurements.json').write_text(json.dumps({'library':'interegular 0.3.3','audit_timeout_seconds':0.5,'rows':results},indent=2)+'\n')
    from collections import Counter
    print(Counter(r['status'] for r in results),flush=True)


if __name__=='__main__':main()
