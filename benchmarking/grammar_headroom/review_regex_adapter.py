"""Repair redundant anchor grouping; rerun incomplete DFA audit constructions."""
import json
import re
import signal
import subprocess
import time
from pathlib import Path
import interegular
from .audit_key_overlaps import search_expression


def alternatives(s):
    out=[];start=0;depth=0;cls=False;escape=False
    for i,c in enumerate(s):
        if escape:escape=False;continue
        if c=='\\':escape=True;continue
        if c=='[':cls=True
        elif c==']':cls=False
        elif not cls:
            if c=='(':depth+=1
            elif c==')':depth-=1
            elif c=='|' and depth==0:out.append(s[start:i]);start=i+1
    return out+[s[start:]]


def unwrap(s):
    if not s.startswith('('):return None
    depth=0;cls=False;escape=False
    for i,c in enumerate(s):
        if escape:escape=False;continue
        if c=='\\':escape=True;continue
        if c=='[':cls=True
        elif c==']':cls=False
        elif not cls:
            if c=='(':depth+=1
            elif c==')':
                depth-=1
                if depth==0:
                    if i!=len(s)-1:return None
                    return s[3:-1] if s.startswith('(?:') else s[1:-1] if not s.startswith('(?') else None
    return None


def normalize(pattern):
    def branches(s,begin=False,end=False):
        alts=alternatives(s)
        if len(alts)>1:return [v for a in alts for v in branches(a,begin,end)]
        while s.startswith('^'):begin=True;s=s[1:]
        while s.endswith('$') and not s.endswith('\\$'):end=True;s=s[:-1]
        inner=unwrap(s)
        if inner is not None:return branches(inner,begin,end)
        return [('^' if begin else '')+s+('$' if end else '')]
    pattern='|'.join(branches(pattern))
    # Exact non-surrogate UTF-16 literal escapes; do not reinterpret \A or \Z.
    def unicode_literal(m):
        cp=int(m[1],16)
        if 0xD800<=cp<=0xDFFF:raise ValueError('surrogate escape requires codec review')
        return re.escape(chr(cp))
    pattern=re.sub(r'(?<!\\)\\u([0-9a-fA-F]{4})',unicode_literal,pattern)
    # Escape braces only when they cannot begin a repetition quantifier.
    out='';i=0;cls=False
    while i<len(pattern):
        c=pattern[i]
        if c=='\\':out+=pattern[i:i+2];i+=2;continue
        if c=='[':cls=True
        elif c==']':cls=False
        if not cls and c=='{':
            m=re.match(r'\{\d+(?:,\d*)?\}',pattern[i:])
            if m:out+=m[0];i+=len(m[0]);continue
            out+='\\{'
        elif not cls and c=='}':out+='\\}'
        else:out+=c
        i+=1
    return out


def main():
    old=json.loads(Path('docs/regex_aot_measurements.json').read_text())['rows']; results=[]
    checks=[]; expected=[]
    strings=['','FA','O-','P-','abc','abc/','a=b','http://a','https://a','/foo','$abc','x.mp4','AabcZ','AB-1234','UTC','Europe/Paris','AGR','QTABLE_INT_TYPE','INTERVAL_M1','@{{foo}}','中文','0','DNP','auto']
    def timeout(*_):raise TimeoutError('extended_audit_deadline')
    signal.signal(signal.SIGALRM,timeout)
    for row in old:
        if row['status']=='compiled':continue
        p=row['pattern'];start=time.perf_counter();record={'pattern':p,'prior_status':row['status']}
        try:
            signal.setitimer(signal.ITIMER_REAL,5)
            q=normalize(p)
            if p=='$$cap_appname-':
                f=interegular.parse_pattern('a').to_fsm().intersection(interegular.parse_pattern('b').to_fsm())
            else:f=interegular.parse_pattern(search_expression(q)).to_fsm()
            record.update(status='compiled',normalized=q,states=len(f.states),seconds=time.perf_counter()-start)
            for s in strings:
                checks.append([p,s]);expected.append([len(results),f.accepts(s)])
        except Exception as e:record.update(status='timeout' if isinstance(e,TimeoutError) else 'adapter_gap',error=str(e),seconds=time.perf_counter()-start)
        finally:signal.setitimer(signal.ITIMER_REAL,0)
        results.append(record);print(len(results),record['status'],round(record['seconds'],3),flush=True)
    js="const fs=require('fs');console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(([p,s])=>{try{return new RegExp(p).test(s)}catch(e){return null}})))"
    actual=json.loads(subprocess.run(['node','-e',js],input=json.dumps(checks),capture_output=True,text=True,check=True).stdout)
    for (idx,e),a in zip(expected,actual):
        if e!=a:results[idx]['status']='dialect_mismatch'
    for r in results:
        if r['status']=='compiled':r['js_differential_examples']=len(strings)
    Path('docs/regex_adapter_review.json').write_text(json.dumps({'audit_deadline_seconds':5,'rows':results},indent=2)+'\n')
    from collections import Counter
    print(Counter(r['status'] for r in results))


if __name__=='__main__':main()
