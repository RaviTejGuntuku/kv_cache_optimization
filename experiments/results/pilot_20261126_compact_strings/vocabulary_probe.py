import json,time,resource
from pathlib import Path
from implementation.mask_client import MaskClient
vocabulary=Path('/root/kv_cache_research/interface-v15-snapshot/vocabulary-8b.json')
started=time.perf_counter()
with MaskClient(vocabulary) as client:
    result=client.command(op='compile',id='notes',spec=dict(kind='string',max_chars=2000,max_value_bytes=8192))
    elapsed=time.perf_counter()-started
    assert result['status']=='compiled',result
    state=client.command(op='start',id='probe',domain='notes',max_tokens=256,max_value_bytes=8192)
    assert state['status']=='pending',state
    print(json.dumps(dict(status=result['status'],seconds=elapsed,initial_allowed_tokens=len(state['allowed']))),flush=True)
print(json.dumps(dict(max_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)),flush=True)
