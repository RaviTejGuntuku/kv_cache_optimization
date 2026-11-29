"""Actual CPU native-query checks: failed first-attempt checks never retry."""
import json
import re
import time
import lmql
from lmql.ops.regex import Regex
from transformers import AutoTokenizer,Qwen3Config,Qwen3ForCausalLM
from benchmarking.grammar_headroom.structured_generation_manual import ManualAdapter
from benchmarking.grammar_headroom.structured_generation_session import Session,ManualConstraintDeadEnd
from benchmarking.grammar_headroom.manual_lmql_primitives import JSON_PATTERNS

T=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
M=Qwen3ForCausalLM(Qwen3Config(vocab_size=151936,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=2048,eos_token_id=151645)).eval()
M.generation_config.eos_token_id=[151645,151643]
original=dict(JSON_PATTERNS)
try:
    # Valid sublanguages of the original native JSON syntax: every object and
    # array is empty. Only these in-memory CPU fixtures are narrowed.
    assert Regex(original['OBJECT_FIRST']).fullmatch('}')
    assert Regex(original['ARRAY_FIRST']).fullmatch(']')
    JSON_PATTERNS['OBJECT_FIRST']=re.escape('}')
    JSON_PATTERNS['ARRAY_FIRST']=re.escape(']')
    for n,choices,wanted in [(31,{'NAME':'""'},['data']),
        (40,{},['engine','agent']),
        (38,{'BASE':'""','SCALE':'"None"','STARTUP':'""'},['symbols','internal'])]:
        session=Session(M,T,'Qwen/Qwen3-8B',time.monotonic()+120)
        adapter=ManualAdapter(f'benchmark-stress-{n}',T,session)
        adapter.patterns.update({'FIX_'+k:re.escape(v) for k,v in choices.items()})
        lines=[]
        for line in adapter.query_source.splitlines():
            if ' where ' in line:
                statement,constraint=line.rsplit(' where ',1)
                m=re.search(r'\[([A-Z_]+)\]',statement)
                if m and m[1] in choices:
                    line=statement+' where ('+constraint+') and REGEX('+m[1]+', PATTERNS["FIX_'+m[1]+'"])'
            lines.append(line)
        adapter.query=lmql.query_from_string('\n'.join(lines)+'\n',input_variables=['PREFIX','PATTERNS'],is_async=False)
        try:
            adapter.generate(session,dict(final_ids=T.encode('Fixture: ',add_special_tokens=False)),512)
        except ManualConstraintDeadEnd as error:
            assert error.status=='constraint_failure'
            assert error.path==wanted,(n,error.path)
            assert session.lmql_partial_output
            assert '"output":' not in session.lmql_partial_output if n==40 else True
            print('terminal rejection',n,error.validator,error.path,repr(session.lmql_partial_output),flush=True)
        else:raise AssertionError('missing terminal rejection '+str(n))
finally:
    JSON_PATTERNS.clear();JSON_PATTERNS.update(original)
