"""CPU-only read-only reproduction of the smoke BRANCH prefix overacceptance.

No model weights, GPU allocation, runtime/manual input edit, or decoder patch.
Writes only a derived evidence JSON next to this audit script.
"""
import contextlib
import hashlib
import inspect
import io
import json
from pathlib import Path
import re
import subprocess
from transformers import AutoTokenizer
from lmql.ops.regex import Regex
from lmql.ops.token_set import VocabularyMatcher
from lmql.runtime.tokenizer import LMQLTokenizer
from lmql.runtime.tokenizers.hf_tokenizer import TransformersTokenizer

HERE=Path(__file__).resolve().parent
RAW=HERE.parent/'raw/17a840eecd6881fbe07b3d91/final.json'
d=json.loads(RAW.read_text())
pattern=d['backend_representation']['patterns']['BRANCH']
allowed=['"pojo"','"json"']
assert all(re.fullmatch(pattern,x) for x in allowed)
checkpoint=Path(inspect.getfile(Regex)).resolve().parents[3]
pin=subprocess.check_output(['git','-C',str(checkpoint),'rev-parse','HEAD'],text=True).strip()
assert pin=='fc8edd4457dc5a5e4e595302166bec797582bf53'

hf=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
name='native-enum-smoke-audit-cpu'
tok=LMQLTokenizer(name,tokenizer_impl=TransformersTokenizer(name,hf))
matcher=VocabularyMatcher(tok,name)
proposal=d['calls'][6]['output_ids'][0]
candidate=hf.decode([proposal],clean_up_tokenization_spaces=False)
assert proposal==3014 and candidate=='""'
mask=matcher._make_mask_from_regex(pattern,prefix=True)
assert bool(mask[proposal])
assert Regex(pattern).is_prefix(candidate)
derivative=Regex(pattern).d(candidate)
assert derivative is not None and derivative.pattern==''
assert not re.fullmatch(pattern,candidate)
assert not any(x.startswith(candidate) for x in allowed)
trace=io.StringIO()
with contextlib.redirect_stdout(trace):Regex(pattern).d(candidate,verbose=True)

controls={}
for control in ['"(pojo)"','"pojo"']:
    result=Regex(control).d(candidate)
    controls[control]={'native_is_prefix':Regex(control).is_prefix(candidate),'native_derivative':None if result is None else result.pattern,'stdlib_fullmatch':bool(re.fullmatch(control,candidate))}

criterion=d['output'].split('"schemaCriterion":',1)[1]
completion=criterion+'/1-0-0"'
iglu=d['backend_representation']['patterns']['IGLU']
assert criterion.count('/')==2
assert re.fullmatch(iglu,completion)
tail=d['calls'][19:]
assert all(b['input_ids']==a['input_ids']+a['output_ids'] for a,b in zip(tail,tail[1:]))
files=['src/lmql/ops/regex.py','src/lmql/ops/token_set.py','src/lmql/ops/ops.py']
evidence={
    'gpu_used':False,'lmql_commit':pin,'raw_artifact':str(RAW.relative_to(HERE.parent)),
    'raw_sha256':hashlib.sha256(RAW.read_bytes()).hexdigest(),
    'program_sha256':d['backend_representation']['program_sha256'],
    'patterns_sha256':d['backend_representation']['patterns_sha256'],
    'native_source_sha256':{p:hashlib.sha256((checkpoint/p).read_bytes()).hexdigest() for p in files},
    'branch':{'saved_pattern':pattern,'intended_allowed_values':allowed,
        'call_index_including_reasoning':6,'first_proposed_token_id':proposal,
        'hf_decoded_token':candidate,'native_vocabulary_token':matcher.vocab[proposal],
        'native_initial_mask_allows_token':bool(mask[proposal]),
        'native_is_prefix':Regex(pattern).is_prefix(candidate),'native_derivative':derivative.pattern,
        'native_fullmatch':Regex(pattern).fullmatch(candidate),'stdlib_fullmatch':bool(re.fullmatch(pattern,candidate)),
        'call6_input_suffix':d['calls'][6]['input_text'][-180:],
        'call6_output_ids':d['calls'][6]['output_ids'],
        'call7_input_suffix':d['calls'][7]['input_text'][-180:],
        'verbose_native_derivative_trace':trace.getvalue(),'controls':controls},
    'criterion':{'slash_count':criterion.count('/'),'fragment_characters':len(criterion),
        'strict_stdlib_regex_accepts_fragment_plus_slash_version_closequote':bool(re.fullmatch(iglu,completion)),
        'extension_used':'/1-0-0"','tail_start_call_index':19,'tail_calls':len(tail),
        'tail_model_generated_tokens':sum(len(c['output_ids']) for c in tail),
        'all_next_tail_input_ids_append_entire_previous_proposal':True},
    'classification':{'recorded_status':d['status'],
        'secondary_observation':'native_constraint_violation: committed BRANCH is a quoted empty string outside its declared enum',
        'bridge_attribution':'The native prefix consumer and native vocabulary-mask constructor independently admit the bad first token; bridge/EOS/chunk faults are not needed to explain this event. This does not certify every other transport path.',
        'manual_input_attribution':'The saved handwritten regex states exactly the two required branch names; no enum relaxation in the authoring input.'}}
(HERE/'native_lmql_enum_audit.json').write_text(json.dumps(evidence,indent=2)+'\n')
print(json.dumps({'token':proposal,'candidate':candidate,'native_mask_allows':bool(mask[proposal]),'native_derivative':derivative.pattern,'strict_fullmatch':False,'tail_tokens':evidence['criterion']['tail_model_generated_tokens']},indent=2))
