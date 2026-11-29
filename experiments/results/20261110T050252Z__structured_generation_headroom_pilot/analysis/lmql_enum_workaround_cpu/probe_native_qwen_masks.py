import json
from transformers import AutoTokenizer
from lmql.ops.regex import Regex
from lmql.ops.token_set import VocabularyMatcher
from lmql.runtime.tokenizer import LMQLTokenizer
from lmql.runtime.tokenizers.hf_tokenizer import TransformersTokenizer
hf=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B',revision='b968826d9c46dd6066d109eabc6255188de91218',local_files_only=True)
name='cpu-enum-word-workaround';tok=LMQLTokenizer(name,tokenizer_impl=TransformersTokenizer(name,hf));vm=VocabularyMatcher(tok,name)
for label,p,words in [('word','pojo|json',['pojo','json']),('quoted_noncapture','"(?:pojo|json)"',['"pojo"','"json"'])]:
 prefixes=sorted({w[:i] for w in words for i in range(len(w)+1)},key=lambda x:(len(x),x))
 for prefix in prefixes:
  d=Regex(p).d(prefix)
  if d is None:print(json.dumps({'mode':label,'prefix':prefix,'derivative':None}));continue
  if d.pattern=='':print(json.dumps({'mode':label,'prefix':prefix,'derivative':'','regexop_requires_eos':True}));continue
  mask=vm._make_mask_from_regex(d.pattern,prefix=True)
  bad=[];missing=[]
  for token,text in vm.vocab.items():
   if token==vm.eos_token_id:continue
   expect=any(w.startswith(prefix+text) for w in words)
   if mask[token] and not expect:bad.append((token,text))
   if expect and not mask[token]:missing.append((token,text))
  print(json.dumps({'mode':label,'prefix':prefix,'derivative':d.pattern,'non_eos_extra':bad[:12],'non_eos_extra_count':len(bad),'non_eos_missing':missing[:12],'non_eos_missing_count':len(missing),'empty_quote_token3014':bool(mask[3014]),'raw_vocab_eos_bit':bool(mask[vm.eos_token_id])}),flush=True)
