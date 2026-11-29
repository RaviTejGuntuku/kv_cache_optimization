"""Compare manual cached decoding to Transformers.generate on identical prompts."""
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from implementation.live_comparison import Decoder,MODEL,REVISION

tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.bfloat16,
    attn_implementation='sdpa',local_files_only=True).to('cuda').eval()
prompts=['Extract the score for user_001: user_001 has score 92.5; user_002 has score 78; user_003 has score 84.3. Return only the number.',
         'The users are Alice, Bob and Carol. How many users are there? Answer with one integer.']
report=[]
for prompt in prompts:
    wire=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=tokenizer(wire,return_tensors='pt').to('cuda')
    with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=128,do_sample=False)
    hf=tokenizer.decode(output[0,len(inputs.input_ids[0]):],skip_special_tokens=True)
    manual=Decoder(model,tokenizer).generate(prompt,128)
    report.append(dict(prompt=prompt,hf_generate=hf,manual=manual))
Path('implementation/build-linux/decoder-check.json').write_text(json.dumps(report,indent=2))
print('Diagnostic complete',flush=True)
