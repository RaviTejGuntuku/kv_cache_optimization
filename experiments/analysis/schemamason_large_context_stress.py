"""Diagnostic large-window stress, not deployment admission coverage.

Use the real Mistral tokenizer and production masks with a declared 1,000,000
context-token budget to exercise fixtures that conservative deployment admission
refuses. No LLM is loaded; this does not change the model's actual context limit.
"""
import sys
from experiments.analysis import schemamason_termination_stress as stress
original=stress.AutoConfig.from_pretrained

def diagnostic_config(*args,**kwargs):
    config=original(*args,**kwargs)
    config.max_position_embeddings=1_000_000
    return config

if __name__=='__main__':
    stress.AutoConfig.from_pretrained=diagnostic_config
    stress.SCHEMAS=[(name,({'type':'array','items':{'enum':['a','b','c']},'contains':{'const':'b'},
        'minContains':1,'maxContains':2,'minItems':1,'maxItems':3} if name=='contains' else schema))
        for name,schema in stress.SCHEMAS]
    sys.argv+=['--model','mistralai/Mistral-7B-Instruct-v0.3']
    stress.main()
