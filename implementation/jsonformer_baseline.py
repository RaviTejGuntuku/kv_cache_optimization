"""Instrument upstream JSONformer without adding schema enforcement.

The compatibility alias repairs a removed Transformers base-class export only.
Native prompts, traversal, and internal numeric retries are retained.
"""
import time


class JsonformerBudgetExceeded(RuntimeError):
    pass


class BudgetedModel:
    def __init__(self,model,tokenizer,budget,max_context=16384):
        self.model=model;self.tokenizer=tokenizer;self.remaining=budget
        self.max_context=max_context;self.calls=[]

    def __getattr__(self,name):return getattr(self.model,name)

    def check(self,inputs):
        if self.remaining<=0:raise JsonformerBudgetExceeded('DOCUMENT_TOKEN_LIMIT_EXCEEDED')
        if inputs.shape[-1]>=self.max_context:raise ValueError('CONTEXT_LIMIT_EXCEEDED')

    def generate(self,inputs,**kwargs):
        import torch
        self.check(inputs)
        kwargs['max_new_tokens']=min(kwargs['max_new_tokens'],self.remaining,self.max_context-inputs.shape[-1])
        kwargs['do_sample']=False
        # Temperature is ignored by greedy decoding; do not alter native retries.
        kwargs.pop('temperature',None)
        started=time.perf_counter()
        with torch.inference_mode():response=self.model.generate(inputs,**kwargs)
        count=response.shape[-1]-inputs.shape[-1];self.remaining-=count
        self.calls.append(dict(kind='generate',input_tokens=inputs.shape[-1],output_tokens=count,
            prompt=self.tokenizer.decode(inputs[0],skip_special_tokens=False),
            wire=self.tokenizer.decode(response[0,inputs.shape[-1]:],skip_special_tokens=False),
            seconds=time.perf_counter()-started))
        return response

    def forward(self,inputs,**kwargs):
        import torch
        self.check(inputs);self.remaining-=1
        with torch.inference_mode():result=self.model.forward(inputs,**kwargs)
        self.calls.append(dict(kind='direct_decision',input_tokens=inputs.shape[-1],output_tokens=1,
            prompt=self.tokenizer.decode(inputs[0],skip_special_tokens=False)))
        return result


def align_number_mask(processor,vocab_size,device):
    """Model-only padding IDs have no tokenizer spelling and are never numeric."""
    import torch
    old=processor.allowed_mask
    if len(old)>vocab_size:raise ValueError('TOKENIZER_EXCEEDS_MODEL_VOCABULARY')
    mask=torch.zeros(vocab_size,dtype=torch.bool,device=device)
    mask[:len(old)]=old.to(device)
    processor.allowed_mask=mask


def generate(model,tokenizer,schema,prompt,max_tokens,*,max_context=16384):
    import transformers
    if not hasattr(transformers,'LogitsWarper'):
        transformers.LogitsWarper=transformers.LogitsProcessor
    from jsonformer import Jsonformer
    wrapped=BudgetedModel(model,tokenizer,max_tokens,max_context=max_context)
    started=time.perf_counter();retries=[]
    class InstrumentedJsonformer(Jsonformer):
        def generate_number(self,temperature=None,iterations=0):
            if iterations:retries.append(iterations)
            return super().generate_number(temperature,iterations)
    configuration=dict(max_array_length=10,max_number_tokens=min(256,max_tokens),
                       max_string_token_length=min(256,max_tokens))
    generator=InstrumentedJsonformer(wrapped,tokenizer,schema,prompt,**configuration)
    align_number_mask(generator.number_logit_processor,model.config.vocab_size,model.device)
    metadata=dict(max_context=max_context,compatibility=['LogitsWarper base alias','Numeric mask padded with false for model-only vocabulary entries'],interface='upstream_native_prompt',configuration=configuration,calls=wrapped.calls,internal_numeric_retries=retries,
        token_accounting='Generated tokens plus one unit per direct Boolean/array continuation decision')
    try:
        value=generator()
    except Exception as exc:
        exc.metadata=dict(metadata,output_tokens=max_tokens-wrapped.remaining,seconds=time.perf_counter()-started)
        exc.wire=''
        raise
    metadata.update(output_tokens=max_tokens-wrapped.remaining,seconds=time.perf_counter()-started)
    return value,metadata
