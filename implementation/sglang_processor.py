"""SGLang final-answer pilot hook; import this only in a SGLang environment.

Inspected interface revision: 8b122e2e5b46e417d9d233a2cd9b61ebc465708f.
Disable reasoning and speculative decoding for this initial adapter.
"""
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor
from implementation.native_logits import configured_worker


class SchemaHoleLogitsProcessor(CustomLogitProcessor):
    def __init__(self):
        self.worker=configured_worker()

    def __call__(self,logits,custom_param_list=None):
        return self.worker(logits,custom_param_list)
