"""Native LMQL query adapter; static translation is separate from its runtime."""
import json
import time
import uuid

from jsonschema.validators import validator_for

from .structured_generation_protocol import resolve
from .structured_generation_session import SchemaRejected

LMQL_COMMIT = 'fc8edd4457dc5a5e4e595302166bec797582bf53'


def check_subset(root):
    """Fail closed on assertions not represented by this regular-format bridge."""
    supported = {'type','properties','required','additionalProperties','items','minItems','maxItems',
                 'enum','const','anyOf','$ref','minimum','maximum','exclusiveMinimum','exclusiveMaximum',
                 'minLength','maxLength','pattern'}
    assertions = set(validator_for(root).VALIDATORS)

    def visit(node, path, refs):
        if isinstance(node, bool):
            if node is False:
                raise SchemaRejected('LMQL translation: boolean false schema at '+str(path))
            raise SchemaRejected('LMQL translation: unrestricted recursive JSON value at '+str(path))
        if not isinstance(node, dict):
            raise SchemaRejected('LMQL translation: malformed schema at '+str(path))
        missing = (set(node) & assertions)-supported
        if missing:
            raise SchemaRejected('LMQL translation: unsupported assertions '+str(sorted(missing))+' at '+str(path))
        if '$ref' in node:
            ref = node['$ref']
            if ref in refs:
                raise SchemaRejected('LMQL regex representation cannot encode recursive reference '+ref)
            target, pointer = resolve(root, ref)
            visit(target, pointer, refs | {ref})
            return
        if node.get('type')=='object' or 'properties' in node:
            if node.get('additionalProperties', True) is not False:
                raise SchemaRejected('LMQL translation: arbitrary object keys/values need additional state at '+str(path))
            for key, child in node.get('properties', {}).items():
                visit(child, path+['properties',key], refs)
        if node.get('type')=='array' or 'items' in node:
            if not isinstance(node.get('items'), dict):
                raise SchemaRejected('LMQL translation: homogeneous constrained items required at '+str(path))
            visit(node['items'], path+['items'], refs)
        for i, child in enumerate(node.get('anyOf', [])):
            if (set(node) & assertions)-{'anyOf'}:
                raise SchemaRejected('LMQL translation: cannot drop sibling assertions next to anyOf at '+str(path))
            visit(child, path+['anyOf',i], refs)
    visit(root, [], set())


def compile_query(schema, config=None):
    import lmql
    from lmql.ops.regex import Regex, _deparse, _parse
    from outlines_core.json_schema import build_regex_from_schema
    check_subset(schema)
    try:
        pattern = build_regex_from_schema(json.dumps(schema), whitespace_pattern='')
        if len(pattern)>200000:
            raise SchemaRejected('LMQL translated regex exceeds frozen 200KB representation budget')
        # Exercise native regex syntax handling before model loading. Generation
        # and token follow sets remain LMQL's own implementation.
        _deparse(_parse(pattern))
        Regex(pattern)
        config = config or dict(do_sample=False)
        decoder = ('sample(temperature='+str(config['temperature'])+', top_p='+str(config.get('top_p',1.))+
                   ', top_k='+str(config.get('top_k',50))+', chunksize=16)' if config['do_sample'] else 'argmax(chunksize=16)')
        source = (decoder+'\n    "{PREFIX}[OUTPUT]"\n    return OUTPUT\n'
                  'where\n    REGEX(OUTPUT, PATTERN)\n')
        query = lmql.query_from_string(source, input_variables=['PREFIX','PATTERN'], is_async=False)
    except SchemaRejected:
        raise
    except Exception as error:
        raise SchemaRejected('LMQL translation/constraint compiler: '+str(error)) from error
    return pattern, source, query


class Adapter:
    def __init__(self, schema, tokenizer, model, session, template=None):
        started = time.monotonic()
        self.warnings = []
        if template is None:
            self.pattern,self.query_source,self.query = compile_query(schema, session.config)
        else:
            self.pattern,self.query_source,self.query = template.pattern,template.query_source,template.query
        self.timings = dict(compiler=time.monotonic()-started)
        started = time.monotonic()
        if template is None:
            from lmql.runtime.tokenizer import LMQLTokenizer
            from lmql.runtime.tokenizers.hf_tokenizer import TransformersTokenizer, LlamaTransformersTokenizer
            name = 'study-tokenizer-'+uuid.uuid4().hex
            wrapper = LlamaTransformersTokenizer if 'LlamaTokenizer' in str(type(tokenizer)) else TransformersTokenizer
            self.native_tokenizer = LMQLTokenizer(name, tokenizer_impl=wrapper(name, tokenizer))
        else:
            self.native_tokenizer = template.native_tokenizer
        self.timings['backend_tokenizer_initialization'] = time.monotonic()-started
        self.model,self.tokenizer = model,tokenizer

    def generate(self, session, reasoning, budget):
        # The native LMTP bridge is an integration gate, not schema noncoverage.
        from .structured_generation_lmtp import run_native
        return run_native(self, session, reasoning, budget)


def prepare(schema, tokenizer, model, session, template=None):
    return Adapter(schema, tokenizer, model, session, template)
