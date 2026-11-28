"""XGrammar token masking; original-schema validation remains a separate outcome."""
import xgrammar as xg


class XGrammarConstraint:
    def __init__(self, compiled, vocab_size):
        self.matcher = xg.GrammarMatcher(compiled)
        self.bitmask = xg.allocate_token_bitmask(1, vocab_size)

    def mask(self, logits):
        self.matcher.fill_next_token_bitmask(self.bitmask)
        xg.apply_token_bitmask_inplace(logits, self.bitmask.to(logits.device))
        if not logits.isfinite().any():
            raise RuntimeError('Constraint mask permits no finite-logit token')

    def accept(self, token):
        if not self.matcher.accept_token(token):
            raise RuntimeError(f'Grammar rejected selected token {token}')


def support_issues(schema, path='$'):
    """Conservative soundness gate, not a claim of complete JSON Schema support."""
    if isinstance(schema,bool):return []
    annotations={'$schema','$id','id','title','description','default','examples','example','$comment',
                 'deprecated','readOnly','writeOnly'}
    implemented={'type','properties','required','additionalProperties','items','minItems','maxItems',
                 'enum','const','anyOf','$ref','$defs','definitions'}
    issues=[f'{path}/{key}: constraint or extension not verified' for key in schema if key not in annotations|implemented]
    if '$ref' in schema and not schema['$ref'].startswith('#'):
        issues.append(path+': nonlocal reference')
    for key in ['properties','$defs','definitions']:
        for name,node in schema.get(key,{}).items():issues+=support_issues(node,path+'/'+key+'/'+name)
    for key in ['items','additionalProperties']:
        if key in schema:
            if isinstance(schema[key],list):issues.append(path+'/'+key+': tuple schema not verified')
            else:issues+=support_issues(schema[key],path+'/'+key)
    for index,node in enumerate(schema.get('anyOf',[])):issues+=support_issues(node,path+'/anyOf/'+str(index))
    return issues
