"""Active benchmark dialect policy; no schema rewriting or version inference."""
from urllib.parse import urlsplit
from .audit_composition_patterns import children


def dialect_kind(uri):
    if not isinstance(uri,str):return 'invalid_declaration'
    try:parsed=urlsplit(uri)
    except ValueError:return 'invalid_declaration'
    official=(parsed.scheme in {'http','https'} and parsed.netloc=='json-schema.org'
              and not parsed.query and not parsed.fragment)
    if official and parsed.path=='/draft/2020-12/schema':return '2020-12'
    if official and parsed.path in {'/draft-03/schema','/draft-04/schema',
                                    '/draft-06/schema','/draft-07/schema','/draft/2019-09/schema'}:
        return 'older_draft'
    if official and parsed.path=='/schema':return 'unversioned'
    return 'custom_or_unrecognized'


def classify(schema):
    declarations=[]
    seen=set()
    def visit(node,path):
        if not isinstance(node,dict) or path in seen:return
        seen.add(path)
        if '$schema' in node:
            declarations.append(dict(path=path,uri=node['$schema'],kind=dialect_kind(node['$schema'])))
        for key,name,child in children(node):
            escape=lambda s:s.replace('~','~0').replace('/','~1')
            visit(child,path+'/'+key+('/'+escape(name) if name else ''))
        # A pointer may promote an extension-contained object to a schema.
        ref=node.get('$ref')
        if isinstance(ref,str) and ref.startswith('#/'):
            from urllib.parse import unquote
            pointer=unquote(ref[1:])
            target=schema
            try:
                for token in pointer[1:].split('/'):
                    key=token.replace('~1','/').replace('~0','~')
                    target=target[int(key)] if isinstance(target,list) else target[key]
                visit(target,'#'+pointer)
            except (KeyError,IndexError,TypeError,ValueError):pass
    visit(schema,'#')
    foreign=[d for d in declarations if d['kind']!='2020-12']
    root=next((d for d in declarations if d['path']=='#'),None)
    if foreign:
        reason=root['kind'] if root and root['kind']!='2020-12' else 'nested_other_dialect'
        return dict(active=False,category=reason,declarations=declarations)
    return dict(active=True,category='explicit_2020-12' if root else 'default_2020-12',
                declarations=declarations)
