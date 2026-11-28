"""Prefix-only JSON terminal ownership and conservative schema observations.

Grammar: value -> STRING | NUMBER | LITERAL | object | array;
object -> '{' members? '}'; members -> member (',' member)*;
member -> STRING ':' value; array -> '[' elements? ']';
elements -> value (',' value)*. Whitespace is outside production ownership.
"""
import json
import re
from jsonschema.validators import validator_for


class Pending(Exception):pass
class Invalid(Exception):pass


def observe(text,schema):
    i=0;nodes=[];terminals=[];stack=[];lexical='between';expect='value';current_path=[]
    def space():
        nonlocal i
        while i<len(text) and text[i] in ' \r\n\t':i+=1
    def node(rule,path,depth):
        n={'id':f'{rule}:{i}','rule':rule,'start':i,'end':None,'complete':False,'path':list(path),'depth':depth,'value':None,'keys':[]}
        nodes.append(n);return n
    def terminal(start,role,owner,depth):
        terminals.append({'start':start,'end':i,'role':role,'production_id':owner['id'],'depth':depth})
    def symbol(c,owner,depth):
        nonlocal i,expect
        space();expect=c
        if i==len(text):raise Pending()
        if text[i]!=c:raise Invalid()
        a=i;i+=1;terminal(a,c,owner,depth)
    def string(owner,depth,role):
        nonlocal i,lexical
        a=i;i+=1;lexical='string'
        while i<len(text):
            c=text[i];i+=1
            if c=='"':
                lexical='between';terminal(a,role,owner,depth)
                try:return json.loads(text[a:i])
                except ValueError:raise Invalid()
            if ord(c)<32:raise Invalid()
            if c=='\\':
                lexical='escape'
                if i==len(text):terminal(a,role,owner,depth);raise Pending()
                c=text[i];i+=1
                if c=='u':
                    for _ in range(4):
                        lexical='unicode_escape'
                        if i==len(text):terminal(a,role,owner,depth);raise Pending()
                        if text[i] not in '0123456789abcdefABCDEF':raise Invalid()
                        i+=1
                elif c not in '"\\/bfnrt':raise Invalid()
                lexical='string'
        terminal(a,role,owner,depth);raise Pending()
    def value(path,depth):
        nonlocal i,expect,lexical,current_path
        space();expect='value';current_path=list(path)
        n=node('value',path,depth)
        if i==len(text):raise Pending()
        c=text[i]
        if c in '{[':
            result=container(path,depth,c)
        elif c=='"':result=string(n,depth,'string_value')
        elif c in '-0123456789':
            a=i
            while i<len(text) and text[i] in '-+0123456789.eE':i+=1
            terminal(a,'number',n,depth);lexical='number'
            raw=text[a:i]
            if not re.fullmatch(r'-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?',raw):
                if i==len(text) and re.fullmatch(r'-?|(?:-?(?:0|[1-9][0-9]*))(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?',raw):raise Pending()
                raise Invalid()
            result=json.loads(raw);n['value']=result
            if i==len(text):raise Pending()
            lexical='between'
        elif c in 'tfn':
            word={'t':'true','f':'false','n':'null'}[c];a=i
            for ch in word:
                if i==len(text):terminal(a,'literal',n,depth);lexical='literal';raise Pending()
                if text[i]!=ch:raise Invalid()
                i+=1
            terminal(a,'literal',n,depth);result=json.loads(word)
        else:raise Invalid()
        n.update(value=result,complete=True,end=i);return result
    def container(path,depth,opening):
        nonlocal i,expect,current_path
        kind='object' if opening=='{' else 'array';closing='}' if opening=='{' else ']'
        n=node(kind,path,depth);n['value']={} if kind=='object' else [];stack.append(n)
        symbol(opening,n,depth);space();expect='key_or_close' if kind=='object' else 'value_or_close'
        if i==len(text):raise Pending()
        if text[i]==closing:symbol(closing,n,depth);stack.pop();n.update(complete=True,end=i);return n['value']
        seq=node('members' if kind=='object' else 'elements',path,depth+1)
        while True:
            space();expect='key' if kind=='object' else 'value';current_path=list(path)
            if i==len(text):raise Pending()
            if kind=='object':
                member=node('member',path,depth+1)
                if text[i]!='"':raise Invalid()
                key=string(member,depth+1,'key')
                if key in n['keys']:raise Invalid()  # declared duplicate-key rejection contract
                n['keys'].append(key);symbol(':',member,depth+1)
                n['value'][key]=value(path+[key],depth+1);member.update(complete=True,end=i)
            else:n['value'].append(value(path+[len(n['value'])],depth+1))
            space();expect='separator_or_close';current_path=list(path)
            if i==len(text):raise Pending()
            if text[i]==closing:
                seq.update(complete=True,end=i);symbol(closing,n,depth);stack.pop();n.update(complete=True,end=i);return n['value']
            symbol(',',seq,depth+1)
    status='viable_incomplete';root_value=None
    try:
        root_value=value([],0);space()
        if i!=len(text):raise Invalid()
        status='complete'
    except Pending:
        # Root numeric lexeme can be a complete JSON document but remain extendable.
        try:root_value=json.loads(text);status='complete'
        except (ValueError,RecursionError):pass
    except (Invalid,RecursionError):status='dead'
    current=stack[-1] if stack else None
    root_validator=validator_for(schema)(schema)
    def resolve(s):
        for _ in range(20):
            if not isinstance(s,dict) or '$ref' not in s:return s
            ref=s['$ref']
            if not ref.startswith('#/'):return {}
            s=schema
            for k in ref[2:].split('/'):s=s[k.replace('~1','/').replace('~0','~')]
        return {}
    def at(path):
        s=schema
        for k in path:
            s=resolve(s)
            if not isinstance(s,dict):return {}
            s=s.get('items',{}) if isinstance(k,int) else s.get('properties',{}).get(k,s.get('additionalProperties',{}))
        return resolve(s)
    branch_node=next((n for n in reversed(nodes) if n['rule']=='value' and isinstance(at(n['path']),dict) and any(k in at(n['path']) for k in ('anyOf','oneOf'))),None)
    if branch_node and branch_node['path']!=current_path and branch_node['end'] is not None and text[branch_node['end']:].strip(' \t\r\n,]}'):
        branch_node=None
    sc=at(current_path);objsc=at(current['path']) if current else {};schema_state={'coverage':'selected-schema checks; format annotations off','closure_allowed':None}
    if isinstance(sc,dict):
        schema_state['expected_types']=sc.get('type')
        branch_schema=at(branch_node['path']) if branch_node else sc
        for operator in ['anyOf','oneOf']:
            if operator in branch_schema:
                candidates=[];completed=branch_node if branch_node and branch_node['complete'] else None
                for k,branch in enumerate(branch_schema[operator]):
                    state='candidate'
                    if completed:
                        state='matched' if root_validator.evolve(schema=branch).is_valid(completed['value']) else 'ruled_out'
                    candidates.append({'id':k,'state':state})
                schema_state.update(branch_value_complete=bool(completed),branch_group='/'.join(map(str,branch_node['path'] if branch_node else current_path))+'/'+operator,branch_operator=operator,branches=candidates,branch_candidates=sum(c['state']!='ruled_out' for c in candidates))
    if current and current['rule']=='object' and isinstance(objsc,dict) and 'required' in objsc:
        missing=[k for k in objsc['required'] if k not in current['keys']];schema_state.update(required_names=missing,required_remaining=len(missing))
    if current and expect in ('separator_or_close','key_or_close','value_or_close') and lexical=='between' and status!='dead':
        try:schema_state['closure_allowed']=root_validator.evolve(schema=objsc).is_valid(current['value'])
        except Exception:schema_state['closure_allowed']='unknown'
    return {'parse_status':status,'parser':{'depth':len(stack),'state':lexical if lexical!='between' else expect,'container':current['rule'] if current else None},
            'schema_state':schema_state,'productions':nodes,'terminals':terminals,'value':root_value}
