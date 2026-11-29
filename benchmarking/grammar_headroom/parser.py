"""Prefix-only RFC 8259 syntax trace, independent of schema validation."""
import re

RULES = {'json':'json → ws value ws', 'value':'value → object | array | string | number | true | false | null',
'object':'object → { ws } | { ws members ws }', 'members':'members → member | member ws , ws members',
'member':'member → string ws : ws value', 'array':'array → [ ws ] | [ ws elements ws ]',
'elements':'elements → value | value ws , ws elements', 'string':'string → " characters "',
'characters':'characters → ε | character characters', 'character':'character → unescaped | escape',
'number':'number → minus int frac exp', 'minus':'minus → ε | -', 'int':'int → 0 | digit1to9 digits',
'frac':'frac → ε | . digits1', 'exp':'exp → ε | e sign digits1 | E sign digits1',
'sign':'sign → ε | + | -', 'digits':'digits → ε | digit digits', 'digits1':'digits1 → digit digits',
'digit':'digit → 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9', 'digit1to9':'digit1to9 → 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9',
'escape':'escape → \\" | \\\\ | \\/ | \\b | \\f | \\n | \\r | \\t | \\u hex hex hex hex',
'hex':'hex → digit | a | b | c | d | e | f | A | B | C | D | E | F',
'unescaped':'unescaped → any Unicode code point except U+0000–U+001F, quotation mark, reverse solidus',
'ws':'ws → ε | space ws | tab ws | LF ws | CR ws', 'true':'true → true', 'false':'false → false', 'null':'null → null'}

class Pending(Exception): pass
class Dead(Exception): pass


def annotate(text):
    i, spans, stack, active = 0, [], [], []
    def ws():
        nonlocal i
        while i<len(text) and text[i] in ' \t\r\n': i+=1
    def need(c):
        nonlocal i
        if i==len(text): raise Pending()
        if text[i]!=c: raise Dead()
        i+=1
    def production(name, fn):
        nonlocal active
        start=i; stack.append(name)
        try: fn()
        except (Pending,Dead):
            if not active: active=list(stack)
            raise
        finally:
            spans.append({'start':start,'end':i,'production_ids':[name]})
            stack.pop()
    def string():
        nonlocal i
        need('"')
        while True:
            if i==len(text):raise Pending()
            c=text[i]
            if c=='"':i+=1;return
            if ord(c)<32:raise Dead()
            i+=1
            if c=='\\':
                if i==len(text):raise Pending()
                if text[i]=='u':
                    i+=1
                    for _ in range(4):
                        if i==len(text):raise Pending()
                        if text[i] not in '0123456789abcdefABCDEF':raise Dead()
                        i+=1
                elif text[i] in '"\\/bfnrt':i+=1
                else:raise Dead()
    def number():
        nonlocal i
        match=re.match(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?',text[i:])
        if not match:
            if text[i:]=='-':i=len(text);raise Pending()
            raise Dead()
        i+=len(match[0])
        if i<len(text) and text[i] in '.eE':
            remainder=text[i:]
            if re.fullmatch(r'(?:\.|[eE][+-]?)',remainder):i=len(text);raise Pending()
    def literal(word):
        nonlocal i
        for c in word:need(c)
    def member():
        production('string',string);ws();need(':');ws();value()
    def container(opening, closing, contents, item):
        need(opening);ws()
        if i<len(text) and text[i]==closing:need(closing);return
        def sequence():
            item();ws()
            while i<len(text) and text[i]==',':
                need(',');ws();item();ws()
        production(contents,sequence);need(closing)
    def value_body():
        if i==len(text):raise Pending()
        c=text[i]
        if c=='{':production('object',lambda:container('{','}','members',lambda:production('member',member)))
        elif c=='[':production('array',lambda:container('[',']','elements',value))
        elif c=='"':production('string',string)
        elif c in '-0123456789':production('number',number)
        elif c in 'tfn':
            word={'t':'true','f':'false','n':'null'}[c];production(word,lambda:literal(word))
        else:raise Dead()
    def value():production('value',value_body)
    def document():
        ws();value();ws()
        if i<len(text):raise Dead()
    try:production('json',document);status='complete';bad=None
    except Pending:status='viable_incomplete';bad=None
    except Dead:status='dead';bad=i
    return {'parse_status':status,'spans':spans,'active_productions':active,'open_constituents':active,'first_invalid_position':bad}
