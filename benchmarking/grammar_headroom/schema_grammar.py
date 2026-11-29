"""Offline schema-compiled EBNF and independent semantic guards for synced runs.

The compiler's ordered-object language is NOT equivalent to JSON Schema. Preserve
that distinction in every exported artifact; never use this observer as a mask.
"""
import argparse
import json
from pathlib import Path
import xgrammar as xgr
from jsonschema.validators import validator_for


def compile_schema(schema):
    grammar=xgr.Grammar.from_json_schema(schema,strict_mode=False,any_order=False)
    compiler=xgr.GrammarCompiler(xgr.TokenizerInfo([b'a']),max_threads=1)
    details = {
        'compiler':'XGrammar 0.2.8', 'formalism':'Schema-derived EBNF + JSON Schema semantic guards',
        'exact_schema_equivalence':False,
        'coverage':'Compiled CFG uses schema property order. A rejection can be an ordering/serialization restriction, not a schema violation. Compiler support is incomplete; independent JSON Schema validation remains authoritative. No decoding masks were applied.',
        'ebnf':str(grammar),
        'guarded_start':'document ::= JSON_value WHERE JSONSchema(schema, JSON_value) = valid',
        'limitations':['Object order is fixed by the compiler.', 'Non-disjoint oneOf can be relaxed to anyOf.', 'pattern combined with length bounds may ignore length bounds.', 'Other unsupported constraints require independent semantic guards.'],
    }
    try:compiled=compiler.compile_grammar(grammar)
    except Exception as e:
        compiled=None
        details['matcher_error']=str(e)
    return compiled,details


def observe(compiled,text):
    if compiled is None:return {'status':'unavailable','first_rejected_character':None}
    matcher=xgr.GrammarMatcher(compiled,terminate_without_stop_token=True)
    first=None
    # Character offsets match the UI's Array.from() indexing, including Unicode.
    for i,char in enumerate(text):
        if not matcher.accept_string(char):first=i;break
    return {'first_rejected_character':first,
            'status':'rejected' if first is not None else ('complete' if matcher.is_completed() else 'viable_incomplete')}


def export(path):
    bundle=json.loads(path.read_text())
    for task in bundle['tasks']:
        if not task['runs']:continue
        try:compiled,details=compile_schema(task['schema'])
        except Exception as e:
            task['schema_grammar']={'formalism':'JSON Schema semantic guards','coverage':'CFG compilation unavailable: '+str(e),'exact_schema_equivalence':False}
            continue
        task['schema_grammar']=details
        validator=validator_for(task['schema'])(task['schema'])
        cache={}
        for run in task['runs']:
            text=run.get('output','')
            if text not in cache:
                result=observe(compiled,text)
                try:
                    value=json.loads(text)
                    result['guard_violations']=[{'instance_path':e.json_path,'schema_path':'/'+ '/'.join(map(str,e.absolute_schema_path)), 'keyword':e.validator,'message':e.message} for e in validator.iter_errors(value)]
                except (ValueError,RecursionError):result['guard_violations']=None
                cache[text]=result
            run['schema_grammar_result']=cache[text]
        print('GRAMMAR',task['task_id'],len(details['ebnf']),flush=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(bundle,separators=(',',':')));temp.replace(path)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('summary',type=Path);args=ap.parse_args();export(args.summary)
