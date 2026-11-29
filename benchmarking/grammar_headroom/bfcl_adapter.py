"""JSON serialization adapter around the pinned official BFCL AST checker."""
import ast
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def load_checker(checkout):
    root=Path(checkout)/'berkeley-function-call-leaderboard'
    sys.path.insert(0,str(root))
    # The official model registry imports every provider SDK. The AST evaluator
    # only needs the function-name conversion flag. Our serialized names are
    # literal original names, so no underscore/dot rewriting is appropriate.
    config=ModuleType('bfcl_eval.constants.model_config')
    config.MODEL_CONFIG_MAPPING={'schema-study':SimpleNamespace(underscore_to_dot=False)}
    sys.modules[config.__name__]=config
    checker=importlib.import_module('bfcl_eval.eval_checker.ast_eval.ast_checker').ast_checker
    language=importlib.import_module('bfcl_eval.constants.enums').Language.PYTHON
    return checker,language


def parse_calls(text,relaxed=False):
    if not relaxed:
        calls=json.loads(text)
        if not isinstance(calls,list):raise ValueError('Expected call array')
        if any(not isinstance(c,dict) or set(c)!={'name','arguments'} or
               not isinstance(c['name'],str) or not isinstance(c['arguments'],dict) for c in calls):
            raise ValueError('Expected exact name/arguments objects')
        return [{c['name']:c['arguments']} for c in calls]
    # Relaxed means ordinary Python-like calls, not arbitrary prose requiring
    # another LLM judge. No schema mask; literal keyword arguments only.
    tree=ast.parse(text.strip(),mode='exec')
    result=[]
    for statement in tree.body:
        if not isinstance(statement,ast.Expr) or not isinstance(statement.value,ast.Call):
            raise ValueError('Ambiguous relaxed call extraction')
        call=statement.value
        if call.args or any(k.arg is None for k in call.keywords):raise ValueError('Keyword calls required')
        name=ast.unparse(call.func)
        if not all(piece.isidentifier() for piece in name.split('.')):raise ValueError('Invalid function name')
        arguments={k.arg:ast.literal_eval(k.value) for k in call.keywords}
        if len(arguments)!=len(call.keywords):raise ValueError('Duplicate argument')
        result.append({name:arguments})
    if not result:raise ValueError('No calls')
    return result


def evaluate(checker,language,task,text,relaxed=False):
    try:calls=parse_calls(text,relaxed)
    except (ValueError,SyntaxError,TypeError,json.JSONDecodeError) as error:
        return dict(valid=False,error_type='serialization_or_extraction',error=[str(error)])
    return checker(task['original']['function'],calls,task['answer']['ground_truth'],
                   language,task['stratum'],'schema-study')
