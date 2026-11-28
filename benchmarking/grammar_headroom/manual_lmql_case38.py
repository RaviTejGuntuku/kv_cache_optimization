"""Handwritten TwinCAT configuration assertions, applied after native values.

No schema is loaded, compiled or interpreted here. A failed assertion ends the
first attempt through ManualConstraintDeadEnd; no value is changed or retried.
"""
import re
from .manual_lmql_case40 import obj, string, num, boolean, optional, array, stringarray, objectonly, fail
from .structured_generation_session import ManualConstraintDeadEnd

_SYMBOL = re.compile(r'^%(s|i|l|pp|tp|f|ctrl|ctx|tr)%.+%\1%$')

def closed(x, allowed, p):
    unknown=set(x)-set(allowed)
    if unknown:fail('additionalProperties',p,'unexpected property '+sorted(unknown)[0])
def integer(x,p):
    # Draft4's original jsonschema type checker excludes integral floats.
    if not isinstance(x,int) or isinstance(x,bool):fail('type',p,'expected Draft4 integer')
def nonempty(x,p):
    string(x,p)
    if not x:fail('minLength',p,'expected nonempty string')
def enum(x, choices, p):
    if x not in choices:fail('enum',p,'unexpected enum value')
def symbol(x,p):
    string(x,p)
    if _SYMBOL.search(x) is None:fail('pattern',p,'symbol delimiters must agree')
def actions(x,p,minimum=0):
    array(x,p,minimum)
    for i,v in enumerate(x):action(v,p+[i])
def values(x,p):
    array(x,p)
    for i,v in enumerate(x):value(v,p+[i])
def value(x,p):
    obj(x,('objectType',),p);k=x['objectType']
    if k=='StaticValue':
        obj(x,('value','valueType'),p);string(x['valueType'],p+['valueType'])
        if x['value'] is None:fail('anyOf',p+['value'],'null is not an allowed static value')
    elif k=='Symbol':obj(x,('symbolExpression',),p);symbol(x['symbolExpression'],p+['symbolExpression'])
    elif k=='EventDataObject':obj(x,('propertyPath',),p);string(x['propertyPath'],p+['propertyPath'])
    elif k=='FunctionExpression':obj(x,('functionExpression',),p);string(x['functionExpression'],p+['functionExpression'])
    else:fail('anyOf',p,'unknown value objectType')
def expression(x,p):
    obj(x,('compare1','compare2','compareOperator'),p)
    value(x['compare1'],p+['compare1']);value(x['compare2'],p+['compare2'])
    enum(x['compareOperator'],('==','===','!=','!==','<','<=','>','>='),p+['compareOperator'])
    if 'logic' in x and x['logic'] is not None:enum(x['logic'],('AND','OR'),p+['logic'])
def condition_part_branch(x,p,kind):
    obj(x,(),p);optional(x,('showThenActions',),p,boolean)
    if kind in ('if','elseif'):
        if kind in x:expression(x[kind],p+[kind])
        if 'then' in x:actions(x['then'],p+['then'])
    elif 'else' in x:actions(x['else'],p+['else'])
def condition_part(x,p):
    # The three open branches have no required keys and can overlap. Preserve
    # actual anyOf semantics rather than requiring all recognizable fields.
    for kind in ('if','elseif','else'):
        try:condition_part_branch(x,p,kind);return
        except ManualConstraintDeadEnd:pass
    fail('anyOf',p,'condition part matches no alternative')
def action(x,p):
    obj(x,('objectType',),p);k=x['objectType']
    if k=='Condition':
        # true and false are required but have no child assertions in source.
        obj(x,('true','false'),p)
        if 'parts' in x:
            array(x['parts'],p+['parts'])
            for i,v in enumerate(x['parts']):condition_part(v,p+['parts',i])
    elif k=='SwitchCase':
        obj(x,('compare','cases','caseDefault'),p);value(x['compare'],p+['compare'])
        array(x['cases'],p+['cases'])
        for i,v in enumerate(x['cases']):
            q=p+['cases',i];obj(v,('actions','caseValue'),q);actions(v['actions'],q+['actions']);value(v['caseValue'],q+['caseValue'])
        d=x['caseDefault'];q=p+['caseDefault'];obj(d,('actions',),q);actions(d['actions'],q+['actions'])
    elif k=='WriteToSymbol':
        obj(x,('symbolExpression','value'),p);symbol(x['symbolExpression'],p+['symbolExpression']);value(x['value'],p+['value'])
    elif k in ('Function','ActionTemplate','ControlApiFunction'):
        if k=='Function':obj(x,('fn','fnParams'),p);string(x['fn'],p+['fn'])
        elif k=='ActionTemplate':obj(x,('templateName','fnParams'),p);string(x['templateName'],p+['templateName']);optional(x,('description',),p,string)
        else:obj(x,('control','fn'),p);string(x['control'],p+['control']);string(x['fn'],p+['fn'])
        if 'fnParams' in x:values(x['fnParams'],p+['fnParams'])
    elif k=='JavaScript':
        obj(x,('sourceLines',),p);stringarray(x['sourceLines'],p+['sourceLines']);optional(x,('injectContextObject',),p,boolean)
        if 'waitMode' in x:enum(x['waitMode'],('Synchronous','Asynchronous'),p+['waitMode'])
    elif k=='FunctionExpression':obj(x,('functionExpression',),p);string(x['functionExpression'],p+['functionExpression'])
    elif k=='Comment':optional(x,('target',),p,string)
    else:fail('anyOf',p,'unknown action objectType')
    optional(x,('active','collapsed','asyncWait'),p,boolean)
    for key in ('success','error'):
        if key in x:actions(x[key],p+[key])
def trigger(x,p):
    obj(x,('event','actions'),p);closed(x,('event','actions','preventDefault','displayName'),p)
    nonempty(x['event'],p+['event']);actions(x['actions'],p+['actions'],1)
    optional(x,('preventDefault',),p,boolean);optional(x,('displayName',),p,string)
def language_map(x,p):
    obj(x,(),p)
    for key,v in x.items():
        if isinstance(v,str):continue
        stringarray(v,p+[key])
def symbol_type(x,p):
    string(x,p)
    if len(x)<6:fail('minLength',p,'expected length >= 6')
    if not x.startswith('tchmi:'):fail('pattern',p,'expected tchmi: prefix')
def resource(x,p,theme=False):
    obj(x,(),p);optional(x,('name',),p,nonempty);optional(x,('description',),p,string)
    if 'type' in x:enum(x['type'],('Stylesheet','ThemedValues') if theme else ('Stylesheet','JavaScript'),p+['type'])
    if not theme:obj(x,('name','type'),p)
def check38(key,x):
    p=[key]
    if key in ('$schema','basePath','locale','startupView','loginPage','languageFallback'):string(x,p)
    elif key=='activeTheme':nonempty(x,p)
    elif key=='scaleMode':enum(x,('None','ScaleToFill','ScaleToFit','ScaleToFitWidth','ScaleToFitHeight'),p)
    elif key=='dependencyFiles':
        array(x,p)
        for i,v in enumerate(x):resource(v,p+[i])
    elif key=='themes':
        obj(x,(),p)
        for name,v in x.items():
            q=p+[name];obj(v,(),q);optional(v,('replacesThemeForControls','replacesThemeForPackageComponents'),q,stringarray)
            if 'resources' in v:
                array(v['resources'],q+['resources'])
                for i,r in enumerate(v['resources']):resource(r,q+['resources',i],True)
    elif key=='tcHmiServer':
        obj(x,(),p);optional(x,('websocketIntervalTime','websocketTimeout','websocketSystemTimeout'),p,integer)
        if 'websocketSubscriptionMode' in x:enum(x['websocketSubscriptionMode'],('Change','Poll'),p+['websocketSubscriptionMode'])
    elif key in ('packages','userControls','content','views','userFunctions','keyboardLayouts'):
        array(x,p)
        for i,v in enumerate(x):
            q=p+[i];obj(v,(),q)
            if key=='packages':optional(v,('name','basePath'),q,string)
            else:
                optional(v,('url',),q,string)
                if key in ('userControls','keyboardLayouts','content','views'):obj(v,('url',),q)
                if key in ('content','views'):
                    obj(v,('preload',),q);optional(v,('preload','keepAlive','preloadBindings'),q,boolean)
                    if key=='content':optional(v,('loadSync',),q,boolean)
    elif key=='symbols':
        obj(x,('internal',),p);obj(x['internal'],(),p+['internal'])
        for name,v in x['internal'].items():
            q=p+['internal',name];obj(v,('type',),q);symbol_type(v['type'],q+['type']);optional(v,('persist','readonly'),q,boolean)
        if 'themedResources' in x:
            obj(x['themedResources'],(),p+['themedResources'])
            for name,v in x['themedResources'].items():
                q=p+['themedResources',name];obj(v,('type',),q);symbol_type(v['type'],q+['type']);optional(v,('description',),q,string);optional(v,('values',),q,objectonly)
    elif key=='trigger':
        array(x,p)
        for i,v in enumerate(x):trigger(v,p+[i])
    elif key=='actionTemplates':
        array(x,p)
        for i,v in enumerate(x):
            q=p+[i];obj(v,(),q);optional(v,('name','category'),q,string)
            if 'actions' in v:array(v['actions'],q+['actions'])
            if 'parameters' in v:
                array(v['parameters'],q+['parameters'])
                for j,r in enumerate(v['parameters']):
                    s=q+['parameters',j];obj(r,(),s);optional(r,('name','type','description','structDataType'),s,string)
    elif key in ('languages','languagesForFramework'):language_map(x,p)
    elif key in ('languagesForControls','languagesForFunctions'):
        # Nested `languages` is a nonstandard schema keyword, not properties.
        obj(x,(),p)
        for name,v in x.items():obj(v,(),p+[name])
    elif key=='disableLoadingOptimization':boolean(x,p)
    elif key=='tcspeech':
        obj(x,(),p);optional(x,('domain',),p,string);optional(x,('enableSpeaker','enableMicrophone'),p,boolean)
        for k in ('defaultVolume','confidenceThreshold'):
            if k in x:
                num(x[k],p+[k])
                if not 0<=x[k]<=1:fail('minimum/maximum',p+[k],'expected [0,1]')
    elif key=='creatorSettings':
        obj(x,('viewport',),p);v=x['viewport'];q=p+['viewport'];obj(v,('defaultHeight','defaultWidth'),q)
        for k in ('defaultHeight','defaultWidth'):num(v[k],q+[k])
    elif key=='binding':
        obj(x,('symbolError',),p);closed(x,('symbolError',),p);enum(x['symbolError'],('Ignore','Reset'),p+['symbolError'])
    elif key=='systemPopups':
        obj(x,('providerName',),p);closed(x,('providerName',),p);string(x['providerName'],p+['providerName'])
    elif key=='systemKeyboard':
        obj(x,('providerName',),p);closed(x,('providerName','projectKeyboardMapping','layout'),p);string(x['providerName'],p+['providerName'])
        if 'layout' in x:obj(x['layout'],(),p+['layout']);optional(x['layout'],('height',),p+['layout'],num)
        if 'projectKeyboardMapping' in x:
            mapping=x['projectKeyboardMapping'];q=p+['projectKeyboardMapping'];obj(mapping,(),q)
            for name,v in mapping.items():
                r=q+[name];obj(v,('decimal','numeric','text'),r)
                for k,w in v.items():string(w,r+[k])
