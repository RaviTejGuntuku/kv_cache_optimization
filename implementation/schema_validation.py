"""jsonschema oracle with exact JSON-decimal numeric semantics.

The compiler/runtime do not call this to choose values or repair outputs.
The pattern assertion uses Node ECMAScript Unicode regex semantics; Python re
classifies whitespace and digits differently. Other keywords use jsonschema.
"""
import json
import subprocess
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from jsonschema import Draft202012Validator, ValidationError, validators


def _multiple_of(validator,divisor,value,schema):
    if not validator.is_type(value,'number'):return
    # Fraction independently checks divisibility; Decimal division can round
    # under the process's arithmetic context before the integer test.
    quotient=Fraction(str(value))/Fraction(str(divisor))
    if quotient.denominator!=1:
        yield ValidationError(f'{value} is not a multiple of {divisor}')


# AdvanceStringIndex(..., true) searches only Unicode code-point boundaries.
# Sticky matching avoids V8's unanchored zero-width search inside surrogate pairs.
ECMA_SEARCH_JS = r"""
function ecmaSearch(pattern, value) {
    const regexp = new RegExp(pattern, "uy");
    for (let index = 0; ; ) {
        regexp.lastIndex = index;
        if (regexp.test(value)) return true;
        if (index === value.length) return false;
        index += value.codePointAt(index) > 0xffff ? 2 : 1;
    }
}
"""


@lru_cache(maxsize=4096)
def _ecma_pattern_matches(pattern,value):
    code=(ECMA_SEARCH_JS + 'const fs=require("fs"); const [p,v]=JSON.parse(fs.readFileSync(0,"utf8")); '
          'console.log(JSON.stringify(ecmaSearch(p,v)));')
    process=subprocess.run(['node','-e',code],input=json.dumps([pattern,value]),
                           text=True,capture_output=True,timeout=5)
    if process.returncode:
        raise ValueError('ECMAScript pattern oracle failed: '+process.stderr[:1000])
    return json.loads(process.stdout)


def _pattern(validator,pattern,value,schema):
    if validator.is_type(value,'string') and not _ecma_pattern_matches(pattern,value):
        yield ValidationError(f'{value!r} does not match {pattern!r}')


def _pattern_properties(validator,patterns,value,schema):
    if not validator.is_type(value,'object'):return
    for pattern,subschema in patterns.items():
        for key,item in value.items():
            if _ecma_pattern_matches(pattern,key):
                yield from validator.descend(item,subschema,path=key,schema_path=pattern)


def _additional_properties(validator,additional,value,schema):
    if not validator.is_type(value,'object'):return
    declared=schema.get('properties',{})
    patterns=schema.get('patternProperties',{})
    for key,item in value.items():
        if key in declared or any(_ecma_pattern_matches(pattern,key) for pattern in patterns):continue
        if additional is False:
            yield ValidationError(f'Additional property {key!r} is not allowed')
        elif additional is not True:
            yield from validator.descend(item,additional,path=key)


@lru_cache(maxsize=None)
def _exact_class(base):
    def integer(checker,value):
        if isinstance(value,Decimal):
            return value.is_finite() and value==value.to_integral_value()
        return base.TYPE_CHECKER.is_type(value,'integer')
    return validators.extend(base,{'multipleOf':_multiple_of,'pattern':_pattern,
                             'patternProperties':_pattern_properties,'additionalProperties':_additional_properties},
                             type_checker=base.TYPE_CHECKER.redefine('integer',integer))


def validator_for(schema):
    base=validators.validator_for(schema,default=Draft202012Validator)
    return _exact_class(base)(schema)
