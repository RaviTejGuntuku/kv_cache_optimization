// Run with node tools/grammar_headroom_viewer/feature60-review.test.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(__dirname + '/feature60-review.html', 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
new vm.Script(script);
const context = vm.createContext({});
vm.runInContext(script.slice(script.indexOf('const pointerEscape='),
  script.indexOf('function interactiveOutput')), context);
const {schemaAssociations: map, valueAt} = context;
const schema = {
  $defs: {T: {properties: {'a/b': {type: 'string'}}, required: ['a/b']}},
  properties: {items: {type: 'array', items: {$ref: '#/$defs/T'}, uniqueItems: true}}
};
const rules = map(schema, '/items/0/a~1b').rules;
assert(rules.some(r => r.path === '/$defs/T/properties/a~1b'));
assert(rules.some(r => r.path === '/$defs/T/required'));
assert(rules.some(r => r.schema.uniqueItems === true));
const branches = map({properties: {mode: {enum: ['a', 'b']}},
  then: {properties: {mode: {const: 'a'}}}}, '/mode').rules;
assert(branches.some(r => r.candidate && r.schema.const === 'a'));
assert(branches.some(r => !r.candidate && r.schema.enum));
const patterns = map({patternProperties: {'^x': {type: 'integer'}},
  additionalProperties: false}, '/xyz').rules;
assert(patterns.some(r => r.schema.type === 'integer'));
assert(!patterns.some(r => r.schema === false));
assert(map({additionalProperties: false}, '/extra').rules.some(r => r.schema === false));
assert(map({$ref: 'external.json'}, '').warnings.length === 1);
assert(map({$defs: {T: {$ref: '#/$defs/T'}}, $ref: '#/$defs/T'}, '').rules.length < 5);
assert(valueAt({'a/b': null}, '/a~1b').present);
assert(!valueAt({}, '/missing').present);
assert(map({prefixItems: [{type: 'number'}], items: false}, '/0').rules.some(r => r.schema.type === 'number'));
assert(map({prefixItems: [{type: 'number'}], items: false}, '/1').rules.some(r => r.schema === false));
console.log('Schema navigation regressions passed.');
