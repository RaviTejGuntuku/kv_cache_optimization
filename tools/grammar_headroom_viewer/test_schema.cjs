const assert=require('node:assert/strict');
const {resolvePath,validationIssues,schemaLines,originalSchema}=require('./schema.js');
const schema={definitions:{item:{type:'object',required:['a/b','properties.desired'],properties:{'a/b':{type:'string'}}}},properties:{item:{$ref:'#/definitions/item'}}};
const record={completion:'complete',json_syntax_ok:true,schema_ok:false,errors:[{validator:'required',message:"'a/b' is a required property",path:['item'],schema_path:['properties','item','required']}]};
assert.deepEqual(resolvePath(schema,['properties','item','required']).path,['definitions','item','required']);
assert.deepEqual(validationIssues(record,schema)[0].target,['definitions','item','required',0]);
assert.deepEqual(validationIssues({...record,errors:[{...record.errors[0],message:"'properties.desired' is a required property"}]},schema)[0].target,['definitions','item','required',1]);
assert.equal(resolvePath({$ref:'#'},['missing']),null);
assert.equal(resolvePath({$ref:'https://example.test/schema'},['required']),null);
assert.deepEqual(resolvePath({'a/b':{type:'string'},$ref:'#/a~1b'},['type']).path,['a/b','type']);
const alternatives={oneOf:[{required:['name']},{type:'string'}]};
const errors=[{validator:'oneOf',schema_path:['oneOf'],path:['items',0],context:[{validator:'required',message:"'name' is a required property",schema_path:[0,'required'],path:[]}]}];
const issues=validationIssues({...record,errors},alternatives);
assert.deepEqual(issues.map(x=>x.target),[['oneOf'],['oneOf',0,'required',0]]);
assert.equal(issues[1].context,true);
assert.deepEqual(issues[1].instancePath,['items',0]);
for(const change of [{completion:'output_limit'},{json_syntax_ok:false},{schema_ok:true}])assert.equal(validationIssues({...record,...change},schema).length,0);
assert.equal(validationIssues({...record,errors:[{validator:'const',schema_path:['properties','absent','const']}]},schema)[0].target,undefined);
const original={type:'string'};
assert.deepEqual(originalSchema({condition:{prompt:'Generate JSON\nJSON Schema: '+JSON.stringify(original),schema:{...original,const:'evaluator only'}}}),original);
assert.deepEqual(originalSchema({condition:{schema:false}}),false);
for(const value of [schema,alternatives,{'a"b':'<script>bad()</script>'},false,{},[1,null,true]]){
 assert.equal(schemaLines(value).map(l=>l.text).join('\n'),JSON.stringify(value,null,2));
}
console.log('Schema viewer checks passed: refs, missing fields, branch contexts, original prompt and JSON preservation.');
