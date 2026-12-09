const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const html = fs.readFileSync(path.join(__dirname, '../index.html'), 'utf8');
const start = html.indexOf('function prettyJSON');
const end = html.indexOf('function renderFinal', start);
const context = {};
vm.createContext(context);
vm.runInContext(html.slice(start, end), context);
for (const value of [{a:'quoted "text"', b:[true,null,{},[]]}, [1,2], {}, []]) {
  assert.deepEqual(JSON.parse(context.prettyJSON(JSON.stringify(value))), value);
}
const wire = '{"big":12345678901234567890123,"precise":1.050}';
const formatted = context.prettyJSON(wire);
assert(formatted.includes('12345678901234567890123'));
assert(formatted.includes('1.050'));
console.log('Presentation formatting preserves values and numeric spelling');
