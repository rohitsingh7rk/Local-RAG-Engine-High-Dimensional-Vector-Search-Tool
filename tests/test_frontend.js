// Node-only frontend logic checks. No browser, package install or external service.
const fs=require('fs'), path=require('path'), vm=require('vm'), assert=require('assert');
const html=fs.readFileSync(path.join(__dirname,'..','index.html'),'utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const stub={addEventListener(){},getContext(){return {};}};
const context=vm.createContext({
  document:{getElementById(){return stub;}},
  window:{addEventListener(){}},
  console,
});
vm.runInContext(script.slice(0, script.lastIndexOf('resize(); drawFrame();')),context);
function test(expression) { assert.ok(vm.runInContext(expression,context),expression); }
test('API === ""');
test('escapeHtml("<img src=x> & \\"hi\\"") === "&lt;img src=x&gt; &amp; &quot;hi&quot;"');
test('JSON.stringify(textToEmbedding("binary tree"))===JSON.stringify(textToEmbedding("binary tree"))');
test('textToEmbedding("binary tree").length===16');
test('textToEmbedding("binary tree")[0]>textToEmbedding("binary tree")[8]');
test('pca2D([Array(16).fill(1),Array(16).fill(1)]).flat().every(Number.isFinite)');
test('(()=>{let v=[Array(16).fill(0),Array(16).fill(1),Array(16).fill(2)];let p=pca2D(v);return JSON.stringify(p[1])===JSON.stringify(projectVector(v[1]));})()');
test('Object.values(categoryColor("__proto__")).length > 0 && categoryColor("__proto__")===COL.default');
console.log('8 frontend logic checks passed.');
