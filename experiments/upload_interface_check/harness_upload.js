// Upload-interface check (2026-11-17): run the production Code.gs, unchanged, in a Node vm with a STATEFUL in-memory
// Script Properties store, so the whole path "doPost upload -> narrative prompt / flags / disclosure gates / family view"
// can be exercised with simulated data from another (fictitious) data set and model. No API is called: UrlFetchApp only
// records the OpenAI request body and returns a fixed text. (experiments/llm1000/gas_harness.js is the stateless version.)
// Usage: node harness_upload.js <steps.json> <out.jsonl>
//   steps.json: [{id, fn, args}] run in order against ONE shared store; for doPost, args = [<payload object>]
//   out.jsonl : {id, fn, returned, payloads: [<captured OpenAI request bodies>]}; last line = {id: "__store__", keys: [...]}
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const CODE = process.env.CODE_GS || path.join(__dirname, '..', '..', 'Code.gs');   // CODE_GS: an adapted copy
const [stepPath, outPath] = process.argv.slice(2);
const store = { OPENAI_API_KEY: 'not-used' };
let captured = [];
const textOut = s => ({ setMimeType: () => textOut(s), getContent: () => s });
const ctx = {
  console, JSON, Math, Date, Object, Array, String, Number, parseInt, parseFloat, isNaN,
  PropertiesService: { getScriptProperties: () => ({
    getProperty: k => (k in store ? store[k] : null),
    setProperty: (k, v) => { store[k] = String(v); },
    deleteProperty: k => { delete store[k]; },
    getKeys: () => Object.keys(store), getProperties: () => Object.assign({}, store) }) },
  UrlFetchApp: { fetch: (url, opts) => {
    if (url.indexOf('api.openai.com') === -1) throw new Error('unexpected fetch ' + url);
    captured.push(JSON.parse(opts.payload));
    return { getResponseCode: () => 200,
             getContentText: () => JSON.stringify({ choices: [{ message: { content: 'SIMULATED NARRATIVE' }, finish_reason: 'stop' }] }) };
  } },
  ContentService: { createTextOutput: textOut, MimeType: { JSON: 'json' } },
  Logger: { log: () => {} }, DriveApp: {}, Utilities: {}, HtmlService: {},
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(CODE, 'utf8'), ctx, { filename: 'Code.gs' });

const steps = JSON.parse(fs.readFileSync(stepPath, 'utf8'));
const out = fs.createWriteStream(outPath);
for (const s of steps) {
  captured = [];
  let ret, err = null;
  try {
    const args = s.fn === 'doPost' ? [{ postData: { contents: JSON.stringify(s.args[0]) } }] : s.args;
    ret = ctx[s.fn].apply(null, args);
    if (ret && typeof ret.getContent === 'function') ret = JSON.parse(ret.getContent());
  } catch (e) { err = String(e); }
  out.write(JSON.stringify({ id: s.id, fn: s.fn, returned: ret === undefined ? null : ret, error: err, payloads: captured }) + '\n');
}
out.write(JSON.stringify({ id: '__store__', keys: Object.keys(store).sort() }) + '\n');
out.end();
console.log('ran', steps.length, 'steps against', CODE);
