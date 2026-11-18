// Builds the exact LLM requests the production web app (Code.gs) would send, without calling any API.
// Code.gs is loaded unchanged into a Node vm; PropertiesService is replaced by an in-memory store holding one
// patient's data, and UrlFetchApp.fetch only records the request payload (model, messages, max tokens).
// Usage: node gas_harness.js <requests.json> <out.jsonl>
//   requests.json: [{id, fn: "runExplanation" | "agentChat", args: [...], store: {key: value}}]
//   out.jsonl    : one line per request: {id, payloads: [<OpenAI request body>, ...]}
const fs = require('fs');
const vm = require('vm');
const path = require('path');

const CODE = path.join(__dirname, '..', '..', 'Code.gs');
const [reqPath, outPath] = process.argv.slice(2);

let store = {};
let captured = [];
const ctx = {
  console,
  JSON, Math, Date, Object, Array, String, Number, parseInt, parseFloat, isNaN,
  PropertiesService: { getScriptProperties: () => ({
    getProperty: k => (k in store ? store[k] : null),
    setProperty: () => {}, deleteProperty: () => {}, getKeys: () => Object.keys(store) }) },
  UrlFetchApp: { fetch: (url, opts) => {
    if (url.indexOf('api.openai.com') === -1) throw new Error('unexpected fetch ' + url);
    captured.push(JSON.parse(opts.payload));
    return { getResponseCode: () => 200,
             getContentText: () => JSON.stringify({ choices: [{ message: { content: 'CAPTURED' } }] }) };
  } },
  Logger: { log: () => {} },
  DriveApp: {}, Utilities: {}, ContentService: {}, HtmlService: {},
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(CODE, 'utf8'), ctx, { filename: 'Code.gs' });

const reqs = JSON.parse(fs.readFileSync(reqPath, 'utf8'));
const out = fs.createWriteStream(outPath);
for (const r of reqs) {
  store = r.store; captured = [];
  const ret = ctx[r.fn].apply(null, r.args);
  out.write(JSON.stringify({ id: r.id, payloads: captured, returned: (ret === undefined ? null : ret) }) + '\n');
}
out.end();
console.log('built', reqs.length, 'requests from', CODE);
