# -*- coding: utf-8 -*-
"""Check the error flags of uploaded patients with the CURRENT local Code.gs (before the user redeploys):
reads each patient's stored keys from the deployed web app (doPost getProps, read-only) and runs
checkErrorFlags() in gas_harness.js. Usage: python check_flags_live.py <stay_id> [...]"""
import json, os, subprocess, sys, requests
HERE = os.path.dirname(os.path.abspath(__file__))
URL = "YOUR_GAS_WEB_APP_URL/exec"
reqs = []
for pid in sys.argv[1:]:
    store = {}
    for pre in ('topFeatures_', 'prediction_', 'probability_', 'shapLocal_'):
        r = requests.post(URL, json={'action': 'getProps', 'prefix': pre + pid}, timeout=120)
        store.update({k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for k, v in r.json().items()})
    reqs.append({'id': pid, 'fn': 'checkErrorFlags', 'args': [pid], 'store': store})
inp, out = os.path.join(HERE, 'out', 'flags_in.json'), os.path.join(HERE, 'out', 'flags_out.jsonl')
json.dump(reqs, open(inp, 'w', encoding='utf-8'))
subprocess.run([r'C:\Program Files\nodejs\node.exe', os.path.join(HERE, 'gas_harness.js'), inp, out, '--return-json'], check=True)
for line in open(out, encoding='utf-8'):
    print(line.strip()[:2000])
