# -*- coding: utf-8 -*-
"""Run the website's checkErrorFlags (current local Code.gs, via gas_harness.js) on all 1,000 cohort patients and compare
with the offline counts of experiments/rebuild_8169/flag_rates_8169.py (2026-11-17, after the Flag 3 redesign). No API calls.
Store per patient = the same keys xai_multitask.py uploads (LIME top 10 + probability, run_llm1000.store_for)."""
import json, os, subprocess, sys, collections
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_llm1000 as R

names = R.feature_names()
lime = collections.defaultdict(dict)
for line in open(os.path.join(R.XAI, 'lime_runs.jsonl'), encoding='utf-8'):
    r = json.loads(line)
    if r['group'] == 'main1000':
        lime[str(r['stay_id'])][r['task']] = r
reqs = []
for pid, by in lime.items():
    store = {}
    for t, L in by.items():
        store.update(R.store_for(pid, t, L, names))
    reqs.append({'id': pid, 'fn': 'checkErrorFlags', 'args': [pid], 'store': store})
inp, out = os.path.join(HERE, 'out', 'flags_cohort_in.json'), os.path.join(HERE, 'out', 'flags_cohort_out.jsonl')
json.dump(reqs, open(inp, 'w', encoding='utf-8'))
subprocess.run([R.NODE, os.path.join(HERE, 'gas_harness.js'), inp, out, '--return-json'], check=True)
cnt = collections.Counter()
for line in open(out, encoding='utf-8'):
    h = json.loads(line)
    for f in h['returned']['flags']:
        cnt[(f['type'], f.get('task', ''))] += 1
off = json.load(open(os.path.join(R.XAI, 'flag_rates.json')))
print('website (Code.gs):', dict(sorted(cnt.items())))
print('offline: flag1', off['flag1']['k'], 'flag2', off['flag2']['k'],
      'flag3 top30 none', {t: c['flag_none_in_topK']['k'] for t, c in off['flag3_candidates']['30'].items()},
      'flag4', {t: v['k'] for t, v in off['flag4'].items() if t != 'all'})
# summary for the paper (3.6): website counts are the reference (Flag 4 can differ by one patient from the offline count
# because the website stores LIME weights rounded to 4 decimals)
pat = collections.Counter(); unit = collections.Counter(); anyf = 0; n = 0
for line in open(out, encoding='utf-8'):
    F = json.loads(line)['returned']['flags']; n += 1; anyf += bool(F)
    for t in {f['type'] for f in F}:
        pat[t] += 1
    for f in F:
        unit[f['type'] + ('|' + f['task'] if f.get('task') else '')] += 1
json.dump({'n_patients': n, 'patients_any_flag': anyf, 'patients_by_flag': dict(pat), 'flags_by_type_task': dict(unit)},
          open(os.path.join(HERE, 'out', 'flags_cohort_summary.json'), 'w'), indent=1)
