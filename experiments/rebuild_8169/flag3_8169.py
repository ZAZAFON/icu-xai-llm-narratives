# -*- coding: utf-8 -*-
"""Flag 3 (SHAP-LIME conflict) on the rebuild models, 1,000-patient cohort (2026-11-10). No API calls.
Agreement score per patient & task (option B, 2026-11-08 discussion): share of the patient's own total |SHAP|
(xai/shap_local.npz, LIME-aligned 523 columns) carried by the LIME top-5 features. Low = the two methods disagree
on what matters. Per-task cutoffs at the lowest 10% and 5%. Also reports the 2026-11-08 rule (LIME top-5 feature
with opposite non-zero sign inside own-SHAP top-30) for comparison.
Output: DNR/20261109_rebuild8169/xai/flag3.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os
import numpy as np, pandas as pd
X = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169\xai')
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
lime = pd.read_json(os.path.join(X, 'lime_runs.jsonl'), lines=True)
lime = lime[lime.group == 'main1000']
z = np.load(os.path.join(X, 'shap_local.npz'))
pos = {int(s): i for i, s in enumerate(z['stay_ids'])}
res = {}
for t in TASKS:
    S = z[t]; sub = lime[lime.task == t]
    agree, old_rule = [], 0
    for _, r in sub.iterrows():
        w = np.array(r.weights); top5 = np.argsort(-np.abs(w))[:5]
        sv = S[pos[r.stay_id]]; tot = np.abs(sv).sum()
        agree.append(np.abs(sv[top5]).sum() / tot if tot else np.nan)
        rank = np.argsort(-np.abs(sv))[:30]
        if any(sv[i] != 0 and i in rank and np.sign(sv[i]) != np.sign(w[i]) for i in top5):
            old_rule += 1
    a = np.array(agree)
    res[t] = {'n': len(a), 'agreement_median': round(float(np.nanmedian(a)), 4),
              'agreement_p25_p75': [round(float(np.nanpercentile(a, q)), 4) for q in (25, 75)],
              'cut_lowest_10pct': round(float(np.nanpercentile(a, 10)), 4),
              'cut_lowest_5pct': round(float(np.nanpercentile(a, 5)), 4),
              'old_rule_top30_opposite': f'{old_rule}/{len(a)}'}
json.dump(res, open(os.path.join(X, 'flag3.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
