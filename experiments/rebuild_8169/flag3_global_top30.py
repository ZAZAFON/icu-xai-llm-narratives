# -*- coding: utf-8 -*-
"""Flag 3 redesign, 2026-11-17 (1111 meeting; user chose "global top 30, all patients"). No API calls.
Rule: flag a task when NONE of the patient's LIME top-5 features is among the task's 30 most important features of the
GLOBAL SHAP (feature_important_dict in shap_dict.pkl = the website's global SHAP ranking). Replaces the 2026-11-10 rule
(LIME top-5 share of the patient's own SHAP), so the per-patient SHAP is no longer needed.
Why 30 and not 20 or a lowest-5% cutoff: flag_rates_8169.py (DNR/20261109_rebuild8169/xai/flag_rates.json). LIME top-5
sets repeat across patients (DNR: 675/1,000 share one set), so a coverage score takes a few tied values and a
percentile cutoff flags 0% or 30-40%; "none in top 20" flags 79% of DNR patients; "none in top 30" flags DNR 7.2%,
30-day mortality 6.2%, the three acute tasks 0%.
Prints the JS constant pasted into Code.gs (FLAG3_GLOBAL_SHAP_TOP30) and writes xai/flag3_global_top30.json."""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os, pickle

BASE = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
K = 30
sd = pickle.load(open(os.path.join(BASE, 'shap_dict.pkl'), 'rb'))
top = {t: [f for f, _ in sorted(sd[t]['feature_important_dict'].items(), key=lambda x: x[1], reverse=True)[:K]] for t in TASKS}
json.dump(top, open(os.path.join(BASE, 'xai', 'flag3_global_top30.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('var FLAG3_GLOBAL_SHAP_TOP30 = {')
for t in TASKS:
    print(f'  {t}: {json.dumps(top[t], ensure_ascii=False)},')
print('};')
