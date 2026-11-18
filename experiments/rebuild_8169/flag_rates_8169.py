# -*- coding: utf-8 -*-
"""Trigger rates of the four cross-task flags in the 1,000-patient cohort, and the Flag 3 redesign (2026-11-16). No API calls.
1111 meeting: (a) "count the trigger rates of flags 1-4"; (b) Flag 3 drops "personal LIME vs personal SHAP" and instead checks the LIME
top-5 against the GLOBAL SHAP top 20-30 ("not in the top 20 counts as 0"), with a threshold to be evaluated.

Same inputs and rules as Code.gs checkErrorFlags (website):
  probability     = LIME case probability (lime_runs.jsonl, group main1000; all 5 tasks for each of the 1,000 patients)
  high risk       = probability >= 0.65 (GATE_HIGH_RISK_THRESHOLD); low = < 0.65
  Flag 1          = all three acute tasks low AND 30-day mortality high
  Flag 2          = all three acute tasks low AND DNR high
  Flag 3 (current)= share of the patient's own |SHAP| (all 523) carried by the LIME top-5 < task cutoff (shap_local_single.npz)
  Flag 4          = high risk AND normalised entropy of the LIME top-10 |weights| >= task cutoff
Flag 3 candidates (global SHAP importance = feature_important_dict in shap_dict.pkl, the website's global SHAP):
  coverage_K = sum of global importance of the LIME top-5 features that are in the global top K (others count 0)
               / sum of global importance of the global top K, K in (20, 30)
  n_in_K     = how many of the LIME top-5 are in the global top K (0-5)
Rates are per patient x task (5,000) and, for Flags 1-2, per patient (1,000). The 3,000 masked units of the
narrative experiments are not used: the flags look at all five tasks of a patient at once.
Output: DNR/20261109_rebuild8169/xai/flag_rates.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os, pickle
import numpy as np, pandas as pd

BASE = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
OUT = os.path.join(BASE, 'xai')
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
ACUTE = ['Vasopressor', 'InvasiveVent', 'dialysis']
HIGH = 0.65
FLAG3_CUT = {'DNR': 0.0121, 'dod_30day': 0.0070, 'Vasopressor': 0.0298, 'InvasiveVent': 0.0593, 'dialysis': 0.0418}
FLAG4_CUT = {'DNR': 0.9882, 'dod_30day': 0.9917, 'Vasopressor': 0.9817, 'InvasiveVent': 0.9744, 'dialysis': 0.9905}

sd = pickle.load(open(os.path.join(BASE, 'shap_dict.pkl'), 'rb'))
names = list(sd['DNR']['feature_important_dict'].keys())
lime = pd.read_json(os.path.join(OUT, 'lime_runs.jsonl'), lines=True)
lime = lime[lime.group == 'main1000'].reset_index(drop=True)
own = np.load(os.path.join(OUT, 'shap_local_single.npz'))
pos = {int(s): i for i, s in enumerate(own['stay_ids'])}


def entropy10(w):
    m = np.sort(np.abs(w))[::-1][:10]
    p = m / m.sum(); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(10))


rows = []
for _, r in lime.iterrows():
    w = np.array(r.weights); top5 = np.argsort(-np.abs(w))[:5]
    imp = np.array([sd[r.task]['feature_important_dict'][n] for n in names])
    rank = np.argsort(-imp)
    sv = own[r.task][pos[int(r.stay_id)]]
    d = {'stay_id': int(r.stay_id), 'task': r.task, 'p': float(r.probability),
         'agree_own': float(np.abs(sv[top5]).sum() / np.abs(sv).sum()), 'entropy': entropy10(w)}
    for K in (20, 30):
        topK = set(rank[:K].tolist())
        d[f'cov{K}'] = float(sum(imp[i] for i in top5 if i in topK) / imp[rank[:K]].sum())
        d[f'n_in{K}'] = int(sum(i in topK for i in top5))
    rows.append(d)
df = pd.DataFrame(rows)
df['high'] = df.p >= HIGH
df['flag3_current'] = df.agree_own < df.task.map(FLAG3_CUT)
df['flag4'] = df.high & (df.entropy >= df.task.map(FLAG4_CUT))

P = df.pivot(index='stay_id', columns='task', values='p')
acute_low = (P[ACUTE] < HIGH).all(axis=1)
f1 = acute_low & (P['dod_30day'] >= HIGH); f2 = acute_low & (P['DNR'] >= HIGH)


def rate(k, n):
    return {'k': int(k), 'n': int(n), 'pct': round(100 * k / n, 2)}


res = {'n_patients': int(len(P)), 'n_patient_task': int(len(df)),
       'acute_all_low': rate(acute_low.sum(), len(P)),
       'flag1': rate(f1.sum(), len(P)), 'flag2': rate(f2.sum(), len(P)), 'flag1_or_2': rate((f1 | f2).sum(), len(P)),
       'high_risk_by_task': {t: rate(df[df.task == t].high.sum(), 1000) for t in TASKS},
       'flag3_current': {t: rate(df[df.task == t].flag3_current.sum(), 1000) for t in TASKS},
       'flag4': {t: rate(df[df.task == t].flag4.sum(), 1000) for t in TASKS},
       'patients_any_flag_current': None, 'flag3_candidates': {}}
per_pat = df.groupby('stay_id')[['flag3_current', 'flag4']].any()
res['patients_any_flag_current'] = rate((per_pat.any(axis=1) | f1.reindex(per_pat.index) | f2.reindex(per_pat.index)).sum(), len(P))
res['flag3_current']['all'] = rate(df.flag3_current.sum(), len(df))
res['flag4']['all'] = rate(df.flag4.sum(), len(df))
for K in (20, 30):
    c = {}
    for t in TASKS:
        s = df[df.task == t]
        cut = float(np.percentile(s[f'cov{K}'], 5))
        c[t] = {'coverage_median': round(float(s[f'cov{K}'].median()), 4),
                'coverage_iqr': [round(float(s[f'cov{K}'].quantile(q)), 4) for q in (.25, .75)],
                'n_in_dist': {str(k): int((s[f'n_in{K}'] == k).sum()) for k in range(6)},
                'cut_lowest_5pct': round(cut, 4),
                'flag_lowest_5pct': rate((s[f'cov{K}'] < round(cut, 4)).sum(), len(s)),
                'flag_none_in_topK': rate((s[f'n_in{K}'] == 0).sum(), len(s)),
                'flag_none_in_topK_high_risk': rate(((s[f'n_in{K}'] == 0) & s.high).sum(), len(s)),
                'high_risk_n': int(s.high.sum()),
                'overlap_with_current_flag3': int(((s[f'cov{K}'] < round(cut, 4)) & s.flag3_current).sum()),
                'spearman_with_own_agreement': round(float(s[f'cov{K}'].corr(s.agree_own, method='spearman')), 3)}
    res['flag3_candidates'][str(K)] = c
df.to_csv(os.path.join(OUT, 'flag_rates_units.csv'), index=False)
json.dump(res, open(os.path.join(OUT, 'flag_rates.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
