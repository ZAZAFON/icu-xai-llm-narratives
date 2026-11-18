# -*- coding: utf-8 -*-
"""Flag 3 stability check (2026-11-10, after redeploy). No API calls.
The website computes the patient's own SHAP one patient at a time (xai_multitask.py -> local_shap, seed 2026), while
the Flag 3 cutoffs (flag3_8169.py) used shap_local.npz, computed in batches of 100. GradientExplainer draws random
background rows and interpolation points, so the same patient gets different SHAP values in the two settings.
Here: for 40 random 1,000-cohort patients per task, compare the agreement score (LIME top-5 share of own |SHAP|)
batch vs single (seed 2026) vs single (seed 7), and count how often the Flag 3 decision changes.
Output: DNR/20261109_rebuild8169/xai/flag3_stability.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xai_8169 as x
CUT = {'DNR': 0.0101, 'dod_30day': 0.0072, 'Vasopressor': 0.0245, 'InvasiveVent': 0.0638, 'dialysis': 0.0361}
lime = pd.read_json(os.path.join(x.OUT, 'lime_runs.jsonl'), lines=True); lime = lime[lime.group == 'main1000']
z = np.load(x.SHAP_LOCAL, allow_pickle=True); pos = {int(s): i for i, s in enumerate(z['stay_ids'])}
_, X3, meta = x.load_windows()
rng = np.random.default_rng(20261110)


def agree(sv, w):
    top5 = np.argsort(-np.abs(w))[:5]
    return float(np.abs(sv[top5]).sum() / np.abs(sv).sum())


res = {}
for t in x.TASKS:
    model = x.load_model(t); vs = x.varying_static(t)
    sub = lime[lime.task == t]
    rows = sub.iloc[rng.choice(len(sub), 40, replace=False)]
    a_b, a_s, a_s2 = [], [], []
    for _, r in rows.iterrows():
        w = np.array(r.weights); i = pos[r.stay_id]
        a_b.append(agree(z[t][i], w))
        a_s.append(agree(x.lime_aligned(x.local_shap(model, t, X3[i:i + 1]), vs)[0], w))
        a_s2.append(agree(x.lime_aligned(x.local_shap(model, t, X3[i:i + 1], seed=7), vs)[0], w))
    a_b, a_s, a_s2 = map(np.array, (a_b, a_s, a_s2))
    c = CUT[t]
    res[t] = {'n': 40, 'median_agreement_batch': round(float(np.median(a_b)), 4),
              'median_abs_diff_batch_vs_single': round(float(np.median(np.abs(a_b - a_s))), 4),
              'median_abs_diff_single_seed2026_vs_seed7': round(float(np.median(np.abs(a_s - a_s2))), 4),
              'spearman_batch_vs_single': round(float(pd.Series(a_b).corr(pd.Series(a_s), method='spearman')), 3),
              'flag_batch': int((a_b < c).sum()), 'flag_single': int((a_s < c).sum()),
              'flag_decision_changed_batch_vs_single': int(((a_b < c) != (a_s < c)).sum())}
    print(t, res[t], flush=True)
json.dump(res, open(os.path.join(x.OUT, 'flag3_stability.json'), 'w'), indent=1)
