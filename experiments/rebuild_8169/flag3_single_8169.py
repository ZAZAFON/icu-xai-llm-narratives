# -*- coding: utf-8 -*-
"""Flag 3 cutoffs recomputed the way the website computes them (2026-11-10). No API calls.
flag3_stability_8169.py showed that the patient's own SHAP differs between batch computation (shap_local.npz,
100 patients per call) and the website upload (xai_multitask.py -> local_shap, one patient per call, seed 2026),
so patients near the cutoff could flip. Here every 1,000-cohort patient x task is recomputed one patient at a time
with exactly the upload settings (local_shap(model, task, X3[i:i+1]) -> lime_aligned), so the offline agreement
equals what the website stores. Cutoff = lowest 5% per task (same rule as before).
Outputs: xai/shap_local_single.npz, xai/flag3_single.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xai_8169 as x
lime = pd.read_json(os.path.join(x.OUT, 'lime_runs.jsonl'), lines=True); lime = lime[lime.group == 'main1000']
_, X3, meta = x.load_windows()
sids = np.array([m['stay_id'] for m in meta]); pos = {int(s): i for i, s in enumerate(sids)}
OLD = json.load(open(os.path.join(x.OUT, 'flag3.json')))
out_npz = os.path.join(x.OUT, 'shap_local_single.npz')
single, res = {}, {}
for t in x.TASKS:
    model = x.load_model(t); vs = x.varying_static(t)
    sub = lime[lime.task == t]
    S = np.full((len(sids), 523), np.nan, np.float32)
    agree = []
    for k, (_, r) in enumerate(sub.iterrows()):
        i = pos[r.stay_id]
        sv = x.lime_aligned(x.local_shap(model, t, X3[i:i + 1]), vs)[0]; S[i] = sv
        w = np.array(r.weights); top5 = np.argsort(-np.abs(w))[:5]
        agree.append(float(np.abs(sv[top5]).sum() / np.abs(sv).sum()))
        if k % 200 == 0: print(t, k, flush=True)
    single[t] = S
    a = np.array(agree); cut = float(np.percentile(a, 5))
    res[t] = {'n': len(a), 'agreement_median': round(float(np.median(a)), 4),
              'cut_lowest_5pct': round(cut, 4), 'old_cut_batch': OLD[t]['cut_lowest_5pct'],
              'n_flag_new': int((a < round(cut, 4)).sum())}
    print(t, res[t], flush=True)
np.savez(out_npz, **single, stay_ids=sids)
json.dump(res, open(os.path.join(x.OUT, 'flag3_single.json'), 'w'), indent=1)
