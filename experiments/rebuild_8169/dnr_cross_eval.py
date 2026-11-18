# -*- coding: utf-8 -*-
"""Cross-evaluation of the two DNR designs (2026-11-10): how well does each _1 model predict the FIRST DNR
(variant B windows: inputs before the first DNR day) on patients that neither model saw in training/validation?
Output: variant_B_dnr_predict/cross_eval.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'retrain_check'))
import retrain_check as rc
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
B = os.path.join(BASE, 'variant_B_dnr_predict')
SA = os.path.join(BASE, 'data', 'sample')
ld = lambda p: np.load(p, allow_pickle=True)

seen = set()
for sp in ('train', 'validation'):
    seen |= set(ld(os.path.join(SA, f'{sp}_stay_ids_DNR.npy')).tolist()) | set(ld(os.path.join(B, 'data', f'{sp}_stay_ids_DNR.npy')).tolist())
X = ld(os.path.join(B, 'data', 'test_scalar_X_DNR.npy')).astype(np.float32)
Y = ld(os.path.join(B, 'data', 'test_Y_DNR.npy'))
S = ld(os.path.join(B, 'data', 'test_stay_ids_DNR.npy'))
keep = np.array([s not in seen for s in S])
X, Y = X[keep], Y[keep]
out = {'test_windows': int(len(Y)), 'positives': int(Y.sum()), 'stays': int(len(set(S[keep])))}
for name, path in (('A_senior_design', os.path.join(BASE, 'model_parm', 'STL', 'DNR', 'DNR_1')),
                   ('B_true_prediction', os.path.join(B, 'model_parm', 'STL', 'DNR', 'DNR_1'))):
    m = rc.RNN_MTL(X.shape[2], ['DNR']).to(rc.device)
    m.load_state_dict(torch.load(path, map_location=rc.device))
    p = rc.predict(m, X)
    out[name] = {'auroc': roc_auc_score(Y, p), 'auprc': average_precision_score(Y, p),
                 'mean_prob_pos': float(p[Y == 1].mean()), 'mean_prob_neg': float(p[Y == 0].mean())}
json.dump(out, open(os.path.join(B, 'cross_eval.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
