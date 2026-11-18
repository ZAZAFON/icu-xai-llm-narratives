# -*- coding: utf-8 -*-
"""95% confidence intervals for the test-set performance of the five selected models (paper Table 1), 2026-11-11.
User request (1028 meeting): all metrics get a 95% CI. Point estimates must equal training_results.csv (checked below).
CI: percentile bootstrap, 5,000 resamples, seed 2026, resampling PATIENTS (stay_id) with all their windows, because one
patient contributes several 3-day windows to a test set (windows of the same patient are not independent).
Output: DNR/20261109_rebuild8169/xai/model_ci.json (aggregate numbers only)."""
import json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xai_8169 import load_model, scaled, stay_ids, unflatten, BASE, SAMPLE, TASKS

B, SEED = 5000, 2026
tr = pd.read_csv(os.path.join(BASE, 'training_results.csv'))
res = {}
for task in TASKS:
    X = scaled(task, 'test')
    if X.ndim == 2:
        X = unflatten(X)
    y = np.load(os.path.join(SAMPLE, f'test_Y_{task}.npy'), allow_pickle=True).astype(float).ravel()
    sid = stay_ids(task, 'test')
    m = load_model(task)
    with torch.no_grad():
        p = m(torch.from_numpy(np.asarray(X, np.float32))).cpu().numpy().ravel()
    point = {'auroc': roc_auc_score(y, p), 'auprc': average_precision_score(y, p), 'brier': brier_score_loss(y, p)}
    ref = tr[(tr.task == task) & (tr.saved_as == f'{task}_1')].iloc[0]
    assert abs(point['auroc'] - ref.test_auroc) < 1e-4, (task, point['auroc'], ref.test_auroc)
    pats = np.unique(sid); groups = {s: np.where(sid == s)[0] for s in pats}
    rng = np.random.default_rng(SEED); boot = {k: [] for k in point}
    for _ in range(B):
        idx = np.concatenate([groups[s] for s in rng.choice(pats, len(pats), replace=True)])
        yy, pp = y[idx], p[idx]
        if yy.min() == yy.max():
            continue
        boot['auroc'].append(roc_auc_score(yy, pp)); boot['auprc'].append(average_precision_score(yy, pp))
        boot['brier'].append(brier_score_loss(yy, pp))
    res[task] = {'n_windows': int(len(y)), 'n_patients': int(len(pats)), 'pos_rate': float(y.mean())}
    for k, v in point.items():
        res[task][k] = {'point': float(v), 'ci': [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))],
                        'boot_sd': float(np.std(boot[k], ddof=1))}
    print(task, {k: (round(res[task][k]['point'], 3), [round(c, 3) for c in res[task][k]['ci']]) for k in point}, flush=True)
json.dump(res, open(os.path.join(BASE, 'xai', 'model_ci.json'), 'w'), indent=1)
