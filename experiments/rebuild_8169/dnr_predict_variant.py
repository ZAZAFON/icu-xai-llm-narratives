# -*- coding: utf-8 -*-
"""DNR task, variant B "true prediction" (2026-11-09; compare with variant A = senior's [5] design, train_8169.py).

Variant A ([5]): label of day t = DNR on day t-2..t (rolling 3), inputs = days t-3..t-1, every labelled window used;
  ~90% of DNR-positive windows already contain post-DNR days in their input.
Variant B (this script): only windows whose input ends BEFORE the first DNR day f of the stay are used:
  label = 1 if the label day t == f (DNR first appears the next day), 0 if t < f; windows with t > f are dropped.
  Stays without DNR: all windows, label 0. Then the same remove_sample (DNR: all positives + 1 negative before the
  first positive, seed 42), sequential 80/10/10 split, the rebuild's MinMaxScaler ([6]), and [7] STL training (10 runs).
Everything else (preprocessing, features, scaler, other 4 tasks) is shared with variant A.

Input : DNR/20261109_rebuild8169/full_step2.csv, data/scaler_model.joblib, data/sample/full_feature_name.csv
Output: DNR/20261109_rebuild8169/variant_B_dnr_predict/{data/*.npy, model_parm/STL/DNR/DNR_{1..10}, training_results.csv,
        run_metadata.json, summary.json}"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, sys, json, random
import numpy as np, pandas as pd, joblib, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'retrain_check'))
sys.path.insert(0, os.path.dirname(HERE))
import retrain_check as rc
from run_metadata import RunLog

BASE = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
OUT = os.path.join(BASE, 'variant_B_dnr_predict')
DATA = os.path.join(OUT, 'data')
STL = os.path.join(OUT, 'model_parm', 'STL', 'DNR')
W = 3


def windows():
    df = pd.read_csv(os.path.join(BASE, 'full_step2.csv'))
    ref = pd.read_csv(os.path.join(BASE, 'data', 'sample', 'full_feature_name.csv'), nrows=0).columns.tolist()
    per, cols, info = [], None, {'dnr_stays': 0, 'dnr_stays_first_dnr_in_first_3_days': 0}
    for sid in df['stay_id'].unique():
        P = df[df['stay_id'] == sid].reset_index(drop=True)
        dnr_old = P['DNR_old'].values
        f = int(np.argmax(dnr_old >= 1)) if (dnr_old >= 1).any() else None
        if f is not None:
            info['dnr_stays'] += 1
            info['dnr_stays_first_dnr_in_first_3_days'] += int(f < W)
        P = rc.add_first_day_columns(rc.correction_DNR(P))
        mask = ~P.columns.isin(rc.EXCLUDED)
        if cols is None:
            cols = list(P.columns[mask])
        vals = P.loc[:, mask].values.astype(np.float64)
        xs, ys = [], []
        for t in range(W, len(P)):
            if f is not None and t > f:
                break
            xs.append(vals[t - W:t]); ys.append(int(f is not None and t == f))
        per.append((int(sid), xs, ys))
    assert cols == ref, 'feature columns differ from variant A'
    return per, info


def main():
    os.makedirs(DATA, exist_ok=True); os.makedirs(STL, exist_ok=True)
    per, info = windows()
    rng = random.Random(42)
    X, Y, S = [], [], []
    for sid, xs, ys in per:
        xs, ys = rc.remove_sample(xs, ys, 'DNR', 'fix', rng)
        X += xs; Y += ys; S += [sid] * len(ys)
    X, Y, S = np.array(X), np.array(Y, dtype=np.float64), np.array(S)
    n = len(Y); a, b = int(n * 0.8), int(n * 0.9)
    scaler = joblib.load(os.path.join(BASE, 'data', 'scaler_model.joblib'))
    scale = lambda Z: scaler.transform(Z.reshape(-1, Z.shape[2])).reshape(Z.shape).astype(np.float32)
    d = {}
    for sp, sl in (('train', slice(None, a)), ('validation', slice(a, b)), ('test', slice(b, None))):
        d[sp] = (scale(X[sl]), Y[sl], S[sl])
        np.save(os.path.join(DATA, f'{sp}_X_DNR.npy'), X[sl]); np.save(os.path.join(DATA, f'{sp}_scalar_X_DNR.npy'), d[sp][0])
        np.save(os.path.join(DATA, f'{sp}_Y_DNR.npy'), Y[sl]); np.save(os.path.join(DATA, f'{sp}_stay_ids_DNR.npy'), S[sl])
    info.update({sp: {'n': int(len(d[sp][1])), 'pos': int(d[sp][1].sum()), 'stays': int(len(set(d[sp][2])))} for sp in d})
    print(json.dumps(info), flush=True)
    models = rc.train_runs('DNR', d, lambda Z: Z)
    best = max(range(len(models)), key=lambda i: models[i][1])
    rows = []
    for slot, i in enumerate([best] + [i for i in range(len(models)) if i != best], start=1):
        m, vauc, ep = models[i]
        torch.save(m.state_dict(), os.path.join(STL, f'DNR_{slot}'))
        rows.append({'task': 'DNR', 'saved_as': f'DNR_{slot}', 'train_run': i + 1, 'val_auroc': vauc, 'epochs': ep,
                     **{f'test_{k}': v for k, v in rc.scores(d['test'][1], rc.predict(m, d['test'][0])).items()}})
    r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT, 'training_results.csv'), index=False)
    info['best'] = rows[0]
    info['mean_test_auroc'] = float(r.test_auroc.mean()); info['sd_test_auroc'] = float(r.test_auroc.std())
    json.dump(info, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
    print(r[['saved_as', 'val_auroc', 'test_auroc', 'test_auprc', 'test_recall', 'test_precision']].round(3).to_string())


if __name__ == '__main__':
    with RunLog(os.path.join(OUT, 'run_metadata.json'), experiment='rebuild_8169 DNR variant B (true prediction: windows before first DNR)',
                scripts=[__file__, rc.__file__, os.path.join(os.path.dirname(HERE), 'run_metadata.py')],
                datasets={'full_step2': os.path.join(BASE, 'full_step2.csv'), 'scaler': os.path.join(BASE, 'data', 'scaler_model.joblib')},
                hyperparameters={**rc.HP, 'scaler': 'rebuild [6] MinMaxScaler (shared with variant A)', 'remove_sample_seed': 42},
                parameters={'label': '1 if label day == first DNR day; windows after the first DNR day dropped'}):
        main()
