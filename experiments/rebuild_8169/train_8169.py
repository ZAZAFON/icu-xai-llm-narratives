# -*- coding: utf-8 -*-
"""Train the 5 STL models on the rebuilt 8,169-stay data (2026-11-09).

Data  : DNR/20261109_rebuild8169/data/sample (from run_senior_notebooks.py 1-6 --fix-remove-sample:
        senior's [1]-[6] unchanged except the remove_sample fix, random.seed(42), and all split stay ids saved;
        [6] refits the MinMaxScaler on the new data).
Model : [7]model.ipynb STL setup as re-implemented in retrain_check.train_runs (10 runs per task,
        _1 = best val AUROC; same as DNR/20251024_fix).
Output: DNR/20261109_rebuild8169/model_parm/STL/{folder}/{task}_{1..10}, training_results.csv, run_metadata.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, sys
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'retrain_check'))
sys.path.insert(0, os.path.dirname(HERE))
import retrain_check as rc
from run_metadata import RunLog

DST = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
SAMPLE = os.path.join(DST, 'data', 'sample')
STD = os.path.join(SAMPLE, 'standard_data')
STL = os.path.join(DST, 'model_parm', 'STL')


def load(t):
    d = {}
    for sp in ('train', 'validation', 'test'):
        d[sp] = (np.load(os.path.join(STD, f'{sp}_scalar_X_{t}.npy'), allow_pickle=True).astype(np.float32),
                 np.load(os.path.join(SAMPLE, f'{sp}_Y_{t}.npy'), allow_pickle=True).astype(np.float64),
                 np.load(os.path.join(SAMPLE, f'{sp}_stay_ids_{t}.npy'), allow_pickle=True))
    return d


def main():
    ident = lambda X: X.astype(np.float32)  # inputs already scaled by [6]
    rows = []
    for t in rc.TASKS:
        d = load(t)
        print(t, {sp: (len(d[sp][1]), int(d[sp][1].sum())) for sp in d}, flush=True)
        folder = os.path.join(STL, rc.STL_FOLDER.get(t, t))
        os.makedirs(folder, exist_ok=True)
        models = rc.train_runs(t, d, ident)
        best = max(range(len(models)), key=lambda i: models[i][1])
        order = [best] + [i for i in range(len(models)) if i != best]
        Xte, Yte = d['test'][0], d['test'][1]
        for slot, i in enumerate(order, start=1):
            m, vauc, ep = models[i]
            torch.save(m.state_dict(), os.path.join(folder, f'{t}_{slot}'))
            rows.append({'task': t, 'saved_as': f'{t}_{slot}', 'train_run': i + 1, 'val_auroc': vauc, 'epochs': ep,
                         **{f'test_{k}': v for k, v in rc.scores(Yte, rc.predict(m, Xte)).items()}})
        pd.DataFrame(rows).to_csv(os.path.join(DST, 'training_results.csv'), index=False)
    df = pd.DataFrame(rows)
    print(df.groupby('task')[['val_auroc', 'test_auroc', 'test_auprc']].agg(['mean', 'std']).round(3).to_string())
    print(df[df.saved_as.str.endswith('_1')][['task', 'train_run', 'val_auroc', 'test_auroc', 'test_auprc']].to_string())


if __name__ == '__main__':
    with RunLog(os.path.join(DST, 'run_metadata.json'), experiment='rebuild_8169: 5 STL models x 10 runs on rebuilt data',
                scripts=[__file__, rc.__file__, os.path.join(HERE, 'run_senior_notebooks.py'), os.path.join(HERE, 'make_input.py'),
                         os.path.join(HERE, 'build_full.py'), os.path.join(os.path.dirname(HERE), 'run_metadata.py')],
                datasets={'scaler': os.path.join(DST, 'data', 'scaler_model.joblib'),
                          'full_step2': os.path.join(DST, 'full_step2.csv'),
                          'feature_names': os.path.join(SAMPLE, 'full_feature_name.csv')},
                hyperparameters={**rc.HP, 'scaler': 'MinMaxScaler refit by [6] on the rebuilt data (12 tasks, all splits)',
                                 'split_rng_seed': 'random.seed(42) at start of [5]'},
                parameters={'tasks': rc.TASKS, 'device': str(rc.device), 'output_dir': DST,
                            'cohort': '8,169 stays (first hosp + first ICU, age>=18, 6 units, >=4 daily rows)',
                            'dnr_rule': '1 from first chartevents DNR record under this stay_id'}):
        main()
