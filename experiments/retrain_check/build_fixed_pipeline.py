# -*- coding: utf-8 -*-
"""Builds the bug-fixed data and models (2026-10-24).

Only change from the senior's pipeline: remove_sample uses `task_name in ('DNR', 'dialysis')`
(DNR/dialysis keep 1 negative per patient, other tasks keep 2). Everything else is unchanged:
[5] windows/labels/first-day columns, sequential 80/10/10 split, the existing scaler
(DNR/20250507/data/scaler_model.joblib), and the [7] STL training setup (10 runs per task).

Output (same layout as DNR/20250507, so the XAI scripts can be pointed at it):
  DNR/20251024_fix/data/scaler_model.joblib                 (copy of the original scaler)
  DNR/20251024_fix/data/sample/{train,validation,test}_{X,Y}_{task}.npy
  DNR/20251024_fix/data/sample/{train,validation,test}_stay_ids_{task}.npy
  DNR/20251024_fix/data/sample/full_feature_name.csv        (copy)
  DNR/20251024_fix/data/sample/standard_data/{split}_scalar_X_{task}.npy
  DNR/20251024_fix/model_parm/STL/{folder}/{task}_{1..10}   (_1 = best val AUROC of the 10 runs;
                                                             folder dod_30d for dod_30day, as before)
  DNR/20251024_fix/training_results.csv                      (val/test scores per run)
  DNR/20251024_fix/run_metadata.json                         (versions, time, data, hyper-parameters)
Nothing under DNR/20250507 is written.
"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, shutil, json
import numpy as np, pandas as pd, joblib, torch
import retrain_check as rc
from run_metadata import RunLog

SRC = rc.BASE
DST = _os.path.join(_ROOT, r'DNR\20251024_fix')
SAMPLE = os.path.join(DST, 'data', 'sample')
STD = os.path.join(SAMPLE, 'standard_data')
STL = os.path.join(DST, 'model_parm', 'STL')
for d in (STD, STL):
    os.makedirs(d, exist_ok=True)


def main():
    shutil.copy(os.path.join(SRC, 'data', 'scaler_model.joblib'), os.path.join(DST, 'data', 'scaler_model.joblib'))
    shutil.copy(os.path.join(SRC, 'data', 'sample', 'full_feature_name.csv'), os.path.join(SAMPLE, 'full_feature_name.csv'))
    scaler = joblib.load(os.path.join(DST, 'data', 'scaler_model.joblib'))

    def scale(X):
        n, s, f = X.shape
        return scaler.transform(X.reshape(-1, f)).reshape(n, s, f).astype(np.float32)

    per_patient = rc.build_samples()
    data = rc.make_split(per_patient, 'fix')

    rows, out_of_range = [], {}
    for t in rc.TASKS:
        for split in ('train', 'validation', 'test'):
            X, Y, S = data[t][split]
            np.save(os.path.join(SAMPLE, f'{split}_X_{t}.npy'), X)
            np.save(os.path.join(SAMPLE, f'{split}_Y_{t}.npy'), Y)
            np.save(os.path.join(SAMPLE, f'{split}_stay_ids_{t}.npy'), S)
            Xs = scale(X)
            np.save(os.path.join(STD, f'{split}_scalar_X_{t}.npy'), Xs)
            out_of_range[f'{t}_{split}'] = float(((Xs < -1e-6) | (Xs > 1 + 1e-6)).mean())
        print(t, {sp: len(data[t][sp][1]) for sp in data[t]}, flush=True)

        folder = os.path.join(STL, rc.STL_FOLDER.get(t, t))
        os.makedirs(folder, exist_ok=True)
        Xte, Yte = scale(data[t]['test'][0]), data[t]['test'][1]
        models = rc.train_runs(t, data[t], scale)
        best = max(range(len(models)), key=lambda i: models[i][1])
        # run order: best model saved as _1 (what the XAI scripts load), the others as _2.._10
        order = [best] + [i for i in range(len(models)) if i != best]
        for slot, i in enumerate(order, start=1):
            m, vauc, ep = models[i]
            torch.save(m.state_dict(), os.path.join(folder, f'{t}_{slot}'))
            rows.append({'task': t, 'saved_as': f'{t}_{slot}', 'train_run': i + 1, 'val_auroc': vauc,
                         'epochs': ep, **{f'test_{k}': v for k, v in rc.scores(Yte, rc.predict(m, Xte)).items()}})
        pd.DataFrame(rows).to_csv(os.path.join(DST, 'training_results.csv'), index=False)

    json.dump(out_of_range, open(os.path.join(DST, 'scaled_out_of_range_share.json'), 'w'), indent=1)
    df = pd.DataFrame(rows)
    print(df.groupby('task')[['val_auroc', 'test_auroc', 'test_auprc']].agg(['mean', 'std']).round(3).to_string())
    print(df[df.saved_as.str.endswith('_1')][['task', 'train_run', 'val_auroc', 'test_auroc']].to_string())
    print('done')


if __name__ == '__main__':
    with RunLog(os.path.join(DST, 'run_metadata.json'), experiment='build_fixed_pipeline (fix variant data + 10 STL models per task)',
                scripts=[__file__, rc.__file__, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'run_metadata.py')],
                datasets=rc.DATASETS, hyperparameters=rc.HP,
                parameters={'tasks': rc.TASKS, 'variant': 'fix', 'device': str(rc.device), 'output_dir': DST,
                            'saved_model_order': '_1 = best val AUROC of the runs, then the others in run order'}):
        main()
