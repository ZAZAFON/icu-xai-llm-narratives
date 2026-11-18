# -*- coding: utf-8 -*-
"""Global SHAP for the fixed pipeline (2026-11-04), same method as the senior's [8]SHAP.ipynb.

Decision 2026-11-04: the website switches to the fixed model (DNR/20251024_fix); the XAI method
itself is not changed. So this copies get_model_shap() / calculate_feature_important() from
[8]SHAP.ipynb (cells 12 and 21) and only swaps model + data:
  - shap.GradientExplainer(model, background), nsamples=1, use_mini_sample=True (max 1,000 rows)
  - background = first 1,000 rows of the standardized train set; for DNR after upsampling_auto
    (label-0 rows first, then label-1 rows x10), as read_data(use_upsample=True) did
  - explained rows = first 1,000 rows of the standardized test set
  - shap_data = the ORIGINAL (unscaled) test values, static columns = day-3 value / 3 (as the notebook)
Output: DNR/20251024_fix/shap_dict.pkl (DNR/20250507 is not touched)."""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, pickle, sys
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'ablation_hallucination_guardrails'))
from run_metadata import RunLog
from common import RNN_MTL, INPUT_DIM, device

FIX = _os.path.join(_ROOT, r'DNR\20251024_fix')
SAMPLE = os.path.join(FIX, 'data', 'sample')
SCALED = os.path.join(SAMPLE, 'standard_data')
OUT_PKL = os.path.join(FIX, 'shap_dict.pkl')
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
N_TEMPORAL, N_STATIC, SEQ_DAY = 126, 145, 3
MAX_SAMPLE = 1000
N_SAMPLE = 1  # nsamples passed to GradientExplainer.shap_values, as in the notebook
SEED = 2026


def upsampling_auto(X, Y, up_ratio=10):
    zero_idx = np.where(Y == 0)[0]
    one_idx = np.where(Y == 1)[0]
    return np.vstack((X[zero_idx], np.tile(X[one_idx], (up_ratio, 1, 1))))


def full_feature_names(feature_name_list):
    names = []
    for i, name in enumerate(feature_name_list):
        if i >= N_TEMPORAL:
            names.append(name)
        else:
            names += [f'{name}_D{d + 1}' for d in range(SEQ_DAY)]
    return names


def flatten(values, original):
    """Notebook layout: temporal feature j -> 3 day columns; static -> one column (day 3)."""
    n = len(values)
    v = np.zeros((n, SEQ_DAY * N_TEMPORAL + N_STATIC)); d = np.zeros_like(v)
    c = 0
    for j in range(N_TEMPORAL + N_STATIC):
        if j >= N_TEMPORAL:
            # notebook loops k over the 3 days and keeps the last write (day 3); data / seq_day
            v[:, c] = values[:, 2, j]; d[:, c] = original[:, 2, j] / SEQ_DAY; c += 1
        else:
            for k in range(SEQ_DAY):
                v[:, c] = values[:, k, j]; d[:, c] = original[:, k, j]; c += 1
    return v, d


def main():
    import shap
    # the notebook ran on CPU; cuDNN refuses RNN backward in eval mode, so use the plain CUDA kernels (same math)
    torch.backends.cudnn.enabled = False
    feature_name_list = pd.read_csv(os.path.join(SAMPLE, 'full_feature_name.csv')).columns.to_list()
    assert len(feature_name_list) == INPUT_DIM
    names = full_feature_names(feature_name_list)
    assert not os.path.exists(OUT_PKL), f'{OUT_PKL} exists; move it first'
    with RunLog(os.path.join(HERE, 'out', 'run_metadata_shap_fix.json'), experiment='shap_fix',
                scripts=[__file__], datasets={'fix_pipeline': FIX},
                hyperparameters={'explainer': 'shap.GradientExplainer', 'nsamples': N_SAMPLE,
                                 'max_sample': MAX_SAMPLE, 'background': 'first 1,000 train rows (DNR upsampled x10)',
                                 'torch_seed': SEED},
                parameters={'model': 'fix STL {task}_1', 'source': '[8]SHAP.ipynb cells 12, 21'}) as run:
        shap_dict = {}
        for task in TASKS:
            torch.manual_seed(SEED); np.random.seed(SEED)
            folder = 'dod_30d' if task == 'dod_30day' else task
            model = RNN_MTL(INPUT_DIM, [task]).to(device)
            model.load_state_dict(torch.load(os.path.join(FIX, 'model_parm', 'STL', folder, f'{task}_1'), map_location='cpu'))
            model.eval()
            Xtr = np.load(os.path.join(SCALED, f'train_scalar_X_{task}.npy'), allow_pickle=True).astype(np.float32)
            if task == 'DNR':
                Xtr = upsampling_auto(Xtr, np.load(os.path.join(SAMPLE, 'train_Y_DNR.npy')).ravel())
            Xte = np.load(os.path.join(SCALED, f'test_scalar_X_{task}.npy'), allow_pickle=True).astype(np.float32)[:MAX_SAMPLE]
            Xorig = np.load(os.path.join(SAMPLE, f'test_X_{task}.npy'), allow_pickle=True).astype(np.float32)[:MAX_SAMPLE]
            bg = torch.from_numpy(Xtr[:MAX_SAMPLE]).float().to(device)
            explainer = shap.GradientExplainer(model, bg)
            sv = np.array(explainer.shap_values(torch.from_numpy(Xte).float().to(device), nsamples=N_SAMPLE))
            sv = sv.reshape(len(Xte), SEQ_DAY, INPUT_DIM)
            v, d = flatten(sv, Xorig)
            imp = np.abs(v).sum(axis=0)
            shap_dict[task] = {'feature_important': [names[i] for i in np.argsort(imp)[::-1]],
                               'shap_value': v, 'shap_data': d, 'feature_name_list': feature_name_list,
                               'feature_important_dict': dict(zip(names, imp))}
            top = [names[i] for i in np.argsort(imp)[::-1][:5]]
            print(task, v.shape, 'top5:', top, flush=True)
            run.results[task] = {'n_explained': len(Xte), 'top5': top}
        with open(OUT_PKL, 'wb') as f:
            pickle.dump(shap_dict, f)
        run.results['out'] = OUT_PKL


if __name__ == '__main__':
    main()
