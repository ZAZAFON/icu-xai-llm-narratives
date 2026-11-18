# -*- coding: utf-8 -*-
"""Retraining check for the remove_sample bug in [5]generate_sample.ipynb (2026-10-24).

Bug: `if task_name == 'DNR' or 'dialysis':` is always true, so every task keeps 1 negative
sample per patient (intended: DNR/dialysis keep 1, other tasks keep 2).

This script re-implements [5] (windows, correction_DNR, first-day columns, remove_sample,
sequential 80/10/10 split) for the 5 paper tasks in two variants:
  bug : original condition (always k=1)
  fix : task_name in ('DNR', 'dialysis') -> k=1, else k=2
Both variants are scaled with the existing scaler (DNR/20250507/data/scaler_model.joblib) and
trained with the [7]model.ipynb STL setup (same architecture, focal loss, AdamW, 10 runs,
local best by val AUROC, early stop on val loss, DNR x2 upsampling).

Each model is tested on (a) its own subsampled test set and (b) a "natural" test set: every
labelled window (no remove_sample) of patients that are in the test split of both variants and in no
train/validation split, i.e. the real prevalence.
The deployed models (model_parm/STL/{task}/{task}_1) are tested the same way for reference.

Nothing under DNR/20250507 is written. Outputs go to ./out/ (run metadata: out/run_metadata.json).
"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import sys, os, json, random, copy, itertools, time
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, pandas as pd, joblib, torch, torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_metadata import RunLog
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, f1_score,
                             precision_score, recall_score, brier_score_loss)

BASE = _os.path.join(_ROOT, r'DNR\20250507')
SAMPLE = os.path.join(BASE, 'data', 'sample')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
WINDOW = 3
STL_FOLDER = {'dod_30day': 'dod_30d'}
N_RUNS = int(os.environ.get('N_RUNS', 10))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# [7]model.ipynb STL settings (used by train_runs; also written to run_metadata.json)
HP = {'model': 'RNN_MTL single-task (2-layer Bi-LSTM 256, relu, FC 64, sigmoid)', 'lstm_hidden': 256,
      'lstm_layers': 2, 'fc_hidden': 64, 'dropout_train': 0.5, 'loss': 'focal', 'focal_alpha': 0.5,
      'focal_gamma': 1, 'optimizer': 'AdamW', 'lr': 1e-4, 'weight_decay': 0.001, 'batch_size': 128,
      'max_epochs': 50, 'early_stop': 'val focal loss', 'early_stop_patience': 5, 'model_selection': 'best val AUROC epoch',
      'DNR_positive_upsampling': 2, 'n_runs': N_RUNS, 'torch_seed': 'run index 0..n_runs-1',
      'window_days': WINDOW, 'split': 'sequential 80/10/10 by sample order', 'split_rng_seed': 42,
      'remove_sample_k': {'bug': 1, 'fix': {'DNR': 1, 'dialysis': 1, 'other': 2}},
      'scaler': 'MinMaxScaler from DNR/20250507/data/scaler_model.joblib', 'decision_threshold': 0.5}

# ── [5] sample generation ────────────────────────────────────────────
ALL_KEYS = ['dod', 'dod_3day', 'dod_7day', 'dod_30day', 'dod_60day', 'dod_90day', 'DNR', 'SBT',
            'Weaning_successful', 'dialysis', 'InvasiveVent', 'Vasopressor']
EXCLUDED = (ALL_KEYS + ['InvasiveVent', 'tracheostomy', 'NonInvasiveVent', 'SupplementalOxygen', 'HFNC']
            + ['date', 'use_vent', 'Weaning', 'sofa', 'Reintubation', 'stay_id', 'dnr', 'first_day_date']
            + ['first_day_stay_id', 'first_day_use_vent', 'first_day_dod', 'first_day_dod_3day',
               'first_day_dod_7day', 'first_day_dod_30day', 'first_day_dod_60day', 'first_day_dod_90day',
               'first_day_InvasiveVent', 'first_day_tracheostomy', 'first_day_NonInvasiveVent',
               'first_day_SupplementalOxygen', 'first_day_SBT'])


def correction_DNR(df_P):
    df_P['DNR'] = np.where(df_P['DNR_old'].rolling(window=3, min_periods=1).max() == 1, 1, 0)
    return df_P.drop(columns='DNR_old')


def add_first_day_columns(df_P, n=103):
    cols = [f'first_day_{df_P.columns[i]}' for i in range(n)]
    first = pd.DataFrame([df_P.iloc[0, :n].values] * len(df_P), columns=cols)
    return pd.concat([df_P, first], axis=1).reset_index(drop=True)


def patient_windows(df_P):
    """All labelled windows per task for one patient: {task: (list_X, list_y)}."""
    out = {t: ([], []) for t in TASKS}
    if len(df_P) <= WINDOW:
        return out, None
    feat_mask = ~df_P.columns.isin(EXCLUDED)
    cols = df_P.columns[feat_mask]
    vals = df_P.loc[:, feat_mask].values.astype(np.float64)
    for i in range(len(df_P) - WINDOW):
        x = vals[i:i + WINDOW]
        for t in TASKS:
            y = df_P[t].iloc[i + WINDOW]
            if y == 1 or y == 0:
                out[t][0].append(x)
                out[t][1].append(int(y))
    return out, list(cols)


def remove_sample(xs, ys, task, variant, rng):
    if len(xs) <= 2:
        return xs, ys
    pos = [i for i, y in enumerate(ys) if y == 1]
    first_pos = min(pos) if pos else float('inf')
    neg = [i for i, y in enumerate(ys) if y == 0 and i < first_pos]
    k = 1 if (variant == 'bug' or task in ('DNR', 'dialysis')) else 2
    sel = pos + rng.sample(neg, k=min(k, len(neg)))
    rng.shuffle(sel)
    return [xs[i] for i in sel], [ys[i] for i in sel]


def build_samples():
    cache = os.path.join(OUT, 'windows_cache.npz')
    df = pd.read_csv(os.path.join(BASE, 'full_step2.csv'))
    per_patient, feat_cols = [], None
    t0 = time.time()
    for sid in df['stay_id'].unique():
        P = df[df['stay_id'] == sid].reset_index(drop=True)
        P = add_first_day_columns(correction_DNR(P))
        w, cols = patient_windows(P)
        if cols is not None and feat_cols is None:
            feat_cols = cols
        per_patient.append((int(sid), w))
    print(f'windows built for {len(per_patient)} patients in {time.time() - t0:.0f}s')
    ref_cols = pd.read_csv(os.path.join(SAMPLE, 'full_feature_name.csv'), nrows=0).columns.tolist()
    assert feat_cols == ref_cols, 'feature columns differ from full_feature_name.csv'
    return per_patient


def make_split(per_patient, variant, seed=HP['split_rng_seed']):
    rng = random.Random(seed)
    data = {}
    for t in TASKS:
        X, Y, S = [], [], []
        for sid, w in per_patient:
            xs, ys = remove_sample(w[t][0], w[t][1], t, variant, rng)
            X += xs; Y += ys; S += [sid] * len(ys)
        X, Y, S = np.array(X), np.array(Y, dtype=np.float64), np.array(S)
        n = len(Y); a, b = int(n * 0.8), int(n * 0.9)
        data[t] = {'train': (X[:a], Y[:a], S[:a]), 'validation': (X[a:b], Y[a:b], S[a:b]),
                   'test': (X[b:], Y[b:], S[b:])}
    return data


def natural_test(per_patient, test_ids):
    X, Y = [], []
    for sid, w in per_patient:
        if sid in test_ids:
            X += w[TASK][0]; Y += w[TASK][1]
    return np.array(X), np.array(Y, dtype=np.float64)


# ── [7] model (STL) ──────────────────────────────────────────────────
class RNN_MTL(nn.Module):
    def __init__(self, input_dim, task_name_list, window_size=3):
        super().__init__()
        self.task_name_list = task_name_list
        self.bi_lstm = nn.LSTM(input_dim, HP['lstm_hidden'], num_layers=HP['lstm_layers'], batch_first=True, bidirectional=True)
        self.task_fc0 = nn.ModuleList([nn.Linear(HP['lstm_hidden'] * window_size * 2, HP['fc_hidden']) for _ in task_name_list])
        self.task_fc1 = nn.ModuleList([nn.Linear(HP['fc_hidden'], 1) for _ in task_name_list])

    def forward(self, x, use_dropout=False):
        h, _ = self.bi_lstm(x)
        h = torch.relu(h)
        if use_dropout:
            h = nn.functional.dropout(h, p=HP['dropout_train'], training=True)
        h = torch.flatten(h, start_dim=1)
        return torch.sigmoid(self.task_fc1[0](torch.relu(self.task_fc0[0](h))))


def focal(p, y, alpha=HP['focal_alpha'], gamma=HP['focal_gamma']):
    return torch.mean(-alpha * (1 - p) ** gamma * y * torch.log(p)
                      - (1 - alpha) * p ** gamma * (1 - y) * torch.log(1 - p))


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + bs]).float().to(device)).cpu().numpy().ravel()
           for i in range(0, len(X), bs)]
    return np.concatenate(out)


def scores(y, p):
    pred = (p > HP['decision_threshold']).astype(int)
    return {'n': int(len(y)), 'pos_rate': float(y.mean()), 'auroc': roc_auc_score(y, p),
            'auprc': average_precision_score(y, p), 'acc': accuracy_score(y, pred),
            'f1': f1_score(y, pred, zero_division=0), 'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred, zero_division=0), 'brier': brier_score_loss(y, p)}


def upsample(X, Y, r=2):
    z, o = np.where(Y == 0)[0], np.where(Y == 1)[0]
    return np.vstack([X[z], np.tile(X[o], (r, 1, 1))]), np.concatenate([Y[z], np.tile(Y[o], r)])


def train_runs(task, d, scale):
    Xtr, Ytr = scale(d['train'][0]), d['train'][1]
    Xva, Yva = scale(d['validation'][0]), d['validation'][1]
    if task == 'DNR':  # [7]: DNR upsampled x2 in train and validation
        r = HP['DNR_positive_upsampling']
        Xtr, Ytr = upsample(Xtr, Ytr, r); Xva, Yva = upsample(Xva, Yva, r)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr).float(), torch.from_numpy(Ytr).float()),
                        batch_size=HP['batch_size'], shuffle=True)
    Xva_t = torch.from_numpy(Xva).float()
    models = []
    for run in range(N_RUNS):
        torch.manual_seed(run)
        m = RNN_MTL(Xtr.shape[2], [task]).to(device)
        opt = AdamW(m.parameters(), lr=HP['lr'], weight_decay=HP['weight_decay'])
        best_auc, best_state, best_loss, patience = -1, None, 1e9, 0
        for epoch in range(HP['max_epochs']):
            m.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = focal(m(xb.to(device), True), yb.unsqueeze(1).to(device))
                loss.backward(); opt.step()
            pv = predict(m, Xva)
            auc = roc_auc_score(Yva, pv)
            vloss = float(focal(torch.from_numpy(pv).unsqueeze(1).clamp(1e-7, 1 - 1e-7),
                                torch.from_numpy(Yva).float().unsqueeze(1))) / len(Yva)
            if auc > best_auc:
                best_auc, best_state = auc, copy.deepcopy(m.state_dict())
            if vloss < best_loss:
                best_loss, patience = vloss, 0
            else:
                patience += 1
                if patience >= HP['early_stop_patience']:
                    break
        m.load_state_dict(best_state)
        models.append((m, best_auc, epoch + 1))
        print(f'  {task} run {run + 1}/{N_RUNS}: val AUROC {best_auc:.3f} ({epoch + 1} epochs)', flush=True)
    return models


def main():
    global TASK
    scaler = joblib.load(os.path.join(BASE, 'data', 'scaler_model.joblib'))

    def scale(X):
        n, s, f = X.shape
        return scaler.transform(X.reshape(-1, f)).reshape(n, s, f).astype(np.float32)

    per_patient = build_samples()
    splits = {v: make_split(per_patient, v) for v in ('bug', 'fix')}

    # Step 1: does the saved data match the bug or the fix variant?
    check = {}
    for t in TASKS:
        saved = {dt: len(np.load(os.path.join(SAMPLE, f'{dt}_Y_{t}.npy'))) for dt in ('train', 'validation', 'test')}
        saved_pos = int(np.load(os.path.join(SAMPLE, f'test_Y_{t}.npy')).sum())
        row = {'saved': saved, 'saved_test_pos': saved_pos}
        for v in ('bug', 'fix'):
            row[v] = {dt: len(splits[v][t][dt][1]) for dt in ('train', 'validation', 'test')}
            row[v + '_test_pos'] = int(splits[v][t]['test'][1].sum())
            row[v + '_matches_saved'] = row[v] == saved
        saved_ids = np.load(os.path.join(SAMPLE, f'test_stay_ids_{t}.npy'))
        row['bug_test_ids_match_saved'] = bool(np.array_equal(np.sort(saved_ids), np.sort(splits['bug'][t]['test'][2])))
        check[t] = row
        print(t, json.dumps(row))
    json.dump(check, open(os.path.join(OUT, 'step1_split_check.json'), 'w'), indent=1)

    # Step 2: train both variants, evaluate on own test + natural test
    res_path = os.path.join(OUT, 'step2_results.csv')
    results = pd.read_csv(res_path).to_dict('records') if os.path.exists(res_path) else []
    done = {r['task'] for r in results}
    for t in TASKS:
        TASK = t
        if t in done:
            print(f'{t}: already in step2_results.csv, skipped', flush=True)
            continue
        # natural-test patients: in the test split of both variants and in no train/validation split
        trv = set()
        for v in ('bug', 'fix'):
            trv |= set(splits[v][t]['train'][2].tolist()) | set(splits[v][t]['validation'][2].tolist())
        nat_ids = (set(splits['bug'][t]['test'][2].tolist()) & set(splits['fix'][t]['test'][2].tolist())) - trv
        nat_X, nat_Y = natural_test(per_patient, nat_ids)
        print(f'{t}: natural test = {len(nat_ids)} patients, {len(nat_Y)} windows, pos rate {nat_Y.mean():.3f}', flush=True)
        nat_Xs = scale(nat_X)
        own = {v: (scale(splits[v][t]['test'][0]), splits[v][t]['test'][1]) for v in ('bug', 'fix')}
        # deployed model for reference
        dep = RNN_MTL(nat_X.shape[2], [t]).to(device)
        dep.load_state_dict(torch.load(os.path.join(BASE, 'model_parm', 'STL', STL_FOLDER.get(t, t), f'{t}_1'), map_location=device))
        Xs_saved = np.load(os.path.join(SAMPLE, 'standard_data', f'test_scalar_X_{t}.npy')).astype(np.float32)
        Ys_saved = np.load(os.path.join(SAMPLE, f'test_Y_{t}.npy')).astype(np.float64)
        results.append({'task': t, 'variant': 'deployed', 'run': 1, 'test': 'saved_test', **scores(Ys_saved, predict(dep, Xs_saved))})
        results.append({'task': t, 'variant': 'deployed', 'run': 1, 'test': 'natural', **scores(nat_Y, predict(dep, nat_Xs))})
        for v in ('bug', 'fix'):
            print(f'== {t} / {v}', flush=True)
            for i, (m, vauc, ep) in enumerate(train_runs(t, splits[v][t], scale)):
                for name, (X, Y) in (('own_test', own[v]), ('natural', (nat_Xs, nat_Y))):
                    results.append({'task': t, 'variant': v, 'run': i + 1, 'test': name, 'val_auroc': vauc,
                                    'epochs': ep, **scores(Y, predict(m, X))})
        pd.DataFrame(results).to_csv(os.path.join(OUT, 'step2_results.csv'), index=False)

    df = pd.DataFrame(results)
    summ = df.groupby(['task', 'variant', 'test'])[['n', 'pos_rate', 'auroc', 'auprc', 'precision', 'recall', 'f1', 'brier']] \
             .agg(['mean', 'std']).round(3)
    summ.to_csv(os.path.join(OUT, 'step2_summary.csv'))
    print(summ.to_string())


DATASETS = {'full_step2': os.path.join(BASE, 'full_step2.csv'),
            'scaler': os.path.join(BASE, 'data', 'scaler_model.joblib'),
            'feature_names': os.path.join(SAMPLE, 'full_feature_name.csv')}

if __name__ == '__main__':
    with RunLog(os.path.join(OUT, 'run_metadata.json'), experiment='retrain_check (remove_sample bug: bug vs fix)',
                scripts=[__file__, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'run_metadata.py')],
                datasets=DATASETS, hyperparameters=HP,
                parameters={'tasks': TASKS, 'variants': ['bug', 'fix'], 'device': str(device),
                            'deployed_models': os.path.join(BASE, 'model_parm', 'STL'),
                            'natural_test': 'all labelled windows of patients in the test split of both variants '
                                            'and in no train/validation split'}):
        main()
