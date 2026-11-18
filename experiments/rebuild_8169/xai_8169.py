# -*- coding: utf-8 -*-
"""Step 5 of the 8,169-stay rebuild (2026-11-10): XAI inputs for the 1,000-patient LLM experiment. No API calls.

Decision 2026-11-10: the prediction models follow the senior's design unchanged (variant A, train_8169.py);
only the cohort was rebuilt. So every method below is the one already used on DNR/20251024_fix, with the
model / data / scaler swapped for DNR/20261109_rebuild8169:
  shap     global SHAP, [8]SHAP.ipynb method (experiments/fix_xai/compute_shap_fix.py): GradientExplainer,
           nsamples 1, background = first 1,000 standardized train rows (DNR upsampled x10), explained rows =
           first 1,000 standardized test rows                                   -> shap_dict.pkl
  pools    patients whose samples of all 5 tasks are only in one split (experiments/cohort_1000/sampling_pools.py)
  draw     pilot 50 = 25 test-only + 25 train-only, seed 2026 (pilot_lime.py); 1,000 = 500 test-only +
           500 validation-only, seed 20261104, pilot excluded (2026-11-04 meeting)  -> xai/cases.json
  windows  ONE shared 3-day window per patient for all 5 models = daily rows n-3..n-1 of n (the last window
           before the ICU discharge/death day; experiments/cohort_1000/common_window.py), rebuild scaler
  shap_local  the patient's own SHAP on that window (run_common_window.py: GradientExplainer, same background,
           nsamples 200, seed 2026, LIME-aligned 523 columns)
  lime     LIME on that window, deployed settings: seed 42, 5,000 samples, background = the task's
           standardized test split, discretize_continuous
  cutpoints  pooled 1-D 3-means on the top-10 normalized LIME entropy of the 1,000 patients (cutpoints_3means.py)
Output: DNR/20261109_rebuild8169/xai/ (patient data: local / NAS only)"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import argparse, json, os, pickle, sys, time
import joblib
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
for p in (EXP, os.path.join(EXP, 'ablation_hallucination_guardrails'), os.path.join(EXP, 'retrain_check'),
          os.path.join(EXP, 'fix_xai'), os.path.join(EXP, 'lime_concentration'), os.path.join(EXP, 'cohort_1000')):
    sys.path.insert(0, p)
import common
from common import RNN_MTL, INPUT_DIM, device, unflatten, flatten_raw
import retrain_check as rc
from compute_shap_fix import upsampling_auto, full_feature_names, flatten, MAX_SAMPLE
from lime_seed_stability import categorize
from cutpoints_3means import h_top10, kmeans3_1d
from run_metadata import RunLog

BASE = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
SAMPLE = os.path.join(BASE, 'data', 'sample')
SCALED = os.path.join(SAMPLE, 'standard_data')
SCALER = os.path.join(BASE, 'data', 'scaler_model.joblib')
FULL_STEP2 = os.path.join(BASE, 'full_step2.csv')
OUT = os.path.join(BASE, 'xai')
SHAP_PKL = os.path.join(BASE, 'shap_dict.pkl')
CASES = os.path.join(OUT, 'cases.json')
WIN = os.path.join(OUT, 'windows.npz')
SHAP_LOCAL = os.path.join(OUT, 'shap_local.npz')
LIME_RUNS = os.path.join(OUT, 'lime_runs.jsonl')
TASKS = rc.TASKS
SPLITS = ('train', 'validation', 'test')
N_T, N_S, D = 126, 145, 3
SHAP_SEED, LOCAL_NSAMPLES = 2026, 200
PILOT = dict(n_test=25, n_other=25, other='train', seed=2026)
MAIN = dict(n_test=500, n_other=500, other='validation', seed=20261104)


def load_model(task):
    folder = 'dod_30d' if task == 'dod_30day' else task
    m = RNN_MTL(INPUT_DIM, [task]).to(device)
    m.load_state_dict(torch.load(os.path.join(BASE, 'model_parm', 'STL', folder, f'{task}_1'), map_location='cpu'))
    m.eval()
    return m


def scaled(task, sp):
    return np.load(os.path.join(SCALED, f'{sp}_scalar_X_{task}.npy'), allow_pickle=True).astype(np.float32)


def stay_ids(task, sp):
    return np.load(os.path.join(SAMPLE, f'{sp}_stay_ids_{task}.npy'), allow_pickle=True).astype(np.int64)


def shap_background(task):
    Xtr = scaled(task, 'train')
    if task == 'DNR':
        Xtr = upsampling_auto(Xtr, np.load(os.path.join(SAMPLE, 'train_Y_DNR.npy'), allow_pickle=True).ravel())
    return Xtr[:MAX_SAMPLE]


def feature_names():
    return list(pickle.load(open(SHAP_PKL, 'rb'))['DNR']['feature_important_dict'].keys())


def varying_static(task):
    allX = np.concatenate([scaled(task, sp) for sp in SPLITS])
    return [c for c in range(N_T, N_T + N_S) if (allX[:, 0, c] != allX[:, 2, c]).any() or (allX[:, 1, c] != allX[:, 2, c]).any()]


# ── stages ───────────────────────────────────────────────────────────
def stage_shap():
    import shap
    torch.backends.cudnn.enabled = False
    assert not os.path.exists(SHAP_PKL), f'{SHAP_PKL} exists; move it first'
    flist = pd.read_csv(os.path.join(SAMPLE, 'full_feature_name.csv'), nrows=0).columns.to_list()
    names = full_feature_names(flist)
    res, out = {}, {}
    for task in TASKS:
        torch.manual_seed(SHAP_SEED); np.random.seed(SHAP_SEED)
        model = load_model(task)
        Xte = scaled(task, 'test')[:MAX_SAMPLE]
        Xorig = np.load(os.path.join(SAMPLE, f'test_X_{task}.npy'), allow_pickle=True).astype(np.float32)[:MAX_SAMPLE]
        explainer = shap.GradientExplainer(model, torch.from_numpy(shap_background(task)).to(device))
        sv = np.array(explainer.shap_values(torch.from_numpy(Xte).to(device), nsamples=1)).reshape(len(Xte), D, INPUT_DIM)
        v, d = flatten(sv, Xorig)
        imp = np.abs(v).sum(axis=0)
        out[task] = {'feature_important': [names[i] for i in np.argsort(imp)[::-1]], 'shap_value': v, 'shap_data': d,
                     'feature_name_list': flist, 'feature_important_dict': dict(zip(names, imp))}
        res[task] = {'n_explained': len(Xte), 'top5': [names[i] for i in np.argsort(imp)[::-1][:5]]}
        print(task, res[task], flush=True)
    pickle.dump(out, open(SHAP_PKL, 'wb'))
    return res


def pools():
    where = {}
    for t in TASKS:
        for sp in SPLITS:
            for s in set(stay_ids(t, sp).tolist()):
                where.setdefault(s, {}).setdefault(t, set()).add(sp)
    res = {sp: sorted(s for s, d in where.items() if all(d.get(t) == {sp} for t in TASKS)) for sp in SPLITS}
    info = {f'{sp}_only_all5': len(v) for sp, v in res.items()}
    info['patients_with_any_sample'] = len(where)
    return res, info


def stage_draw():
    pool, info = pools()
    rng = np.random.default_rng(PILOT['seed'])
    pilot = [(s, 'test') for s in sorted(rng.choice(pool['test'], PILOT['n_test'], replace=False).tolist())] + \
            [(s, PILOT['other']) for s in sorted(rng.choice(pool[PILOT['other']], PILOT['n_other'], replace=False).tolist())]
    ex = {s for s, _ in pilot}
    rng = np.random.default_rng(MAIN['seed'])
    pt = [s for s in pool['test'] if s not in ex]
    po = [s for s in pool[MAIN['other']] if s not in ex]
    main = [(s, 'test') for s in sorted(rng.choice(pt, MAIN['n_test'], replace=False).tolist())] + \
           [(s, MAIN['other']) for s in sorted(rng.choice(po, MAIN['n_other'], replace=False).tolist())]
    cases = [{'stay_id': int(s), 'split': sp, 'group': 'pilot50'} for s, sp in pilot] + \
            [{'stay_id': int(s), 'split': sp, 'group': 'main1000'} for s, sp in main]
    assert len({c['stay_id'] for c in cases}) == len(cases)
    os.makedirs(OUT, exist_ok=True)
    json.dump(cases, open(CASES, 'w'), indent=1)
    info.update({'pilot': PILOT, 'main': MAIN, 'n_cases': len(cases)})
    print(json.dumps(info, indent=1))
    return info


def stage_windows():
    df = pd.read_csv(FULL_STEP2)
    scaler = joblib.load(SCALER)
    cases = json.load(open(CASES))
    raw, sc, meta = [], [], []
    for c in cases:
        P = df[df['stay_id'] == c['stay_id']].reset_index(drop=True)
        n = len(P)
        assert n > rc.WINDOW, c
        P = rc.add_first_day_columns(rc.correction_DNR(P))
        mask = ~P.columns.isin(rc.EXCLUDED)
        vals = P.loc[:, mask].values.astype(np.float64)
        i = n - rc.WINDOW - 1
        raw.append(vals[i:i + rc.WINDOW]); sc.append(scaler.transform(vals[i:i + rc.WINDOW]).astype(np.float32))
        labels = {t: (None if pd.isna(P[t].iloc[i + rc.WINDOW]) else int(P[t].iloc[i + rc.WINDOW])) for t in TASKS}
        meta.append({**c, 'n_days': n, 'start_row': i, 'label_row': i + rc.WINDOW, 'labels': labels})
    np.savez(WIN, raw=np.array(raw), scaled=np.array(sc), meta=json.dumps(meta))
    return {'windows': len(meta)}


_cw_cache = {}


def common_window(stay_id, start_row=None):
    """One patient's shared window (same rule as stage_windows), for the web-app uploader xai_multitask.py.
    start_row (2026-11-17, demo case): use daily rows start_row..start_row+2 instead of the last window
    (demo_rolling_8169.py window k = start_row k, predicting ICU day k+4); None = the last window (default).
    -> dict(raw=(3,271), scaled=(3,271) float32, n_days, start_row, label_row, labels)."""
    if 'df' not in _cw_cache:
        _cw_cache['df'] = pd.read_csv(FULL_STEP2); _cw_cache['scaler'] = joblib.load(SCALER)
    df, scaler = _cw_cache['df'], _cw_cache['scaler']
    P = df[df['stay_id'] == stay_id].reset_index(drop=True)
    n = len(P)
    if n <= rc.WINDOW:
        raise ValueError(f'stay {stay_id}: {n} daily rows, needs >= 4')
    P = rc.add_first_day_columns(rc.correction_DNR(P))
    vals = P.loc[:, ~P.columns.isin(rc.EXCLUDED)].values.astype(np.float64)
    i = n - rc.WINDOW - 1 if start_row is None else int(start_row)
    if not 0 <= i <= n - rc.WINDOW - 1:
        raise ValueError(f'stay {stay_id}: start_row {i} outside 0..{n - rc.WINDOW - 1}')
    labels = {t: (None if pd.isna(P[t].iloc[i + rc.WINDOW]) else int(P[t].iloc[i + rc.WINDOW])) for t in TASKS}
    return {'raw': vals[i:i + rc.WINDOW], 'scaled': scaler.transform(vals[i:i + rc.WINDOW]).astype(np.float32),
            'n_days': n, 'start_row': i, 'label_row': i + rc.WINDOW, 'labels': labels}


def local_shap(model, task, X3, nsamples=LOCAL_NSAMPLES, seed=SHAP_SEED):
    """The patient's own SHAP (same settings as stage_shap_local) -> (n, 3, 271)."""
    import shap
    torch.backends.cudnn.enabled = False
    torch.manual_seed(seed); np.random.seed(seed)
    explainer = shap.GradientExplainer(model, torch.from_numpy(shap_background(task)).to(device))
    return np.array(explainer.shap_values(torch.from_numpy(np.asarray(X3, np.float32)).to(device), nsamples=nsamples)).reshape(-1, D, N_T + N_S)


def load_windows():
    z = np.load(WIN)
    return z['raw'], z['scaled'].astype(np.float32), json.loads(str(z['meta']))


def lime_aligned(sv3, vs):
    n = len(sv3)
    t = sv3[:, :, :N_T].transpose(0, 2, 1).reshape(n, N_T * D)
    s = sv3[:, :, N_T:].sum(axis=1)
    for c in vs:
        s[:, c - N_T] = sv3[:, 2, c]
    return np.concatenate([t, s], axis=1)


def stage_shap_local():
    import shap
    torch.backends.cudnn.enabled = False
    _, X3, meta = load_windows()
    res, info = {}, {}
    for task in TASKS:
        torch.manual_seed(SHAP_SEED); np.random.seed(SHAP_SEED)
        model = load_model(task)
        bgX = shap_background(task)
        explainer = shap.GradientExplainer(model, torch.from_numpy(bgX).to(device))
        sv3 = np.concatenate([np.array(explainer.shap_values(torch.from_numpy(X3[i:i + 100]).to(device), nsamples=LOCAL_NSAMPLES))
                              .reshape(-1, D, N_T + N_S) for i in range(0, len(X3), 100)])
        vs = varying_static(task)
        res[task] = lime_aligned(sv3, vs)
        with torch.no_grad():
            p = model(torch.from_numpy(X3)).cpu().numpy().ravel()
            pb = model(torch.from_numpy(bgX)).cpu().numpy().ravel().mean()
        gap = np.abs(sv3.reshape(len(X3), -1).sum(1) - (p - pb))
        info[task] = {'median_abs_completeness_gap': round(float(np.median(gap)), 5), 'prob_mean': round(float(p.mean()), 4),
                      'varying_static': vs}
        print(task, info[task], flush=True)
    np.savez(SHAP_LOCAL, **res, stay_ids=np.array([m['stay_id'] for m in meta]))
    return info


def stage_lime():
    from lime import lime_tabular
    _, X3, meta = load_windows()
    names = feature_names()
    done = set()
    if os.path.exists(LIME_RUNS):
        for line in open(LIME_RUNS, encoding='utf-8'):
            r = json.loads(line); done.add((r['task'], r['stay_id']))
    t0, n = time.time(), 0
    flat = flatten_raw(X3)
    with open(LIME_RUNS, 'a', encoding='utf-8') as fh:
        for task in TASKS:
            model = load_model(task)
            vs = varying_static(task)
            bg = flatten_raw(scaled(task, 'test'))
            for k, m in enumerate(meta):
                if (task, m['stay_id']) in done:
                    continue
                row3d = X3[k]

                def predict(X_in, row3d=row3d):
                    Xu = unflatten(X_in.astype(np.float32))
                    if vs:
                        Xu[:, :2, vs] = row3d[:2, vs]
                    with torch.no_grad():
                        p1 = model(torch.from_numpy(Xu)).cpu().numpy().flatten()
                    return np.column_stack([1 - p1, p1])
                with torch.no_grad():
                    prob = float(model(torch.from_numpy(row3d[None])).cpu().numpy().ravel()[0])
                assert abs(predict(flat[k:k + 1])[0, 1] - prob) < 1e-5, 'flatten/unflatten mismatch'
                expl = lime_tabular.LimeTabularExplainer(bg, feature_names=names, mode='classification',
                                                         discretize_continuous=True, random_state=42)
                exp = expl.explain_instance(flat[k], predict, num_features=len(names), labels=(1,), num_samples=5000)
                w = np.zeros(len(names))
                for fi, wt in exp.local_exp[1]:
                    w[fi] = wt
                r = {'task': task, 'stay_id': m['stay_id'], 'split': m['split'], 'group': m['group'],
                     'probability': round(prob, 4), 'label_next_day': m['labels'][task], 'seed': 42,
                     **categorize(names, w), 'weights': [round(float(v), 7) for v in w]}
                fh.write(json.dumps(r, ensure_ascii=False) + '\n'); fh.flush()
                n += 1
                if n % 50 == 0:
                    print(f'{n} runs, {time.time() - t0:.0f}s', flush=True)
            del model; torch.cuda.empty_cache()
    return {'runs_written': n}


def stage_cutpoints():
    df = pd.read_json(LIME_RUNS, lines=True)
    df = df[df.group == 'main1000'].copy()
    assert len(df) == 5000 and df.groupby(['stay_id', 'task']).size().max() == 1
    df['H'] = df.weights.apply(h_top10)
    x, a, b = kmeans3_1d(df.H.values)
    lo, hi = (x[a - 1] + x[a]) / 2, (x[b - 1] + x[b]) / 2
    df['g'] = np.where(df.H < lo, 'concentrated', np.where(df.H < hi, 'middle', 'dispersed'))
    G = ('concentrated', 'middle', 'dispersed')
    res = {'n_runs': len(df), 'cut_concentrated_middle': round(float(lo), 4), 'cut_middle_dispersed': round(float(hi), 4),
           'group_n': {g: int((df.g == g).sum()) for g in G},
           'by_task': {t: {g: int(((df.task == t) & (df.g == g)).sum()) for g in G} for t in TASKS},
           'prob_mean_by_task': df.groupby('task').probability.mean().round(4).to_dict()}
    json.dump(res, open(os.path.join(OUT, 'cutpoints.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return res


STAGES = {'shap': stage_shap, 'draw': stage_draw, 'windows': stage_windows, 'shap_local': stage_shap_local,
          'lime': stage_lime, 'cutpoints': stage_cutpoints}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stages', nargs='+', choices=list(STAGES))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for st in a.stages:
        with RunLog(os.path.join(OUT, f'run_metadata_{st}.json'), experiment=f'rebuild_8169 step5 {st}',
                    scripts=[__file__, common.__file__, rc.__file__],
                    datasets={'rebuild': BASE, 'full_step2': FULL_STEP2, 'scaler': SCALER},
                    hyperparameters={'global_shap': 'GradientExplainer nsamples 1, bg first 1,000 train (DNR x10), test first 1,000, seed 2026',
                                     'local_shap': f'GradientExplainer nsamples {LOCAL_NSAMPLES}, same bg, seed {SHAP_SEED}',
                                     'lime': 'seed 42, num_samples 5000, bg = test split (standardized), discretize_continuous',
                                     'window': 'shared window = daily rows n-3..n-1 of n'},
                    parameters={'stage': st, 'model': 'rebuild STL {task}_1 (variant A)', 'pilot': PILOT, 'main': MAIN}) as run:
            run.results = STAGES[st]()


if __name__ == '__main__':
    main()
