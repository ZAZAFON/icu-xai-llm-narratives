# -*- coding: utf-8 -*-
"""1,000-patient cohort on the shared 3-day window (decision 2026-11-08). No API calls.

Same 1,000 patients as cohort1000v (test 500 + validation 500, pilot 50 excluded), but every task
is predicted / explained from ONE shared window per patient (common_window.py) instead of each
task's own last stored window.

Stages
  windows : build the shared windows -> out/cw1000_windows.npz (raw, scaled, meta)
  shap    : the patient's own SHAP on that window -> out/cw1000_shap_local.npz
  lime    : LIME on that window (deployed settings: seed 42, 5,000 samples, background = the task's
            standardized test split, discretize_continuous) -> out/cw1000_lime_runs.jsonl

Patient SHAP: same explainer / background as the global SHAP (compute_shap_fix.py = [8]SHAP.ipynb):
shap.GradientExplainer, background = first 1,000 standardized train rows (DNR upsampled x10).
nsamples: the notebook's nsamples=1 is fine for a global average over 1,000 rows but is one random
draw per patient, so for a single patient we use NSAMPLES (checked with check_shap_noise()).
Layout is aligned with LIME's 523 columns: temporal feature = one column per day; static feature =
sum of its 3 days (LIME changes a static column on all 3 days at once), except the 3 static columns
that vary over the 3 days (LIME changes only day 3 there) -> day 3 only."""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'fix_xai'))
from pilot_lime import (TASKS, FIX, SAMPLE, load_fix_model, split_arrays, common, unflatten, flatten_raw,
                        SHAP_DICT_PATH, categorize, RunLog)
from common_window import common_window, SCALER_PATH, FULL_STEP2

OUT = os.path.join(HERE, 'out')
CASES = os.path.join(OUT, 'cohort1000v_seed42_ns5000_bgtest_cases.json')
WIN = os.path.join(OUT, 'cw1000_windows.npz')
SHAP_OUT = os.path.join(OUT, 'cw1000_shap_local.npz')
LIME_OUT = os.path.join(OUT, 'cw1000_lime_runs.jsonl')
NSAMPLES = 200
SHAP_SEED = 2026
N_T, N_S, D = 126, 145, 3


def patients():
    seen, out = set(), []
    for c in json.load(open(CASES)):
        if c['stay_id'] not in seen:
            seen.add(c['stay_id']); out.append((c['stay_id'], c['split']))
    return out


def stage_windows():
    pts = patients()
    raw, scaled, meta = [], [], []
    for sid, sp in pts:
        w = common_window(sid)
        raw.append(w['raw']); scaled.append(w['scaled'])
        meta.append({'stay_id': sid, 'split': sp, 'n_days': w['n_days'], 'start_row': w['start_row'],
                     'label_row': w['label_row'], 'labels': w['labels']})
    np.savez(WIN, raw=np.array(raw), scaled=np.array(scaled), meta=json.dumps(meta))
    print('windows', len(pts))


def load_windows():
    z = np.load(WIN)
    return z['raw'], z['scaled'].astype(np.float32), json.loads(str(z['meta']))


def varying_static(task):
    allX = np.concatenate([split_arrays(task, sp)[0] for sp in ('train', 'test', 'validation')])
    return [c for c in range(N_T, N_T + N_S) if (allX[:, 0, c] != allX[:, 2, c]).any() or (allX[:, 1, c] != allX[:, 2, c]).any()]


def lime_aligned(sv3, var_static):
    """(n,3,271) SHAP -> (n,523) in LIME's column order (temporal j -> 3 day columns, then static)."""
    n = len(sv3)
    t = sv3[:, :, :N_T].transpose(0, 2, 1).reshape(n, N_T * D)
    s = sv3[:, :, N_T:].sum(axis=1)
    for c in var_static:
        s[:, c - N_T] = sv3[:, 2, c]
    return np.concatenate([t, s], axis=1)


def shap_background(task):
    from compute_shap_fix import upsampling_auto, MAX_SAMPLE
    Xtr = np.load(os.path.join(SAMPLE, 'standard_data', f'train_scalar_X_{task}.npy'), allow_pickle=True).astype(np.float32)
    if task == 'DNR':
        Xtr = upsampling_auto(Xtr, np.load(os.path.join(SAMPLE, 'train_Y_DNR.npy')).ravel())
    return Xtr[:MAX_SAMPLE]


def local_shap(model, task, X3, nsamples=NSAMPLES, seed=SHAP_SEED):
    import shap
    torch.backends.cudnn.enabled = False
    torch.manual_seed(seed); np.random.seed(seed)
    dev = next(model.parameters()).device
    explainer = shap.GradientExplainer(model, torch.from_numpy(shap_background(task)).to(dev))
    out = []
    for i in range(0, len(X3), 100):
        sv = explainer.shap_values(torch.from_numpy(X3[i:i + 100]).to(dev), nsamples=nsamples)
        out.append(np.array(sv).reshape(-1, D, N_T + N_S))
    return np.concatenate(out)


def stage_shap(check_n=0):
    _, X3, meta = load_windows()
    res, info = {}, {}
    for task in TASKS:
        model = load_fix_model(task)
        vs = varying_static(task)
        if check_n:   # noise check: two seeds on the first check_n patients
            a = lime_aligned(local_shap(model, task, X3[:check_n], seed=1), vs)
            b = lime_aligned(local_shap(model, task, X3[:check_n], seed=2), vs)
            top = np.argsort(-np.abs(a), axis=1)[:, :10]
            agree = np.mean([np.mean(np.sign(a[i, top[i]]) == np.sign(b[i, top[i]])) for i in range(check_n)])
            r = np.mean([np.corrcoef(a[i], b[i])[0, 1] for i in range(check_n)])
            print(f'{task}: nsamples={NSAMPLES}, two seeds, top-10 sign agreement {agree:.3f}, mean r {r:.3f}', flush=True)
            info[task] = {'sign_agree_top10': round(float(agree), 4), 'mean_r': round(float(r), 4)}
            continue
        sv3 = local_shap(model, task, X3)
        res[task] = lime_aligned(sv3, vs)
        # completeness check: sum of SHAP ~ f(x) - E[f(background)]
        with torch.no_grad():
            p = model(torch.from_numpy(X3).to(common.device)).cpu().numpy().ravel()
            pb = model(torch.from_numpy(shap_background(task)).to(common.device)).cpu().numpy().ravel().mean()
        gap = np.abs(sv3.reshape(len(X3), -1).sum(1) - (p - pb))
        info[task] = {'median_abs_completeness_gap': round(float(np.median(gap)), 5), 'prob_mean': round(float(p.mean()), 4),
                      'varying_static': vs}
        print(task, info[task], flush=True)
        del model; torch.cuda.empty_cache()
    if not check_n:
        np.savez(SHAP_OUT, **res, stay_ids=np.array([m['stay_id'] for m in meta]))
    return info


def stage_lime():
    from lime import lime_tabular
    _, X3, meta = load_windows()
    names = list(pickle.load(open(SHAP_DICT_PATH, 'rb'))['DNR']['feature_important_dict'].keys())
    done = set()
    if os.path.exists(LIME_OUT):
        for line in open(LIME_OUT, encoding='utf-8'):
            r = json.loads(line); done.add((r['task'], r['stay_id']))
    t0, n = time.time(), 0
    with open(LIME_OUT, 'a', encoding='utf-8') as fh:
        for task in TASKS:
            model = load_fix_model(task)
            vs = varying_static(task)
            bg = flatten_raw(split_arrays(task, 'test')[0])
            flat = flatten_raw(X3)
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
                r = {'task': task, 'stay_id': m['stay_id'], 'split': m['split'], 'probability': round(prob, 4),
                     'label_next_day': m['labels'][task], 'seed': 42, **categorize(names, w),
                     'weights': [round(float(v), 7) for v in w]}
                fh.write(json.dumps(r, ensure_ascii=False) + '\n'); fh.flush()
                n += 1
                if n % 50 == 0:
                    print(f'{n} runs, {time.time() - t0:.0f}s', flush=True)
            del model; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['windows', 'shap', 'shap-check', 'lime'])
    a = ap.parse_args()
    with RunLog(os.path.join(OUT, f'run_metadata_cw1000_{a.stage}.json'), experiment=f'cw1000_{a.stage}',
                scripts=[__file__, os.path.join(HERE, 'common_window.py')],
                datasets={'fix_pipeline': FIX, 'full_step2': FULL_STEP2, 'scaler': SCALER_PATH, 'cases': CASES},
                hyperparameters={'window_rule': 'shared window: daily rows n-3..n-1 of n (common_window.py)',
                                 'lime': 'seed 42, num_samples 5000, background = test split (standardized), discretize_continuous',
                                 'shap_local': f'GradientExplainer, background first 1,000 train rows (DNR x10), nsamples {NSAMPLES}, seed {SHAP_SEED}, LIME-aligned 523 columns'},
                parameters={'stage': a.stage, 'model': 'fix STL {task}_1'}) as run:
        if a.stage == 'windows':
            stage_windows()
        elif a.stage == 'shap':
            run.results = stage_shap()
        elif a.stage == 'shap-check':
            run.results = stage_shap(check_n=100)
        else:
            stage_lime()


if __name__ == '__main__':
    main()
