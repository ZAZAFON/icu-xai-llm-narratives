# -*- coding: utf-8 -*-
"""LIME seed stability for the standout-feature categories (2026-11-03). No API calls.

Category per LIME run (method proposed in this study):
  1. sort |weights| of the top-10 features, shares = |w| / sum(top-10 |w|)
  2. important set = top features until the cumulative share reaches A_IMPORTANT (0.8)
     (idea related to "effective complexity", Nguyen & Martinez 2020)
  3. exact 1-D 2-means on the shares of the important set -> high ("standout") group size m
  4. m = 1 / 2 / 3 -> top1 / top1-2 / top1-3 ; m >= 4 -> dispersed
Stability (idea from Visani et al. 2022, LIME stability indices): the same case is re-run with
N_SEEDS different LIME seeds; the standout group (as a set of feature names) of each run is
compared with the modal set. Results are saved per case and per run; the rule for "dispersed"
is decided afterwards from the agreement distribution (see summarize_stability.py).
Also stores Gini (Chalasani 2020 / Hurley & Rickard 2009) and normalized entropy (Bhatt 2020)."""
import argparse, json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ABL = os.path.join(HERE, '..', 'ablation_hallucination_guardrails')
sys.path.insert(0, ABL)
sys.path.insert(0, os.path.join(HERE, '..'))
import pickle
from common import lime_background, load_model, unflatten, SHAP_DICT_PATH
from run_metadata import RunLog

TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
A_IMPORTANT = 0.8
TOP_N = 10
OUT = os.path.join(HERE, 'out')


def two_means_high(x):
    """Exact 1-D 2-means on values sorted descending; returns size of the high group."""
    best = None
    for m in range(1, len(x)):
        a, b = x[:m], x[m:]
        sse = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, m)
    return best[1] if best else len(x)


def gini(v):
    v = np.sort(np.asarray(v, float)); n = len(v); k = np.arange(1, n + 1)
    return float(1 - 2 * np.sum(v / v.sum() * (n - k + 0.5) / n))


def categorize(names, weights):
    """names/weights: all features; returns standout group and descriptors."""
    w = np.asarray(weights, float)
    order = np.argsort(-np.abs(w))[:TOP_N]
    mags = np.abs(w[order]); shares = mags / mags.sum()
    k = int((np.cumsum(shares) < A_IMPORTANT - 1e-9).sum() + 1)
    m = two_means_high(shares[:k]) if k > 1 else 1
    p = np.abs(w) / np.abs(w).sum(); p = p[p > 0]
    return {'k_important': k, 'm_standout': m,
            'category': {1: 'top1', 2: 'top1-2', 3: 'top1-3'}.get(m, 'dispersed'),
            'standout': [names[i] for i in order[:m]],
            'standout_dirs': ['up' if w[i] >= 0 else 'down' for i in order[:m]],
            'standout_share': float(shares[:m].sum()), 'top10': [names[i] for i in order],
            'gini_top10': gini(mags), 'h_norm_all': float(-(p * np.log(p)).sum() / np.log(len(w)))}


def lime_weights(task, idx, seed, explainer_cache, model_cache, names, num_samples=5000):
    from lime import lime_tabular
    X = lime_background(task)
    if task not in model_cache:
        model_cache[task] = load_model(task)
    model = model_cache[task]

    def predict(X_in):
        with torch.no_grad():
            p1 = model(torch.from_numpy(unflatten(X_in.astype(np.float32)))).cpu().numpy().flatten()
        return np.column_stack([1 - p1, p1])

    expl = lime_tabular.LimeTabularExplainer(X, feature_names=names, mode='classification',
                                             discretize_continuous=True, random_state=seed)
    exp = expl.explain_instance(X[idx], predict, num_features=len(names), labels=(1,),
                                 num_samples=num_samples)
    w = np.zeros(len(names))
    for fi, wt in exp.local_exp[1]:
        w[fi] = wt
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-task', type=int, default=100)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--sample-seed', type=int, default=2026)
    ap.add_argument('--num-samples', type=int, default=5000, help='LIME perturbation samples')
    ap.add_argument('--every', type=int, default=1,
                    help='keep every k-th of the drawn cases (same cases as the full run, for comparison)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tag = f'n{args.per_task}x{args.seeds}' + (f'_every{args.every}' if args.every > 1 else '') + \
        (f'_ns{args.num_samples}' if args.num_samples != 5000 else '')
    out_path = os.path.join(OUT, f'seed_stability_runs_{tag}.jsonl')
    shap_dict = pickle.load(open(SHAP_DICT_PATH, 'rb'))
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding='utf-8'):
            r = json.loads(line); done.add((r['task'], r['idx'], r['seed']))
    with RunLog(os.path.join(OUT, f'run_metadata_seed_stability_{tag}.json'),
                experiment='lime_seed_stability', scripts=[__file__],
                datasets={'shap_dict': SHAP_DICT_PATH},
                hyperparameters={'lime_num_samples': args.num_samples, 'discretize_continuous': True},
                parameters={'tasks': TASKS, 'per_task': args.per_task, 'n_seeds': args.seeds,
                            'lime_seeds': list(range(args.seeds)), 'case_sample_seed': args.sample_seed, 'every': args.every,
                            'a_important': A_IMPORTANT, 'top_n': TOP_N}) as run:
        rng = np.random.default_rng(args.sample_seed)
        model_cache = {}
        t0 = time.time(); n = 0
        with open(out_path, 'a', encoding='utf-8') as fh:
            for task in TASKS:
                names = list(shap_dict[task]['feature_important_dict'].keys())
                n_cases = lime_background(task).shape[0]
                idxs = sorted(rng.choice(n_cases, size=min(args.per_task, n_cases), replace=False).tolist())[::args.every]
                for idx in idxs:
                    for seed in range(args.seeds):
                        if (task, idx, seed) in done:
                            continue
                        w = lime_weights(task, idx, seed, {}, model_cache, names, args.num_samples)
                        r = {'task': task, 'idx': idx, 'seed': seed, **categorize(names, w)}
                        fh.write(json.dumps(r, ensure_ascii=False) + '\n'); fh.flush()
                        n += 1
                        if n % 50 == 0:
                            print(f'{n} runs, {time.time() - t0:.0f}s', flush=True)
                model_cache.pop(task, None)
        run.results = {'runs_written': n, 'out': out_path}


if __name__ == '__main__':
    main()
