# -*- coding: utf-8 -*-
"""End-to-end SIMULATED demo of the whole pipeline (2026-11-17), for people without MIMIC-IV access.
User: "do everything except items 1 and 6" (item: a full-pipeline demo with fake data, so the code chain can be run without MIMIC).

Nothing here is MIMIC data. A fictitious ICU cohort is generated, then the study's own code is used at every step:
  1. data      600 patients, 5-12 daily rows, 20 readable daily features; latent cardiovascular / respiratory / renal
               states drive 3 acute labels (vasopressor, invasive ventilation, dialysis); overall severity + age drive
               30-day mortality and DNR (DNR switches on from its first day and stays on, as in the study's label rule).
  2. windows   days k..k+2 -> label of day k+3 (the study's 3-day window rule); split by patient 70/15/15;
               MinMax scaling fitted on the training split.
  3. models    one single-task model per task with the study's Bi-LSTM class (common.RNN_MTL), Adam 1e-3, best
               validation AUROC kept; test AUROC reported.
  4. XAI       global SHAP (shap.GradientExplainer, as in the study) -> global top 30 per task;
               LIME (lime_tabular, discretize_continuous, seed 42) for 30 test patients x 5 tasks (2,000 samples here,
               5,000 in the study, to keep the demo short); LIME concentration cut points with the study's method
               (top-10 normalized entropy + exact 1-D 3-means, cohort_1000/cutpoints_3means.py); flag-4 cut =
               per-task 95th percentile of the entropy.
  5. website   Code.gs is copied with the three data-dependent settings replaced by the values from step 4
               (FLAG3_GLOBAL_SHAP_TOP30, FLAG4_ENTROPY_CUT, LIME_ENTROPY_CUT_*) and run unchanged otherwise in Node
               (upload_interface_check/harness_upload.js): upload through doPost, build clinician and family prompts
               (runExplanation), cross-task flags (checkErrorFlags).
  6. LLM       default: NO API call; each prompt gets a clearly labelled MOCK narrative built from its top features,
               only so that step 7 runs. --llm N: send the first N prompt pairs to the API instead (paid).
  7. scoring   the study's lexicons (experiments/lexicon_review/lexicons.py: absolute terms, hedges) and SMOG (textstat).
Output: out/summary.json (+ prompts, flags, narratives). Runtime: a few minutes on CPU, faster on GPU.
2026-11-18 (user: "make it obvious at a glance that the simulated patient data can be used (and any data in that format)"):
  - the simulated cohort is also written to <project>/simulated_data/simulated_patients.csv (one row per patient-day:
    patient_id, day, 20 features, 5 labels), and one patient's website upload to simulated_data/example_upload_LIME.json;
  - --data <csv> runs the same pipeline on any table in that format (your own data). Feature columns = every column
    except patient_id, day and the 5 labels; patients with fewer than 4 days are skipped (no 3-day window + label).
Usage: python run_synthetic_demo.py [--data your.csv] [--llm N]"""
import json, os, re, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE); ROOT = os.path.dirname(EXP)
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
DATA_DIR = os.path.join(ROOT, 'simulated_data')   # the simulated data, visible at the project root
for p in (os.path.join(EXP, 'ablation_hallucination_guardrails'), os.path.join(EXP, 'cohort_1000'),
          os.path.join(EXP, 'lexicon_review'), os.path.join(EXP, 'llm1000')):
    sys.path.insert(0, p)
import torch
from common import RNN_MTL, device                     # the study's model class
from cutpoints_3means import h_top10, kmeans3_1d       # the study's LIME concentration method
import lexicons as LX                                  # the study's scoring lexicons
NODE = os.environ.get('NODE_EXE') or shutil.which('node') or r'C:\Program Files\nodejs\node.exe'
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
DAILY = ['Mean arterial pressure', 'Lactate', 'Norepinephrine dose', 'Heart rate', 'PaO2/FiO2 ratio', 'Respiratory rate',
         'SpO2', 'PEEP', 'Creatinine', 'Urine output', 'BUN', 'Potassium', 'GCS total', 'Platelet count', 'Bilirubin',
         'Temperature', 'White cell count', 'Albumin', 'Age', 'Charlson comorbidity index']
NAMES = [f'{f} (day {d})' for d in (1, 2, 3) for f in DAILY]     # flattened day-major, as the study's 3 x F windows
# plausible range of each simulated feature (same order as DAILY); values are clipped to it (2026-11-18)
LO = np.array([30, 0.3, 0, 30, 50, 6, 70, 0, 0.2, 0, 2, 2.5, 3, 5, 0.1, 34, 0.5, 1.0, 18, 0])
HI = np.array([150, 20, 1.0, 180, 600, 50, 100, 24, 10, 6000, 150, 7.0, 15, 800, 30, 42, 50, 5.5, 100, 15])
SEED = 2026
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)


def simulate(n=600):
    pats = []
    for pid in range(n):
        T = int(rng.integers(5, 13)); age = rng.uniform(20, 90); cci = rng.poisson(2)
        base = rng.normal(0, 1); drift = rng.normal(0, 0.25)
        c = np.cumsum(rng.normal(drift, 0.5, T)) + rng.normal(0, 0.5)   # cardiovascular state
        r = np.cumsum(rng.normal(drift, 0.5, T)) + rng.normal(0, 0.5)   # respiratory
        k = np.cumsum(rng.normal(drift, 0.4, T)) + rng.normal(0, 0.5)   # renal
        s = base + (c + r + k) / 3                                        # overall severity
        X = np.column_stack([
            75 - 8 * c, 2 + 1.2 * c, np.clip(0.1 * c, 0, None), 90 + 8 * c, 300 - 60 * r, 18 + 3 * r, 96 - 2 * r,
            5 + 2 * r, 1 + 0.6 * k, 1500 - 400 * k, 20 + 8 * k, 4 + 0.3 * k, 14 - 1.5 * s, 200 - 30 * s, 1 + 0.4 * s,
            37 + 0.3 * rng.normal(size=T), 10 + 2 * s, 3.5 - 0.3 * s, np.full(T, age), np.full(T, cci)])
        noise = rng.normal(0, 0.15, X.shape) * np.abs(X).mean(0)
        # 2026-11-18: the CSV is now shown to readers, so keep values plausible: same random draws, but age and
        # comorbidity index fixed per patient, smaller noise for SpO2 and temperature, physical limits clipped.
        noise[:, 18:] = 0
        noise[:, 6] = noise[:, 6] / (0.15 * np.abs(X[:, 6]).mean()) * 1.5      # SpO2: sd 1.5
        noise[:, 15] = noise[:, 15] / (0.15 * np.abs(X[:, 15]).mean()) * 0.4   # temperature: sd 0.4
        X = X + noise
        X = np.clip(X, LO, HI)
        y = {'Vasopressor': (c + rng.normal(0, 0.4, T) > 0.8).astype(int),
             'InvasiveVent': (r + rng.normal(0, 0.4, T) > 0.6).astype(int),
             'dialysis': (k + rng.normal(0, 0.4, T) > 1.0).astype(int),
             'dod_30day': np.full(T, int(s.mean() + (age - 60) / 25 + rng.normal(0, 0.5) > 0.6))}
        dnr = (s + (age - 60) / 20 + 0.3 * cci + rng.normal(0, 0.3, T) > 1.6).astype(int)
        y['DNR'] = np.maximum.accumulate(dnr)                              # on from the first DNR day
        pats.append({'pid': f'SYN{pid:04d}', 'X': X, 'y': y})
    return pats


def save_csv(pats, path):
    """One row per patient-day: patient_id, day, features, labels (the format --data reads)."""
    import pandas as pd
    rows = []
    for p in pats:
        for d in range(len(p['X'])):
            rows.append({'patient_id': p['pid'], 'day': d + 1, **{f: round(float(v), 4) for f, v in zip(DAILY, p['X'][d])},
                         **{t: int(p['y'][t][d]) for t in TASKS}})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8')


def load_csv(path):
    """Read a table in the simulated_patients.csv format; sets the feature list from its columns."""
    import pandas as pd
    global DAILY, NAMES
    df = pd.read_csv(path)
    miss = [c for c in ['patient_id', 'day'] + TASKS if c not in df.columns]
    if miss:
        sys.exit(f'missing columns: {miss} (needed: patient_id, day, {", ".join(TASKS)}; see simulated_data/README.md)')
    DAILY = [c for c in df.columns if c not in ['patient_id', 'day'] + TASKS]
    NAMES = [f'{f} (day {d})' for d in (1, 2, 3) for f in DAILY]
    pats = []
    for pid, g in df.sort_values(['patient_id', 'day']).groupby('patient_id', sort=False):
        if len(g) >= 4:
            pats.append({'pid': str(pid), 'X': g[DAILY].to_numpy(float), 'y': {t: g[t].to_numpy(int) for t in TASKS}})
    print(f'{path}: {len(pats)} patients with >= 4 days, {len(DAILY)} features')
    return pats


def windows(pats):
    W = {t: {'X': [], 'y': [], 'pid': [], 'last': []} for t in TASKS}
    for p in pats:
        T = len(p['X'])
        for k in range(T - 3):
            for t in TASKS:
                W[t]['X'].append(p['X'][k:k + 3]); W[t]['y'].append(p['y'][t][k + 3]); W[t]['pid'].append(p['pid'])
                W[t]['last'].append(k == T - 4)
    return {t: {a: np.array(v) for a, v in d.items()} for t, d in W.items()}


def train(Xtr, ytr, Xva, yva, epochs=12):
    from sklearn.metrics import roc_auc_score
    m = RNN_MTL(Xtr.shape[2], ['t']).to(device); opt = torch.optim.Adam(m.parameters(), 1e-3); lossf = torch.nn.BCELoss()
    best, state = -1, None
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; opt.zero_grad()
            loss = lossf(m(Xt[b]).squeeze(1), yt[b].to(device)); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            a = roc_auc_score(yva, m(torch.tensor(Xva, dtype=torch.float32)).cpu().numpy().ravel())
        if a > best:
            best, state = a, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(state); m.eval()
    return m, best


def main(n_llm, data=None):
    global OUT
    if data:  # own data: results go to out_own_data/ so the reference run in out/ is kept
        OUT = os.path.join(HERE, 'out_own_data'); os.makedirs(OUT, exist_ok=True)
        pats = load_csv(data)
    else:
        pats = simulate(); save_csv(pats, os.path.join(DATA_DIR, 'simulated_patients.csv'))
    W = windows(pats)
    ids = np.array([p['pid'] for p in pats]); rng.shuffle(ids)
    n1, n2 = int(len(ids) * 0.70), int(len(ids) * 0.85)            # 420 / 510 for the 600 simulated patients
    split = {'train': set(ids[:n1]), 'val': set(ids[n1:n2]), 'test': set(ids[n2:])}
    allX = np.concatenate([W[t]['X'][np.isin(W[t]['pid'], list(split['train']))] for t in TASKS[:1]])
    lo, hi = allX.reshape(-1, len(DAILY)).min(0), allX.reshape(-1, len(DAILY)).max(0)
    sc = lambda X: (X - lo) / np.where(hi > lo, hi - lo, 1)
    res = {'data': {'patients': len(pats), 'features_daily': len(DAILY), 'windows_per_task': len(W['DNR']['y'])}, 'models': {}}
    models, tests = {}, {}
    from sklearn.metrics import roc_auc_score
    for t in TASKS:
        d = W[t]; msk = {s: np.isin(d['pid'], list(v)) for s, v in split.items()}
        m, va = train(sc(d['X'][msk['train']]), d['y'][msk['train']], sc(d['X'][msk['val']]), d['y'][msk['val']])
        Xte = sc(d['X'][msk['test']])
        with torch.no_grad():
            pte = m(torch.tensor(Xte, dtype=torch.float32)).cpu().numpy().ravel()
        res['models'][t] = {'positive_rate': round(float(d['y'].mean()), 3), 'val_auroc': round(float(va), 3),
                            'test_auroc': round(float(roc_auc_score(d['y'][msk['test']], pte)), 3)}
        models[t] = m; tests[t] = (Xte, d['pid'][msk['test']], d['last'][msk['test']])
    # ── global SHAP (as in the study: GradientExplainer on the scaled 3-day windows)
    import shap
    top30 = {}
    torch.backends.cudnn.enabled = False   # as in xai_8169.py: cuDNN LSTM has no backward in eval mode
    np.random.seed(SEED)                   # GradientExplainer samples with np.random; unseeded, rank 5 of DNR changed between runs
    for t in TASKS:
        Xte = tests[t][0]; bg = torch.tensor(Xte[:100], dtype=torch.float32).to(device)
        m = models[t]
        sv = shap.GradientExplainer(m, bg).shap_values(torch.tensor(Xte[:200], dtype=torch.float32).to(device))
        sv = np.abs(np.asarray(sv).reshape(len(Xte[:200]), -1)).mean(0)
        top30[t] = [NAMES[i] for i in np.argsort(-sv)[:30]]
    # ── LIME for 30 test patients (their last window) x 5 tasks
    from lime import lime_tabular
    test_p = sorted(split['test'])[:30]; runs = []
    for t in TASKS:
        Xte, pid, last = tests[t]; flat = Xte.reshape(len(Xte), -1); m = models[t]
        ex = lime_tabular.LimeTabularExplainer(flat, feature_names=NAMES, mode='classification', discretize_continuous=True, random_state=42)
        pred = lambda Z: (lambda p: np.column_stack([1 - p, p]))(
            m(torch.tensor(Z.reshape(-1, 3, len(DAILY)), dtype=torch.float32)).detach().cpu().numpy().ravel())
        for p in test_p:
            i = np.where((pid == p) & last)[0][0]
            e = ex.explain_instance(flat[i], pred, num_features=len(NAMES), labels=(1,), num_samples=2000)
            w = np.zeros(len(NAMES))
            for fi, wt in e.local_exp[1]:
                w[fi] = wt
            runs.append({'stay_id': p, 'task': t, 'probability': round(float(pred(flat[i:i + 1])[0, 1]), 4), 'weights': w.tolist()})
    H = np.array([h_top10(r['weights']) for r in runs]); x, a, b = kmeans3_1d(H)
    cut_c, cut_d = float((x[a - 1] + x[a]) / 2), float((x[b - 1] + x[b]) / 2)
    f4 = {t: round(float(np.percentile([h for h, r in zip(H, runs) if r['task'] == t], 95)), 4) for t in TASKS}
    res['xai'] = {'lime_runs': len(runs), 'lime_cut_concentrated': round(cut_c, 4), 'lime_cut_dispersed': round(cut_d, 4),
                  'flag4_cut': f4, 'global_top5': {t: v[:5] for t, v in top30.items()}}
    # ── website: Code.gs with the three data-dependent settings replaced
    src = open(os.path.join(ROOT, 'Code.gs'), encoding='utf-8').read()
    i = src.index('  var FLAG3_GLOBAL_SHAP_TOP30 = {'); j = src.index('};', i) + 2
    src = src[:i] + '  var FLAG3_GLOBAL_SHAP_TOP30 = ' + json.dumps(top30, ensure_ascii=False) + ';' + src[j:]
    src = re.sub(r'var FLAG4_ENTROPY_CUT = \{[^}]*\};', 'var FLAG4_ENTROPY_CUT = ' + json.dumps(f4) + ';', src, count=1)
    src = re.sub(r'var LIME_ENTROPY_CUT_CONCENTRATED = [0-9.]+;', f'var LIME_ENTROPY_CUT_CONCENTRATED = {cut_c:.4f};', src, count=1)
    src = re.sub(r'var LIME_ENTROPY_CUT_DISPERSED\s*= [0-9.]+;', f'var LIME_ENTROPY_CUT_DISPERSED = {cut_d:.4f};', src, count=1)
    code = os.path.join(OUT, 'Code_synthetic.gs'); open(code, 'w', encoding='utf-8').write(src)
    sys.path.insert(0, os.path.join(EXP, 'llm1000'))
    from run_llm1000 import stored_features
    steps = []
    for r in runs:
        w = np.array(r['weights'])
        steps.append({'id': f"up|{r['stay_id']}|{r['task']}", 'fn': 'doPost', 'args': [{
            'action': 'setTopFeatures', 'task': r['task'], 'xaiMethod': 'LIME', 'patientId': r['stay_id'],
            'topFeatures': stored_features(w, NAMES, 10), 'allTopFeatures': stored_features(w, NAMES, 20),
            'prediction': int(r['probability'] >= 0.5), 'probability': r['probability']}]})
    for p in test_p:
        for t in TASKS:
            steps.append({'id': f'explain|{p}|{t}', 'fn': 'runExplanation', 'args': ['', '0', 'doctor', 'LIME', p, t]})
        steps.append({'id': f'flags|{p}', 'fn': 'checkErrorFlags', 'args': [p]})
    sp, op = os.path.join(OUT, 'steps.json'), os.path.join(OUT, 'website_results.jsonl')
    json.dump(steps, open(sp, 'w', encoding='utf-8'), ensure_ascii=False)
    if not data:  # one patient's upload (5 tasks): the format the website accepts from any model / XAI
        ex = [s['args'][0] for s in steps if s['fn'] == 'doPost' and s['args'][0]['patientId'] == test_p[0]]
        json.dump(ex, open(os.path.join(DATA_DIR, 'example_upload_LIME.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    subprocess.run([NODE, os.path.join(EXP, 'upload_interface_check', 'harness_upload.js'), sp, op], check=True,
                   env=dict(os.environ, CODE_GS=code))
    R = [r for r in map(json.loads, open(op, encoding='utf-8')) if r['id'] != '__store__']
    errs = [r['id'] for r in R if r.get('error')]
    pairs = [r for r in R if r['fn'] == 'runExplanation' and len(r['payloads']) == 2]
    flags = {}
    for r in R:
        if r['fn'] == 'checkErrorFlags':
            for f in r['returned']['flags']:
                flags[f['type']] = flags.get(f['type'], 0) + 1
    conc = {}
    for r in pairs:
        c = r['returned']['limeUncertainty']['concentration']; conc[c] = conc.get(c, 0) + 1
    res['website'] = {'steps': len(steps), 'errors': errs, 'prompt_pairs': len(pairs), 'flags_by_type': flags,
                      'lime_concentration_in_prompts': conc,
                      'family_prompts_without_probability': sum(not re.search(r'predicted probability: \d', r['payloads'][1]['messages'][1]['content']) for r in pairs)}
    # ── LLM (mock by default) and scoring with the study's lexicons
    narr = []
    if n_llm:
        import run_llm1000 as RL
        key = RL.api_key()
        for r in pairs[:n_llm]:
            for view, body in zip(('doctor', 'family'), r['payloads']):
                o = RL.send(body, key); narr.append({'id': r['id'], 'view': view, 'mock': False, 'text': o['text'], 'error': o['error']})
    else:
        for r in pairs:
            u = r['payloads'][0]['messages'][1]['content']
            feats = re.findall(r'^\d+\. (.+?) [↑↓]', u, re.M)[:3]
            for view in ('doctor', 'family'):
                narr.append({'id': r['id'], 'view': view, 'mock': True, 'error': None,
                             'text': f'[MOCK, not an LLM output] The model suggests a risk that may be influenced by {", ".join(feats)}. '
                                     'These factors could be relevant, but the result should be interpreted with the care team.'})
    import textstat
    ok = [n for n in narr if not n['error'] and n['text']]
    res['scoring'] = {'mock_narratives': not bool(n_llm), 'n': len(ok),
                      'share_with_absolute_term': round(sum(bool(LX.count_absolute(n['text'])) for n in ok) / max(len(ok), 1), 3),
                      'share_with_hedge': round(sum(bool(LX.count_hedge(n['text'])) for n in ok) / max(len(ok), 1), 3),
                      'smog_mean': round(float(np.mean([textstat.smog_index(n['text']) for n in ok])), 2) if ok else None}
    json.dump(narr, open(os.path.join(OUT, 'narratives.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main(int(sys.argv[sys.argv.index('--llm') + 1]) if '--llm' in sys.argv else 0,
         sys.argv[sys.argv.index('--data') + 1] if '--data' in sys.argv else None)
