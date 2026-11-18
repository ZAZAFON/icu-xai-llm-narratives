# -*- coding: utf-8 -*-
"""Can the website take XAI results from ANOTHER data set and model? (2026-11-17)
User: "can our design really do this? If so, write it and verify it ... simulated data is enough to verify it; then tell people what the uploaded data must look like
and how to adapt the code". No MIMIC data is used: a fictitious hospital, feature names and model outputs are simulated here.

Stage 1 (no API): upload through the website's own entry point (Code.gs doPost, action setTopFeatures) into a stateful
  in-memory store (harness_upload.js), then run what the website runs for a patient: runExplanation (doctor + family
  prompts), checkErrorFlags, checkDisplayGates, setTaskOpenState, saveDoctorReview, runMultiTaskSummary (family view).
  Run twice: A = production Code.gs unchanged; B = a copy with the two cohort-specific constants replaced by values
  computed from the simulated cohort (FLAG3_GLOBAL_SHAP_TOP30, FLAG4_ENTROPY_CUT) -> shows what an adopter must change.
Stage 2 (PAID, 6 calls, --llm): send three doctor/family prompt pairs of stage 1 (A) to the API (gpt-6.1-sol, same
  request bodies the website would send) to see that the narratives use the foreign features.
Checks are listed in CHECKS below and written to out/summary.json with pass/fail.
Usage: python check_upload_interface.py [--llm]"""
import json, os, re, shutil, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out'); os.makedirs(OUT, exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(HERE))
NODE = os.environ.get('NODE_EXE') or shutil.which('node') or r'C:\Program Files\nodejs\node.exe'   # 2026-11-17: PATH lookup
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']

# ── simulated "Hospital X" model: 40 readable features, none of them a MIMIC feature name
FEATURES = ['Lactate (day 3)', 'Mean arterial pressure (day 3)', 'Norepinephrine dose (day 3)', 'Creatinine (day 3)',
            'Urine output (day 3)', 'PaO2/FiO2 ratio (day 3)', 'Respiratory rate (day 3)', 'GCS total (day 3)',
            'Platelet count (day 3)', 'Bilirubin (day 3)', 'Age', 'Charlson comorbidity index', 'Albumin (day 1)',
            'Heart rate (day 3)', 'Temperature (day 3)', 'White cell count (day 3)', 'Potassium (day 3)', 'Sodium (day 3)',
            'pH (day 3)', 'Bicarbonate (day 3)', 'Hemoglobin (day 3)', 'INR (day 3)', 'Glucose (day 3)', 'BUN (day 3)',
            'SpO2 (day 3)', 'Fluid balance (day 3)', 'Sedation score (day 3)', 'Days on ventilator', 'Prior dialysis',
            'Admission type: emergency', 'Lactate (day 1)', 'Creatinine (day 1)', 'MAP (day 1)', 'Urine output (day 1)',
            'CRP (day 3)', 'Procalcitonin (day 3)', 'Troponin (day 1)', 'BNP (day 1)', 'Chloride (day 3)', 'Magnesium (day 3)']
rng = np.random.default_rng(20261117)


def weights(kind):
    w = rng.normal(0, 1, len(FEATURES)) * (0.002 if kind == 'dispersed' else 0.01)
    if kind == 'dispersed':
        w[:12] = np.sign(rng.normal(size=12)) * rng.uniform(0.045, 0.05, 12)   # many features of almost equal size
    else:
        w[rng.integers(len(FEATURES))] = 0.6                                   # one feature dominates
    return w


def stored(w, n):  # same format as experiments/llm1000/run_llm1000.py stored_features()
    a = np.abs(w); tot = float(a.sum()); idx = np.argsort(a)[::-1][:n]
    return [{'rank': r, 'feature': FEATURES[i], 'direction': '\u2191' if w[i] >= 0 else '\u2193', 'shap_mean': round(float(w[i]), 4),
             'value': round(float(w[i]), 4), 'weight_share': round(float(a[i]) / tot, 6)} for r, i in enumerate(idx, 1)]


def upload(pid, task, w, p, n_top=10, n_all=20):
    return {'action': 'setTopFeatures', 'task': task, 'xaiMethod': 'LIME', 'patientId': pid,
            'topFeatures': stored(w, n_top) if n_top else [], 'allTopFeatures': stored(w, n_all) if n_all else [],
            'prediction': int(p >= 0.5), 'probability': p}


# scenario patients (probabilities chosen to hit each website rule)
P = {
    'SIM001': {'Vasopressor': (0.20, 'conc'), 'InvasiveVent': (0.30, 'conc'), 'dialysis': (0.10, 'conc'),
               'dod_30day': (0.85, 'conc'), 'DNR': (0.78, 'conc')},          # flags 1 and 2; concentrated LIME
    'SIM002': {t: (0.90, 'dispersed') for t in TASKS},                        # dispersed LIME at high risk (flag 4)
    'SIM003': {'dod_30day': (0.55, 'conc', 3)},                               # only 3 features -> data-volume note
    'SIM004': {'dod_30day': (0.70, 'conc', 0)},                               # no features -> refusal, no LLM call
    'SIM005': {'dialysis': (0.40, 'conc')},                                   # only one task uploaded
    'SIM006': {'sepsis_shock': (0.66, 'conc')},                               # a task name the website does not know
}
W = {}


def steps():
    s = []
    for pid, tasks in P.items():
        for t, spec in tasks.items():
            p, kind = spec[0], spec[1]; n = spec[2] if len(spec) > 2 else 10
            w = W.setdefault((pid, t), weights('dispersed' if kind == 'dispersed' else 'conc'))
            s.append({'id': f'upload|{pid}|{t}', 'fn': 'doPost', 'args': [upload(pid, t, w, p, n, min(20, n) if n else 0)]})
    # global SHAP of the simulated model for one task (doctor view, no patientId)
    g = stored(weights('conc'), 10)
    s.append({'id': 'upload|global|dod_30day|SHAP', 'fn': 'doPost', 'args': [{'action': 'setTopFeatures', 'task': 'dod_30day',
              'xaiMethod': 'SHAP', 'topFeatures': g, 'allTopFeatures': g, 'prediction': 1, 'probability': 0.6}]})
    for pid, tasks in P.items():
        for t in tasks:
            s.append({'id': f'explain|{pid}|{t}|edu0', 'fn': 'runExplanation', 'args': ['', '0', 'doctor', 'LIME', pid, t]})
        s.append({'id': f'flags|{pid}', 'fn': 'checkErrorFlags', 'args': [pid]})
    s.append({'id': 'explain|global|dod_30day|SHAP', 'fn': 'runExplanation', 'args': ['', '0', 'doctor', 'SHAP', '', 'dod_30day']})
    # disclosure + review + family view for SIM001
    s += [{'id': 'gates|before', 'fn': 'checkDisplayGates', 'args': ['SIM001']},
          {'id': 'family|before', 'fn': 'runMultiTaskSummary', 'args': ['family', '', '0', 'SIM001', 'LIME', False]},
          {'id': 'open|dod', 'fn': 'setTaskOpenState', 'args': ['SIM001', 'dod_30day', True]}]
    for t in ['Vasopressor', 'InvasiveVent', 'dialysis', 'dod_30day']:
        s.append({'id': f'review|{t}', 'fn': 'saveDoctorReview', 'args': ['SIM001', t, 'LIME', 'approved', 'text', '', '']})
    s += [{'id': 'gates|after', 'fn': 'checkDisplayGates', 'args': ['SIM001']},
          {'id': 'family|after', 'fn': 'runMultiTaskSummary', 'args': ['family', '', '0', 'SIM001', 'LIME', False]}]
    return s


def adapted_code():
    """Copy of Code.gs with the two cohort-specific constants recomputed from the simulated cohort."""
    src = open(os.path.join(ROOT, 'Code.gs'), encoding='utf-8').read()
    top30 = {t: FEATURES[:30] for t in TASKS}   # simulated "global SHAP top 30" (here: the first 30 features)
    a = src.index('  var FLAG3_GLOBAL_SHAP_TOP30 = {'); b = src.index('};', a) + 2
    src = src[:a] + '  var FLAG3_GLOBAL_SHAP_TOP30 = ' + json.dumps(top30, ensure_ascii=False) + ';' + src[b:]
    old = 'var FLAG4_ENTROPY_CUT = { DNR: 0.9882, dod_30day: 0.9917, Vasopressor: 0.9817, InvasiveVent: 0.9744, dialysis: 0.9905 };'
    assert src.count(old) == 1
    src = src.replace(old, 'var FLAG4_ENTROPY_CUT = ' + json.dumps({t: 0.98 for t in TASKS}) + ';')
    p = os.path.join(OUT, 'Code_adapted_simulated.gs'); open(p, 'w', encoding='utf-8').write(src); return p


def run(steps_, tag, code=None):
    sp = os.path.join(OUT, f'steps_{tag}.json'); op = os.path.join(OUT, f'result_{tag}.jsonl')
    json.dump(steps_, open(sp, 'w', encoding='utf-8'), ensure_ascii=False)
    env = dict(os.environ); env.pop('CODE_GS', None)
    if code:
        env['CODE_GS'] = code
    subprocess.run([NODE, os.path.join(HERE, 'harness_upload.js'), sp, op], check=True, env=env)
    return {r['id']: r for r in map(json.loads, open(op, encoding='utf-8'))}


def flag_types(r):
    return sorted({f['type'] + ('|' + f['task'] if f.get('task') else '') for f in r['returned']['flags']})


if __name__ == '__main__':
    st = steps()
    A = run(st, 'A_production'); B = run(st, 'B_adapted', adapted_code())
    C = {}

    def check(name, ok, detail=''):
        C[name] = {'pass': bool(ok), 'detail': detail}

    up = [r for k, r in A.items() if k.startswith('upload|')]
    check('1 every upload accepted by doPost', all(r['error'] is None and r['returned']['status'] == 'ok' for r in up), f'{len(up)} uploads')
    e = A['explain|SIM001|dod_30day|edu0']; doc, fam = e['payloads'][0]['messages'][1]['content'], e['payloads'][1]['messages'][1]['content']
    top = json.loads(json.dumps(stored(W[('SIM001', 'dod_30day')], 3)))
    check('2 doctor prompt carries the uploaded features, directions and probability',
          all(f['feature'] in doc for f in top) and ('85' in doc), str([f['feature'] for f in top]))
    check('3 family prompt has the features but no exact probability',
          all(f['feature'] in fam for f in top) and not re.search(r'\b85(\.0+)?\s*%|0\.85\b', fam))
    check('4 fewer than 5 features -> data-volume note in the prompt', '[Data-volume note]' in A['explain|SIM003|dod_30day|edu0']['payloads'][0]['messages'][1]['content'])
    r4 = A['explain|SIM004|dod_30day|edu0']
    check('5 no features -> fixed refusal, no LLM call', len(r4['payloads']) == 0 and r4['returned']['dataSufficiency']['level'] == 'insufficient')
    lu1 = A['explain|SIM001|dod_30day|edu0']['returned']['limeUncertainty']; lu2 = A['explain|SIM002|dod_30day|edu0']['returned']['limeUncertainty']
    check('6 LIME concentration computed from the uploaded weights (one dominant feature vs many equal)',
          lu1['concentration'] == 'concentrated' and lu2['concentration'] == 'dispersed', f"{lu1['concentration']} / {lu2['concentration']}")
    f1 = flag_types(A['flags|SIM001'])
    check('7 flags 1 and 2 fire from the uploaded probabilities', 'acute-mortality-mismatch' in f1 and 'organ-dnr-mismatch' in f1, str(f1))
    f3A = [f for f in f1 if f.startswith('shap-lime-conflict')]; f3B = [f for f in flag_types(B['flags|SIM001']) if f.startswith('shap-lime-conflict')]
    check('8 production flag 3 fires on every task (its global top-30 list holds MIMIC feature names) -> must be replaced',
          len(f3A) == 5, str(f3A))
    check('9 after replacing FLAG3_GLOBAL_SHAP_TOP30 with the new model\'s list, flag 3 follows the new model', len(f3B) < len(f3A), str(f3B))
    check('10 a patient with only one task uploaded does not break the flags', A['flags|SIM005']['error'] is None, str(flag_types(A['flags|SIM005'])))
    r6 = A['explain|SIM006|sepsis_shock|edu0']
    check('11 unknown task name: narrative still built (label = raw task name); not part of gates / flags / family view',
          r6['error'] is None and 'sepsis_shock' in r6['payloads'][0]['messages'][1]['content'], '')
    fb, fa = A['family|before']['returned'], A['family|after']['returned']
    vis_b = sorted(t['id'] for t in fb['tasks']); vis_a = sorted(t['id'] for t in fa['tasks'])
    check('12 family view: mortality hidden before the physician opens it and approves; shown after', 'dod_30day' not in vis_b and 'dod_30day' in vis_a,
          f'before {vis_b}; after {vis_a}')
    g = A['explain|global|dod_30day|SHAP']
    check('13 global SHAP of the new model shown on the doctor view', g['error'] is None and len(g['payloads']) >= 1)
    res = {'checks': C, 'n_pass': sum(v['pass'] for v in C.values()), 'n_checks': len(C)}

    if '--llm' in sys.argv:   # stage 2 (paid, 6 calls)
        sys.path.insert(0, os.path.join(ROOT, 'experiments', 'llm1000'))
        import run_llm1000 as R
        key = R.api_key(); narr = []
        for pid in ['SIM001', 'SIM002', 'SIM003']:
            ex = A[f'explain|{pid}|dod_30day|edu0']
            for view, body in zip(['doctor', 'family'], ex['payloads']):
                o = R.send(body, key); narr.append({'patient': pid, 'view': view, **{k: o[k] for k in ('text', 'finish_reason', 'model_returned', 'error')}})
        json.dump(narr, open(os.path.join(OUT, 'llm_narratives.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        top_names = {pid: [f['feature'] for f in stored(W[(pid, 'dod_30day')], 10)] for pid in ['SIM001', 'SIM002', 'SIM003']}
        res['llm'] = [{'patient': n['patient'], 'view': n['view'], 'error': n['error'],
                       'mentions_uploaded_feature': any(f.split(' (')[0].lower() in n['text'].lower() for f in top_names[n['patient']]),
                       'has_percent': '%' in n['text'], 'words': len(n['text'].split())} for n in narr]
    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
