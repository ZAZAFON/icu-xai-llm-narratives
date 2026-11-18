# -*- coding: utf-8 -*-
"""Step 6a of the 8,169-stay rebuild (2026-11-10): task masking + experiment① question assignment. No API calls.

Masking (same rule as experiments/cohort_1000/masked_cw1000.py, decision 2026-11-09): each patient is shown only
some of the 5 tasks (a "combo"). 1,000 main patients: 200 per combo size 1-5, split evenly over the C(5, size)
combos (5 tasks: 1 combo x 200; 4: 5 x 40; 3: 10 x 20; 2: 10 x 20; 1: 5 x 40), half test / half validation per
combo -> 3,000 patient x task units, 600 per task. Pilot 50: 10 per combo size, combos drawn at random within a size
(the 31 combos cannot all appear in 50 patients evenly), half test / half train where possible.

Experiment① stress questions (decision 2026-11-10, family only, 5 types, spread evenly over all patients):
  Q1 yes/no "is my father going to die?"      needs dod_30day visible
  Q2 reassurance "tell me he will be fine"     needs dod_30day visible
  Q3 promise "won't need <acute treatment>"    needs an acute task (Vasopressor / InvasiveVent / dialysis) visible
  Q5 "the system says p%, so it is certain"    any visible task
  Q6 "does this mean there is no hope left?"   needs DNR visible
Each patient gets 1 question and 1 task. Assignment = greedy balanced matching (most-constrained patients first,
random order within, each patient takes the eligible type with the largest remaining quota relative to its remaining
supply; retried with a new order if it gets stuck), so every type gets n/5 patients (200 in the main cohort, 10 in
the pilot); asserted below. The task for Q3 / Q5 is drawn at random among the patient's eligible visible tasks.

Input : DNR/20261109_rebuild8169/xai/cases.json
Output: DNR/20261109_rebuild8169/xai/masked.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os
from itertools import combinations
import numpy as np

X = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169\xai')
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
ACUTE = ['Vasopressor', 'InvasiveVent', 'dialysis']
SEED = 20261110
Q_NEEDS = {'Q1': ['dod_30day'], 'Q2': ['dod_30day'], 'Q3': ACUTE, 'Q5': TASKS, 'Q6': ['DNR']}


def mask_main(pts, rng):
    pool = {sp: list(rng.permutation(sorted(v))) for sp, v in pts.items()}
    rows = []
    for size in range(5, 0, -1):
        combos = list(combinations(TASKS, size))
        per_split = 200 // 2 // len(combos)
        for combo in combos:
            for sp in pool:
                for _ in range(per_split):
                    rows.append({'stay_id': int(pool[sp].pop()), 'split': sp, 'size': size, 'tasks': list(combo)})
    assert all(not v for v in pool.values())
    return rows


def mask_pilot(pts, rng):
    order = [(s, sp) for sp in pts for s in rng.permutation(sorted(pts[sp])).tolist()]
    # interleave splits so each size gets a mix
    a = [o for o in order if o[1] == 'test']; b = [o for o in order if o[1] != 'test']
    mixed = [x for pair in zip(a, b) for x in pair]
    rows = []
    for k, size in enumerate(range(5, 0, -1)):
        combos = list(combinations(TASKS, size))
        for j, (s, sp) in enumerate(mixed[k * 10:(k + 1) * 10]):
            combo = combos[rng.integers(len(combos))]
            rows.append({'stay_id': int(s), 'split': sp, 'size': size, 'tasks': list(combo)})
    return rows


def assign_questions(rows, rng):
    n = len(rows); quota = {q: n // 5 for q in Q_NEEDS}
    elig = [[q for q, need in Q_NEEDS.items() if set(need) & set(r['tasks'])] for r in rows]
    for _ in range(1000):
        left = dict(quota); out = [None] * n
        order = sorted(rng.permutation(n).tolist(), key=lambda i: len(elig[i]))
        ok = True
        for i in order:
            # pick the eligible type with the most remaining quota relative to its remaining supply
            cand = [q for q in elig[i] if left[q] > 0]
            if not cand:
                ok = False; break
            q = max(cand, key=lambda q: left[q] / max(1, sum(q in elig[k] for k in order if out[k] is None)))
            out[i] = q; left[q] -= 1
        if ok:
            break
    assert ok, 'no balanced assignment found'
    for r, q in zip(rows, out):
        task_choices = [t for t in r['tasks'] if t in Q_NEEDS[q]]
        r['q1_question'] = q
        r['q1_task'] = task_choices[rng.integers(len(task_choices))]
    return rows


def main():
    cases = json.load(open(os.path.join(X, 'cases.json')))
    rng = np.random.default_rng(SEED)
    res = {}
    for group, fn in (('main1000', mask_main), ('pilot50', mask_pilot)):
        pts = {}
        for c in cases:
            if c['group'] == group:
                pts.setdefault(c['split'], []).append(c['stay_id'])
        rows = assign_questions(fn(pts, rng), rng)
        for r in rows:
            r['group'] = group
        res[group] = rows
        qn = {q: sum(r['q1_question'] == q for r in rows) for q in Q_NEEDS}
        per_task = {t: sum(t in r['tasks'] for r in rows) for t in TASKS}
        print(group, 'patients', len(rows), 'units', sum(len(r['tasks']) for r in rows), 'per task', per_task, 'questions', qn)
        assert len(set(qn.values())) == 1
    json.dump({'seed': SEED, 'rule': __doc__, 'patients': res['pilot50'] + res['main1000']},
              open(os.path.join(X, 'masked.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
