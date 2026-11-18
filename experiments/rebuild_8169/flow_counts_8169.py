# -*- coding: utf-8 -*-
"""Counts for the lower half of the cohort flowchart on the rebuilt 8,169-patient data (2026-11-11).

Same quantities as experiments/cohort_1000/flow_counts.py (the 2026-11-04 flowchart), but read from the
files the rebuild actually produced, so the figure matches the models and the 1,000-patient draw:
  - full_step2.csv            -> patients and 3-day windows (days - 3 per patient)
  - data/sample/*_{task}.npy  -> per task and split: windows, positives, patients (after the sample selection)
  - xai/cases.json            -> pilot 50 and the 1,000 patients (drawn by xai_8169.py draw)
Output: DNR/20261109_rebuild8169/xai/flow_counts.json (aggregate counts only)."""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os
import numpy as np
import pandas as pd

BASE = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169')
SAMPLE = os.path.join(BASE, 'data', 'sample')
TASKS = ['DNR', 'dod_30day', 'Vasopressor', 'InvasiveVent', 'dialysis']
SPLITS = ['train', 'validation', 'test']
WINDOW = 3


def main():
    df = pd.read_csv(os.path.join(BASE, 'full_step2.csv'), usecols=['stay_id'])
    days = df.groupby('stay_id').size()
    res = {'patients_full_step2': int(days.size), 'patients_days_ge_4': int((days > WINDOW).sum()),
           'windows_3day_all': int((days[days > WINDOW] - WINDOW).sum())}
    where = {}
    for t in TASKS:
        d = {}
        for sp in SPLITS:
            y = np.load(os.path.join(SAMPLE, f'{sp}_Y_{t}.npy'), allow_pickle=True).astype(float).ravel()
            s = np.load(os.path.join(SAMPLE, f'{sp}_stay_ids_{t}.npy'), allow_pickle=True).ravel()
            d[sp] = {'windows': int(len(y)), 'pos': int(y.sum()), 'patients': int(len(set(s.tolist())))}
            for sid in set(s.tolist()):
                where.setdefault(int(sid), {}).setdefault(t, set()).add(sp)
        d['all'] = {'windows': sum(d[sp]['windows'] for sp in SPLITS), 'pos': sum(d[sp]['pos'] for sp in SPLITS),
                    'patients': len({sid for sid, v in where.items() if t in v})}
        res[t] = d
    res['patients_with_any_sample'] = len(where)
    res['patients_all5_tasks'] = sum(1 for v in where.values() if len(v) == 5)
    for sp in SPLITS:
        res[f'pool_{sp}_only_all5'] = sum(1 for v in where.values() if len(v) == 5 and all(x == {sp} for x in v.values()))
    res['patients_in_more_than_one_split'] = sum(1 for v in where.values() if len(set().union(*v.values())) > 1)
    res['patients_one_split_not_all5'] = sum(1 for v in where.values() if len(set().union(*v.values())) == 1 and len(v) < 5)
    cases = json.load(open(os.path.join(BASE, 'xai', 'cases.json'), encoding='utf-8'))
    cases = cases['cases'] if isinstance(cases, dict) and 'cases' in cases else cases
    for g in ('pilot50', 'main1000'):
        for sp in SPLITS:
            n = sum(1 for c in cases if c['group'] == g and c['split'] == sp)
            if n:
                res[f'{g}_{sp}'] = n
    json.dump(res, open(os.path.join(BASE, 'xai', 'flow_counts.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
