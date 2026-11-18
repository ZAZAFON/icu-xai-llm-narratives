# -*- coding: utf-8 -*-
"""Demo case, version 2 (2026-11-17). The user's intended flow (not ICU-specific; ICU is only the data we have):
early on the acute tasks are all fine -> over the days the patient deteriorates (an acute task becomes high) -> the
physician opens 30-day mortality -> deterioration + high mortality -> the physician opens DNR communication support.
No API calls. Input: xai/demo_rolling.json (demo_rolling_8169.py). High risk = 0.65 (website threshold).
Tiers, all written before running (the first tier with any patient is used; nothing is changed after looking):
  Tier 1 (the full story, with the actual course agreeing)
    a. first window: all three acute tasks < 0.65 and 30-day mortality < 0.65 and DNR < 0.65
    b. order of first high windows: acute (any of the three) <= mortality <= DNR, all reached by the last window
    c. last window: mortality >= 0.65 and DNR >= 0.65 (the website shows the last window)
    d. actual course: the acute task that became high was actually needed (label 1) on some later day;
       died within 30 days; a DNR record by the last window
  Tier 2 = Tier 1 without d (the predicted story only; disagreements with the actual course are reported)
  Tier 3 = Tier 2 with a. relaxed to "acute tasks < 0.65 in the first window" (mortality/DNR may already be high)
  Length: 7-21 daily rows. Ranking within a tier: fewest windows x tasks where (prob >= 0.65) != label, then fewer days.
Output: xai/demo_candidates_v2.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os
OUT = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169\xai')
TH = 0.65
ACUTE = ['Vasopressor', 'InvasiveVent', 'dialysis']


def first_high(v):
    return next((i for i, x in enumerate(v) if x >= TH), None)


def check(r, tier):
    p, l = r['prob'], r['labels']
    if not 7 <= r['n_days'] <= 21:
        return None
    if any(p[t][0] >= TH for t in ACUTE):
        return None
    if tier < 3 and (p['dod_30day'][0] >= TH or p['DNR'][0] >= TH):
        return None
    fa = [first_high(p[t]) for t in ACUTE]
    fa_i = min((x for x in fa if x is not None), default=None)
    fm, fd = first_high(p['dod_30day']), first_high(p['DNR'])
    if fa_i is None or fm is None or fd is None or not (fa_i <= fm <= fd):
        return None
    if p['dod_30day'][-1] < TH or p['DNR'][-1] < TH:
        return None
    if tier == 1:
        ok_acute = any(fa[j] is not None and any(y == 1 for y in l[t][fa[j]:]) for j, t in enumerate(ACUTE))
        if not (ok_acute and l['dod_30day'][-1] == 1 and l['DNR'][-1] == 1):
            return None
    err = sum((v >= TH) != (y == 1) for t in p for v, y in zip(p[t], l[t]) if y is not None)
    return {'stay_id': r['stay_id'], 'split': r['split'], 'n_days': r['n_days'], 'tier': tier, 'errors': err,
            'units': sum(y is not None for t in l for y in l[t]),
            'day_acute_high': fa_i + 4, 'day_mortality_high': fm + 4, 'day_dnr_high': fd + 4}


R = json.load(open(os.path.join(OUT, 'demo_rolling.json')))
res = {}
for tier in (1, 2, 3):
    c = [x for x in (check(r, tier) for r in R) if x]
    c.sort(key=lambda x: (x['errors'], x['n_days'], x['stay_id']))
    res[tier] = c
    print('tier', tier, len(c))
json.dump(res, open(os.path.join(OUT, 'demo_candidates_v2.json'), 'w'), indent=1)
use = next((t for t in (1, 2, 3) if res[t]), None)
print('use tier', use)
for x in (res[use] if use else [])[:8]:
    print(x)
