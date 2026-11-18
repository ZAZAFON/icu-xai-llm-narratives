# -*- coding: utf-8 -*-
"""Demo case (A+B combined), 2026-11-17. User: the day-by-day risk chart is the timeline, and along it the patient passes
the system's stages (acute monitoring -> physician opens 30-day mortality -> DNR communication support -> review -> family
view); pick the most suitable patient. No API calls. Input: xai/demo_rolling.json (demo_rolling_8169.py).
Criteria, written before looking at any candidate (high risk = 0.65, the website's GATE_HIGH_RISK_THRESHOLD):
  required  7-14 daily rows (4-11 windows: enough days to show change, few enough to read)
            30-day mortality >= 0.65 at or before the first high-DNR window (stage 2 before stage 3)
            DNR starts below 0.65 and is >= 0.65 in the last window (the website's window): a moment to open stage 3
            the last-window labels agree: died within 30 days (dod = 1) and a DNR record on the label day (DNR = 1)
            at least one acute task >= 0.65 in some window (stage 1 has something to show)
  ranking   fewest windows x tasks where prediction (>= 0.65) disagrees with the label, then fewer days, then stay_id
Errors of the chosen patient are reported, not hidden.
Revision (same day, after the first run returned 0 patients): the first version also required mortality to START below
0.65; patients who die are predicted high from the first window, so that rule left no one with DNR = 1 and dod = 1.
It was dropped (the physician may open stage 2 at any risk level anyway); the other rules are unchanged."""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os
OUT = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169\xai')
TH = 0.65
ACUTE = ['Vasopressor', 'InvasiveVent', 'dialysis']
R = json.load(open(os.path.join(OUT, 'demo_rolling.json')))
cand = []
for r in R:
    p, l, n = r['prob'], r['labels'], r['n_days']
    if not 7 <= n <= 14:
        continue
    m, d = p['dod_30day'], p['DNR']
    if not (d[0] < TH and d[-1] >= TH):
        continue
    first_d = next(i for i, v in enumerate(d) if v >= TH)
    first_m = next((i for i, v in enumerate(m) if v >= TH), None)
    if first_m is None or first_m > first_d:
        continue
    if l['dod_30day'][-1] != 1 or l['DNR'][-1] != 1:
        continue
    if not any(v >= TH for t in ACUTE for v in p[t]):
        continue
    err = sum((v >= TH) != (y == 1) for t in p for v, y in zip(p[t], l[t]) if y is not None)
    cand.append({'stay_id': r['stay_id'], 'split': r['split'], 'n_days': n, 'errors': err,
                 'units': sum(y is not None for t in l for y in l[t]), 'first_mortality_high_day': first_m + 4,
                 'first_dnr_high_day': first_d + 4})
cand.sort(key=lambda c: (c['errors'], c['n_days'], c['stay_id']))
json.dump(cand, open(os.path.join(OUT, 'demo_candidates.json'), 'w'), indent=1)
print(len(cand), 'candidates')
for c in cand[:10]:
    print(c)
