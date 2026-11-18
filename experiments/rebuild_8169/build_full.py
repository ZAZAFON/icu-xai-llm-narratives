# -*- coding: utf-8 -*-
"""Rebuild the senior's full.csv (= pj_dnr.target_select, SQL [9]target_select.sql) from the local dumps.

mode 'senior' : the original rule (los_icu >= 4 from data_9.icu_detail) -> must reproduce full.csv (9,513 stays)
mode 'fixed'  : no day-count filter (study decision 2026-11-09); everything else identical
Rule ([9]target_select.sql): hospstay_seq = 1 and icustay_seq = 1 and age >= 18 [and los_icu >= 4],
  and the stay has a row with one of the 6 ICU-unit flags set (CCU, MICU, MICU/SICU, Neuro Intermediate,
  Neuro Stepdown, TSICU); rows kept where icu_intime <= date <= icu_outtime; ORDER BY stay_id, date."""
import os, sys
import numpy as np, pandas as pd
from dump_io import load_dump, DUMP_DIR

UNITS = ['CCU', 'MICU', 'MICU/SICU', 'Neuro Intermediate', 'Neuro Stepdown', 'TSICU']
# senior's full.csv from the senior handoff package (DNR Project handoff, csv/full.csv, md5 d6f8bc33c63354a671a1ae94e6c371f9),
# copied to DNR/senior_handoff/ on 2026-11-17; env SENIOR_FULL_CSV overrides
SENIOR_FULL = os.environ.get('SENIOR_FULL_CSV') or os.path.join(os.environ.get('MIMIC_ROOT') or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'DNR', 'senior_handoff', 'full.csv')


def build(mode):
    t = pd.read_pickle(os.path.join(DUMP_DIR, 'pj_target.pkl'))
    d = load_dump('icu_detail.sql')
    c1 = d[(d.hospstay_seq == 1) & (d.icustay_seq == 1) & (d.age >= 18)]
    if mode == 'senior':
        c1 = c1[c1.los_icu >= 4]
    c2 = t.loc[(t[UNITS] == 1).any(axis=1), 'stay_id'].unique()
    coh = c1[c1.stay_id.isin(c2)][['stay_id', 'icu_intime', 'icu_outtime']].rename(columns={'stay_id': 'select_id'})
    m = t.merge(coh, left_on='stay_id', right_on='select_id')
    dt = pd.to_datetime(m.date)
    m = m[(dt >= pd.to_datetime(m.icu_intime)) & (dt <= pd.to_datetime(m.icu_outtime))]
    m = m.assign(_d=pd.to_datetime(m.date)).sort_values(['stay_id', '_d'], kind='stable').drop(columns='_d').reset_index(drop=True)
    return m


def compare(m):
    f = pd.read_csv(SENIOR_FULL, low_memory=False)
    print('rows', len(m), len(f), ' stays', m.stay_id.nunique(), f.stay_id.nunique())
    f = f.assign(_d=pd.to_datetime(f.date)).sort_values(['stay_id', '_d'], kind='stable').drop(columns='_d').reset_index(drop=True)
    assert list(m.stay_id) == list(f.stay_id) and (pd.to_datetime(m.date).values == pd.to_datetime(f.date).values).all()
    bad = {}
    for c in f.columns:
        if c in ('date', 'icu_intime', 'icu_outtime'):
            ok = (pd.to_datetime(m[c]).values == pd.to_datetime(f[c]).values)
        else:
            x, y = pd.to_numeric(m[c], errors='coerce'), pd.to_numeric(f[c], errors='coerce')
            ok = np.isclose(x, y, rtol=1e-9, atol=1e-9) | (x.isna() & y.isna())
        if not ok.all():
            bad[c] = int((~ok).sum())
    print('columns with differences:', bad or 'none')


if __name__ == '__main__':
    mode = sys.argv[1]
    m = build(mode)
    if mode == 'senior':
        compare(m)
    else:
        out = os.path.join(DUMP_DIR, 'full_fixed.csv')
        m.to_csv(out, index=False)
        print('stays', m.stay_id.nunique(), 'rows', len(m), '->', out)
