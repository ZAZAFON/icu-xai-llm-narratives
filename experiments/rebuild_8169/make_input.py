# -*- coding: utf-8 -*-
"""Build the 8,169-stay input for the senior's preprocessing ([1] Create_label onward). Decision 2026-11-09.

Cohort : full_fixed.csv (build_full.py fixed: first hospitalization + first ICU, age >= 18, 6 ICU units,
         rows inside the ICU stay) restricted to stays with >= 4 daily rows. No 72-hour step.
DNR    : the column `dnr` (originally: the patient EVER had a chartevents value LIKE '%DNR%', any admission,
         1 on every day) is replaced by: 1 from the calendar day of the first chartevents value LIKE '%DNR%'
         recorded under THIS stay_id, 0 before that day and 0 for stays without such a record.
         (Senior's thesis definition: "signed DNR during the ICU stay"; timing added so days before the
         first DNR record are not labelled 1.)
Output : DUMP_DIR/full_8169.csv  (+ dnr_rule_summary.json next to it)"""
import json, os
import numpy as np, pandas as pd
from dump_io import DUMP_DIR, BS

MIN_DAILY_ROWS = 4
OUT = os.path.join(DUMP_DIR, 'full_8169.csv')


def dnr_records():
    rows = []
    with open(os.path.join(DUMP_DIR, 'chartevents_dnr.tsv'), encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('COPY') or line.startswith(BS + '.'):
                continue
            p = line.rstrip('\n').split('\t')
            if 'DNR' in p[6]:
                rows.append((int(p[2]), p[3], p[6]))
    return pd.DataFrame(rows, columns=['stay_id', 'charttime', 'value'])


def main():
    df = pd.read_csv(os.path.join(DUMP_DIR, 'full_fixed.csv'), low_memory=False)
    n_rows = df.groupby('stay_id').size()
    keep = n_rows[n_rows >= MIN_DAILY_ROWS].index
    df = df[df.stay_id.isin(keep)].reset_index(drop=True)

    rec = dnr_records()
    first = pd.to_datetime(rec.groupby('stay_id').charttime.min()).dt.normalize()
    day = pd.to_datetime(df.date).dt.normalize()
    first_day = df.stay_id.map(first)
    old = df.groupby('stay_id').dnr.max()
    df['dnr'] = (first_day.notna() & (day >= first_day)).astype(int)
    new = df.groupby('stay_id').dnr.max()

    # Column types as in the senior's input (an Excel-saved CSV): numeric columns whose values are all whole numbers
    # and never missing are integers. This matters: [2] clips the top/bottom 2.5% of every non-integer column,
    # which wipes out rare 0/1 columns stored as floats (e.g. dod).
    as_int = []
    for c in df.columns:
        x = df[c]
        if pd.api.types.is_float_dtype(x) and x.notna().all() and (x == np.floor(x)).all():
            df[c] = x.astype('int64'); as_int.append(c)

    last_day = day.groupby(df.stay_id).max()
    in_cohort_with_rec = first.index.intersection(keep)
    summary = {
        'stays': int(df.stay_id.nunique()), 'rows': int(len(df)),
        'stays_old_dnr1': int(old.sum()), 'stays_new_dnr1': int(new.sum()),
        'stays_with_this_stay_record': int(len(in_cohort_with_rec)),
        'record_after_last_daily_row (labelled 0)': int((first[in_cohort_with_rec] > last_day[in_cohort_with_rec]).sum()),
        'old1_new0': int(((old == 1) & (new == 0)).sum()), 'old0_new1': int(((old == 0) & (new == 1)).sum()),
        'rows_dnr1_new': int(df.dnr.sum()), 'columns_cast_to_int': as_int, 'rule': __doc__}
    df.to_csv(OUT, index=False)
    json.dump(summary, open(os.path.join(DUMP_DIR, 'dnr_rule_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
