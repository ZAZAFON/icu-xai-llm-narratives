# -*- coding: utf-8 -*-
"""One shared 3-day window per patient, used by all 5 task models (decision 2026-11-08).

Why: the old rule took, per task, the last window stored in that task's test array. remove_sample
keeps only some windows (all positives + 1-2 random negatives before the first positive) in
shuffled order, so the 5 tasks of one patient often used different days (only 293 / 596 test
patients had the same window for all 5 tasks; window_days_check.py). In the hospital the doctor
opens the system at one moment and sees all 5 predictions for the same recent days, so every
task must be predicted from the same 3 days.

Which 3 days: full_step2 has one row per ICU day; the last row is the ICU discharge / death day
(a partial day). The window is the last 3 rows BEFORE that day (rows n-3, n-2, n-1 of n), i.e. the
last moment at which the patient is still in the ICU the next day. This is the latest window
patient_windows() can build, so it has the same form as the windows the models were trained and
tested on, and its next-day outcome is observed. Labels are not needed for the LLM experiments.

Building = same steps as [5]generate_sample (retrain_check.patient_windows): correction_DNR,
first-day columns, drop EXCLUDED columns, then the fixed pipeline's MinMax scaler."""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, sys
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'retrain_check'))
import retrain_check as rc

FIX = _os.path.join(_ROOT, r'DNR\20251024_fix')
SCALER_PATH = os.path.join(FIX, 'data', 'scaler_model.joblib')
FULL_STEP2 = os.path.join(rc.BASE, 'full_step2.csv')
_df, _scaler = None, None


def _load():
    global _df, _scaler
    if _df is None:
        _df = pd.read_csv(FULL_STEP2)
        _scaler = joblib.load(SCALER_PATH)
    return _df, _scaler


def common_window(stay_id):
    """-> dict(raw=(3,271) float64, scaled=(3,271) float32, n_days, start_row, label_row, labels)."""
    df, scaler = _load()
    P = df[df['stay_id'] == stay_id].reset_index(drop=True)
    n = len(P)
    if n <= rc.WINDOW:
        raise ValueError(f'stay {stay_id}: {n} daily rows, a 3-day window + next day needs >= 4')
    P = rc.add_first_day_columns(rc.correction_DNR(P))
    mask = ~P.columns.isin(rc.EXCLUDED)
    vals = P.loc[:, mask].values.astype(np.float64)
    i = n - rc.WINDOW - 1
    raw = vals[i:i + rc.WINDOW]
    scaled = scaler.transform(raw).astype(np.float32)
    labels = {t: (None if pd.isna(P[t].iloc[i + rc.WINDOW]) else int(P[t].iloc[i + rc.WINDOW])) for t in rc.TASKS}
    return {'raw': raw, 'scaled': scaled, 'n_days': n, 'start_row': i, 'label_row': i + rc.WINDOW, 'labels': labels}
