# -*- coding: utf-8 -*-
"""Run the senior's preprocessing notebooks ([1]-[6], the local copies in MIMIC/ that produced
DNR/20250507 on 2026-05-26) unchanged, only redirecting input/output paths.

Usage: python run_senior_notebooks.py <input_csv> <out_dir> <steps> [--fix-remove-sample]
  steps: comma list of 1..6 (e.g. 1,2,3,4)
  --fix-remove-sample : [5] uses `task_name in ('DNR', 'dialysis')` (the 2026-10-24 fix), seeds
                        `random` with 42 and also saves train/validation stay ids.
Code is taken cell by cell from the .ipynb files; only these edits are made:
  - the hard-coded folder <MIMIC root>/DNR/20250507 -> out_dir
  - [1] input file -> input_csv
  - [5] the edits listed above (only with --fix-remove-sample)
"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import json, os, sys, time

NB_DIR = _ROOT
NOTEBOOKS = {1: '[1]Create_label.ipynb', 2: '[2]derived_features.ipynb', 3: '[3]derived_features-2.ipynb',
             4: '[4]Impute missing.ipynb', 5: '[5]generate_sample.ipynb', 6: '[6]standardization.ipynb'}
OLD_DIR = './DNR/20250507'   # text inside the notebooks (relative to the MIMIC root since 2026-11-17)
OLD_INPUT = './full_with_3days_up_dnr_change.csv'
BUG = "if task_name == 'DNR' or 'dialysis':"
FIX = "if task_name in ('DNR', 'dialysis'):"
STAY_SAVE_OLD = "            if data_type == 'test' and task_name in task_stay_ids:"
STAY_SAVE_NEW = "            if task_name in task_stay_ids:"
STAY_SLICE_OLD = "                stay_ids_test = task_stay_ids[task_name][int(len_of_sample*0.9):]\n                np.save(f'{route}/test_stay_ids_{task_name}.npy', np.array(stay_ids_test))"
STAY_SLICE_NEW = ("                _sl = {'train': slice(None, int(len_of_sample*0.8)), 'validation': slice(int(len_of_sample*0.8), int(len_of_sample*0.9)),"
                  " 'test': slice(int(len_of_sample*0.9), None)}[data_type]\n"
                  "                np.save(f'{route}/{data_type}_stay_ids_{task_name}.npy', np.array(task_stay_ids[task_name][_sl]))")


def notebook_code(step, input_csv, out_dir, fix):
    nb = json.load(open(os.path.join(NB_DIR, NOTEBOOKS[step]), encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    code = '\n\n'.join(c for c in cells if 'Validation cell' not in c)
    code = code.replace(OLD_INPUT, '<<INPUT>>').replace(OLD_DIR, out_dir.replace('\\', '/'))
    assert OLD_DIR not in code
    if step == 5 and fix:
        for old, new in ((BUG, FIX), (STAY_SAVE_OLD, STAY_SAVE_NEW), (STAY_SLICE_OLD, STAY_SLICE_NEW)):
            assert code.count(old) == 1, f'[5] edit target not found exactly once: {old[:40]}'
            code = code.replace(old, new)
        code = 'import random\nrandom.seed(42)\n' + code
    return code.replace('<<INPUT>>', input_csv.replace('\\', '/'))


def main():
    input_csv, out_dir, steps = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(',')]
    fix = '--fix-remove-sample' in sys.argv
    for sub in ('', 'data', os.path.join('data', 'sample'), os.path.join('data', 'sample', 'standard_data')):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    for step in steps:
        t0 = time.time()
        print(f'=== [{step}] {NOTEBOOKS[step]}', flush=True)
        exec(compile(notebook_code(step, input_csv, out_dir, fix), NOTEBOOKS[step], 'exec'), {'__name__': '__nb__'})
        print(f'=== [{step}] done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
