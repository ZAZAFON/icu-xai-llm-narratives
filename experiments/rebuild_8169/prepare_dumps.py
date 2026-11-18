# -*- coding: utf-8 -*-
"""Step 0: extract the tables used by the rebuild from the PostgreSQL dump MIMIC/mimicdata.sql
(database "mimic": MIMIC-IV v2.0 + the senior's derived schemas data_9 / pj_dnr).

Writes into DUMP_DIR (patient data: keep local, never upload to GitHub):
  icustays.sql, patients.sql, admissions.sql   MIMIC-IV tables (COPY text format)
  icu_detail.sql                               data_9.icu_detail   (senior SQL [0]icustay_detail.sql)
  pj_target.sql + pj_target.pkl                pj_dnr.target       (senior SQL [8]final_target.sql; input of [9]target_select)
  chartevents_dnr.tsv                          chartevents rows whose line contains "DNR" (+ COPY header)
Usage: python prepare_dumps.py   (takes ~20-40 min, chartevents is 2.5 GB compressed in the dump)"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import os, subprocess
from dump_io import DUMP_DIR, load_dump

import shutil as _sh  # 2026-11-17: env PG_RESTORE, else pg_restore on PATH, else the Windows default
PG_RESTORE = os.environ.get('PG_RESTORE') or _sh.which('pg_restore') or r'C:\Program Files\PostgreSQL\17\bin\pg_restore.exe'
MIMICDATA = _os.path.join(_ROOT, r'mimicdata.sql')
TABLES = [('icustays.sql', 'mimiciv_icu', 'icustays'), ('patients.sql', 'mimiciv_hosp', 'patients'),
          ('admissions.sql', 'mimiciv_hosp', 'admissions'), ('icu_detail.sql', 'data_9', 'icu_detail'),
          ('pj_target.sql', 'pj_dnr', 'target')]


def main():
    os.makedirs(DUMP_DIR, exist_ok=True)
    for fn, schema, table in TABLES:
        out = os.path.join(DUMP_DIR, fn)
        if not os.path.exists(out):
            subprocess.run([PG_RESTORE, '-f', out, '-n', schema, '-t', table, '-a', MIMICDATA], check=True)
        print(fn, os.path.getsize(out))
    pkl = os.path.join(DUMP_DIR, 'pj_target.pkl')
    if not os.path.exists(pkl):
        load_dump('pj_target.sql').to_pickle(pkl)
    out = os.path.join(DUMP_DIR, 'chartevents_dnr.tsv')
    if not os.path.exists(out):
        p = subprocess.Popen([PG_RESTORE, '-n', 'mimiciv_icu', '-t', 'chartevents', '-a', '-f', '-', MIMICDATA],
                             stdout=subprocess.PIPE, text=True, encoding='utf-8')
        with open(out, 'w', encoding='utf-8') as fh:
            for line in p.stdout:
                if line.startswith('COPY') or 'DNR' in line:
                    fh.write(line)
        assert p.wait() == 0
    print('chartevents_dnr.tsv', os.path.getsize(out))


if __name__ == '__main__':
    main()
