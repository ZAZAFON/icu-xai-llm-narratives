# -*- coding: utf-8 -*-
"""Read pg_restore text dumps (COPY ... FROM stdin) into pandas. Dumps hold patient data: keep local."""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import csv, io, os
import pandas as pd
BS = chr(92)

# patient data (pg_restore dumps + built inputs); override with the REBUILD_DUMP_DIR environment variable
DUMP_DIR = os.environ.get('REBUILD_DUMP_DIR', _os.path.join(_ROOT, r'DNR\20261109_rebuild8169\dumps'))


def load_dump(name, usecols=None):
    path = os.path.join(DUMP_DIR, name)
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('COPY'):
                inner = line[line.index('(') + 1:line.rindex(') FROM')]
                cols = next(csv.reader([inner], skipinitialspace=True))
                break
        body = []
        for line in fh:
            if line.startswith(BS + '.'):
                break
            body.append(line)
    return pd.read_csv(io.StringIO(''.join(body)), sep='\t', header=None, names=cols, usecols=usecols,
                       na_values=[BS + 'N'], keep_default_na=False, quoting=csv.QUOTE_NONE, low_memory=False)
