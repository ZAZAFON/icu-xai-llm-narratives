# -*- coding: utf-8 -*-
"""Pooled 3-means cutpoints for LIME concentration (decision 2026-11-04, option B).

Metric: normalized entropy H of the top-10 |LIME weight| shares (Bhatt et al. 2020),
H = -sum p_i ln p_i / ln 10, p_i = |w_i| / sum_top10 |w|. Low H = concentrated.
Grouping: exact 1-D 3-means (optimal, via exhaustive search over sorted cuts) pooled
across all 5 tasks of the 1,000-patient cohort (test 500 + validation 500, seed 42).
Cutpoints = midpoints between adjacent groups; these are fixed in Code.gs.
Output: out/cohort1000v_cutpoints.json, out/cohort1000v_groups_by_task.csv"""
import json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
SRC = os.path.join(OUT, 'cohort1000v_seed42_ns5000_bgtest_lime_runs.jsonl')


def h_top10(w):
    a = np.sort(np.abs(np.asarray(w, float)))[::-1][:10]
    p = a / a.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(10))


def kmeans3_1d(x):
    x = np.sort(x); n = len(x)
    c1, c2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])
    def sse(i, j):  # x[i:j]
        s, s2, m = c1[j] - c1[i], c2[j] - c2[i], j - i
        return s2 - s * s / m
    best = (np.inf, None)
    for a in range(1, n - 1):
        b = np.arange(a + 1, n)
        tot = sse(0, a) + sse(a, b) + sse(b, n)
        k = int(np.argmin(tot))
        if tot[k] < best[0]:
            best = (float(tot[k]), (a, int(b[k])))
    a, b = best[1]
    return x, a, b


def main():
    df = pd.read_json(SRC, lines=True)
    assert len(df) == 5000 and df.groupby(['stay_id', 'task']).size().max() == 1
    df['H'] = df.weights.apply(h_top10)
    df['eff_n'] = np.exp(df.H * np.log(10))
    x, a, b = kmeans3_1d(df.H.values)
    lo, hi = (x[a - 1] + x[a]) / 2, (x[b - 1] + x[b]) / 2
    df['group'] = np.where(df.H < lo, 'concentrated', np.where(df.H < hi, 'middle', 'dispersed'))
    res = {'n_runs': len(df), 'n_patients': int(df.stay_id.nunique()),
           'cut_concentrated_middle': round(float(lo), 4), 'cut_middle_dispersed': round(float(hi), 4),
           'group_means': {g: round(float(df.H[df.group == g].mean()), 4) for g in ('concentrated', 'middle', 'dispersed')},
           'group_n': df.group.value_counts().to_dict(),
           'H_range': [round(float(df.H.min()), 4), round(float(df.H.max()), 4)]}
    tab = pd.crosstab(df.task, df.group)[['concentrated', 'middle', 'dispersed']]
    tab2 = pd.crosstab([df.split, df.task], df.group)
    res['by_task'] = tab.to_dict(orient='index')
    res['H_by_task'] = df.groupby('task').H.describe()[['mean', 'min', 'max']].round(4).to_dict(orient='index')
    json.dump(res, open(os.path.join(OUT, 'cohort1000v_cutpoints.json'), 'w'), indent=1)
    tab2.to_csv(os.path.join(OUT, 'cohort1000v_groups_by_task.csv'))
    print(json.dumps(res, indent=1)); print(tab2)


if __name__ == '__main__':
    main()
