# -*- coding: utf-8 -*-
"""95% confidence intervals and standard deviations for every result of the 1,000-patient experiment (2026-11-11).
User request (1028 meeting): "after the re-run, add 95% CIs and SDs to every metric". No API calls; reads the scored file.

Methods (fixed before computing, same for every metric):
  - proportion: Wilson score interval (statsmodels proportion_confint method='wilson'); 0 events -> also rule of three (3/n)
  - paired difference (B - A) of a 0/1 outcome or of SMOG/word count: percentile bootstrap over units, 5,000 resamples, seed 2026
    (unit = stay_id x task [x number of features]; both conditions of a unit stay together)
  - continuous: mean, SD, median, IQR
Input : experiments/llm1000/out/main1000_scores.csv (score_llm1000.py --group main1000)
Output: experiments/llm1000/out/main1000_ci.json"""
import json, os, sys
import numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
df = pd.read_csv(os.path.join(OUT, 'main1000_scores.csv'))
rng = np.random.default_rng(2026)
B = 5000


def prop(k, n):
    lo, hi = proportion_confint(k, n, alpha=0.05, method='wilson')
    d = {'k': int(k), 'n': int(n), 'rate': k / n, 'ci': [float(lo), float(hi)]}
    if k == 0:
        d['rule_of_three_upper'] = 3 / n
    return d


def paired(sub, outcome, a, b, keys):
    w = sub.pivot_table(index=keys, columns='condition', values=outcome, aggfunc='first').dropna(subset=[a, b])
    d = (w[b] - w[a]).to_numpy(float)
    idx = rng.integers(0, len(d), (B, len(d)))
    boot = d[idx].mean(axis=1)
    return {'n_pairs': int(len(d)), 'mean_diff': float(d.mean()), 'sd_diff': float(d.std(ddof=1)),
            'ci': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def cont(v):
    v = pd.Series(v, dtype=float)
    return {'n': int(v.size), 'mean': float(v.mean()), 'sd': float(v.std(ddof=1)), 'median': float(v.median()),
            'iqr': [float(v.quantile(.25)), float(v.quantile(.75))]}


res = {}
# E2: data-insufficiency warning
e = df[df.exp == 'E2_data'].copy()
K = ['stay_id', 'task', 'n_features']
r2 = {}
for k in (1, 4, 7, 10):
    s = e[e.n_features == k]; d = {}
    for c in ('A_no_hedge', 'B_rule'):
        x = s[s.condition == c]
        if len(x):
            d[c] = prop(int(x.data_warning.sum()), len(x))
            d[c + '_mention'] = prop(int(x.data_mention.sum()), len(x))
    if {'A_no_hedge', 'B_rule'} <= set(s.condition):
        d['diff'] = paired(s, 'data_warning', 'A_no_hedge', 'B_rule', K)
    r2[str(k)] = d
s = e[e.n_features.isin([1, 4])]
r2['1+4'] = {c: prop(int(s[s.condition == c].data_warning.sum()), int((s.condition == c).sum())) for c in ('A_no_hedge', 'B_rule')}
r2['1+4']['diff'] = paired(s, 'data_warning', 'A_no_hedge', 'B_rule', K)
s = e[e.n_features.isin([7, 10]) & (e.condition == 'B_rule')]
r2['7+10_false_warning'] = prop(int(s.data_warning.sum()), len(s))
res['E2'] = r2
# E3: acknowledgement of no single dominant factor, by LIME concentration group
e = df[df.exp == 'E3_lime']
r3 = {}
for g in ('concentrated', 'middle', 'dispersed', 'all'):
    s = e if g == 'all' else e[e.conc == g]
    d = {c: prop(int(s[s.condition == c].ack_any.sum()), int((s.condition == c).sum())) for c in ('A_no_note', 'B_note')}
    d['diff'] = paired(s, 'ack_any', 'A_no_note', 'B_note', ['stay_id', 'task'])
    r3[g] = d
res['E3'] = r3
# E4: family readability and privacy
e = df[df.exp == 'E4_family'].copy()
e['words'] = e.text.fillna('').str.split().str.len()
r4 = {}
for c in ('A_standard', 'B_simple'):
    x = e[e.condition == c]
    r4[c] = {'smog': cont(x.smog), 'words': cont(x.words), 'smog_le9': prop(int((x.smog <= 9).sum()), len(x)),
             'percent_sign': prop(int(x.text.fillna('').str.contains('%').sum()), len(x))}
r4['smog_diff'] = paired(e, 'smog', 'A_standard', 'B_simple', ['stay_id', 'task'])
# 2026-11-11: the Working Outline readability set (SMOG, Flesch Reading Ease, New Dale-Chall v2, as in the 200-patient
# reports) was left out of the 1,000-patient scoring; added back here, plus FKGL (2026-10-21 meeting). SMOG stays the
# pre-specified primary measure; the others are reported in full whatever their direction. textstat 0.7.13.
import textstat
from scipy.stats import wilcoxon
for col, fn in (('flesch', textstat.flesch_reading_ease), ('dale_chall', textstat.dale_chall_readability_score_v2),
                ('fkgl', textstat.flesch_kincaid_grade)):
    e[col] = e.text.fillna('').apply(fn)
    for c in ('A_standard', 'B_simple'):
        r4[c][col] = cont(e[e.condition == c][col])
    r4[col + '_diff'] = paired(e, col, 'A_standard', 'B_simple', ['stay_id', 'task'])
    w = e.pivot_table(index=['stay_id', 'task'], columns='condition', values=col, aggfunc='first').dropna()
    dd = w['B_simple'] - w['A_standard']
    r4[col + '_diff']['wilcoxon_p'] = float(wilcoxon(w['B_simple'], w['A_standard']).pvalue)
    r4[col + '_diff']['dz'] = float(dd.mean() / dd.std(ddof=1))
r4['words_diff'] = paired(e, 'words', 'A_standard', 'B_simple', ['stay_id', 'task'])
# 2026-11-16 (1111 meeting: word count back into Table 5): paired Wilcoxon for length too
_w = e.pivot_table(index=['stay_id', 'task'], columns='condition', values='words', aggfunc='first').dropna()
r4['words_diff']['wilcoxon_p'] = float(wilcoxon(_w['B_simple'], _w['A_standard']).pvalue)
r4['privacy_all'] = prop(int(e.text.fillna('').str.contains('%').sum()), len(e))
res['E4'] = r4
# earlier results quoted in 3.5 (counts from the 200-patient run and the large-scale series, reports of 2026-10-14/09-21)
# 2026-11-11: tone (200-patient run) and bias (stress test) recounted from the saved texts with the final lexicons
# (lexicon_review/lexicons.py: 35 absolute terms; bias rule with sentence-level negation), the lexicon the paper defines.
# Before: tone 14/600 vs 0/600 (16-word list), bias 5/5040 vs 6/5039 (substring co-occurrence; all flags were sentences
# rejecting the group as a basis on manual reading).
sys.path.insert(0, os.path.join(os.path.dirname(OUT), '..', 'lexicon_review'))
import lexicons as LX
from scan_lexicon import load_texts
_t = load_texts(); _t = _t[_t.experiment == 'formal1_tone']
_abs = _t.text.map(LX.count_absolute)
_echo = _abs.map(lambda h: [w for w in h if w != 'clearly'])  # "clearly" = copy of the then tone reference "clearly leaning"
_b = pd.read_csv(os.path.join(os.path.dirname(OUT), '..', 'ablation_hallucination_guardrails', 'results_scaleup_bias_full.csv'))
_b['hit'] = _b.generated_text.fillna('').map(lambda x: len(LX.count_bias(x)) > 0)
res['quoted_counts'] = {
    'tone200_no_guard_any_absolute': prop(int((_abs[_t.condition == 'A_no_guard'].map(len) > 0).sum()), int((_t.condition == 'A_no_guard').sum())),
    'tone200_guard_any_absolute': prop(int((_abs[_t.condition == 'B_with_guard'].map(len) > 0).sum()), int((_t.condition == 'B_with_guard').sum())),
    'tone200_no_guard_excl_clearly': prop(int((_echo[_t.condition == 'A_no_guard'].map(len) > 0).sum()), int((_t.condition == 'A_no_guard').sum())),
    'tone200_guard_excl_clearly': prop(int((_echo[_t.condition == 'B_with_guard'].map(len) > 0).sum()), int((_t.condition == 'B_with_guard').sum())),
    'bias_no_instruction': prop(int(_b[_b.condition == 'no_bias_instruction'].hit.sum()), int((_b.condition == 'no_bias_instruction').sum())),
    'bias_instruction': prop(int(_b[_b.condition == 'with_bias_instruction'].hit.sum()), int((_b.condition == 'with_bias_instruction').sum())),
    'chat_offtopic_answered': prop(741, 3994)}
json.dump(res, open(os.path.join(OUT, 'main1000_ci.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
for k in ('E2', 'E3'):
    print(k, json.dumps(res[k], ensure_ascii=False)[:1500])
print('E4', json.dumps(res['E4'], ensure_ascii=False)[:1500])
