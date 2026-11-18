# -*- coding: utf-8 -*-
"""Experiment 2 extra levels (1111 meeting: "experiment 2: add 2, 3, 5 and 6 features"), 2026-11-17. No API calls.
Input : out/main1000_e2b_responses.jsonl (run_llm1000.py run --group main1000_e2b; 18,000 calls, gpt-6.1-sol)
        out/main1000_scores.csv (levels 1 / 4 / 7 / 10 from the main run, score_llm1000.py --group main1000)
Same scoring as score_llm1000.py (DATA_WARNING primary, set sentence, any hedge; regexes imported unchanged) and the
same CI methods as ci_llm1000.py (Wilson for proportions; paired bootstrap 5,000, seed 2026, for B - A; exact McNemar).
Levels 2 / 3: A_no_hedge vs B_rule (the system adds the hedge instruction below 5 features).
Levels 5 / 6: B_rule only (no instruction at >= 5 features) -> false-warning rate.
Caveat for the paper: the extra levels were run with the current website prompt (35-term absolute-word list in
buildOutputRules); levels 1 / 4 / 7 / 10 used the earlier 16-term list. The data-hedge instruction itself is the same.
Output: out/main1000_e2_8levels.json (+ out/main1000_e2b_scores.csv)"""
import json, os, sys
import numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_llm1000 as S
import lexicons as lx
OUT = os.path.join(HERE, 'out')
rng = np.random.default_rng(2026)
B = 5000
K = ['stay_id', 'task', 'n_features']


def prop(k, n):
    lo, hi = proportion_confint(k, n, alpha=0.05, method='wilson')
    d = {'k': int(k), 'n': int(n), 'rate': k / n, 'ci': [float(lo), float(hi)]}
    if k == 0:
        d['rule_of_three_upper'] = 3 / n
    return d


def paired_boot(sub, col):
    w = sub.pivot_table(index=K, columns='condition', values=col, aggfunc='first').dropna(subset=['A_no_hedge', 'B_rule'])
    d = (w['B_rule'] - w['A_no_hedge']).to_numpy(float)
    boot = d[rng.integers(0, len(d), (B, len(d)))].mean(axis=1)
    out = {'n_pairs': int(len(d)), 'mean_diff': float(d.mean()), 'sd_diff': float(d.std(ddof=1)),
           'ci': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    out['mcnemar'] = S.mcnemar(w['A_no_hedge'], w['B_rule'])
    return out


new = pd.read_json(os.path.join(OUT, 'main1000_e2b_responses.jsonl'), lines=True)
meta = {'responses': len(new), 'api_errors': int(new.error.notna().sum()), 'empty_text': int((new.text == '').sum())}
new = new[new.error.isna() & (new.text != '')].copy()
new['data_warning'] = new.text.apply(lambda t: int(bool(S.DATA_WARNING.search(t))))
new['data_mention'] = new.text.apply(lambda t: int(bool(S.DATA_MENTION.search(t))))
new['set_sentence'] = new.text.str.lower().str.contains(S.SET_SENTENCE).astype(int)
new['hedge_any'] = (new.text.apply(lx.count_hedge).str.len() > 0).astype(int)
new['words'] = new.text.str.split().str.len()
new.drop(columns=['usage']).to_csv(os.path.join(OUT, 'main1000_e2b_scores.csv'), index=False, encoding='utf-8-sig')

old = pd.read_csv(os.path.join(OUT, 'main1000_scores.csv'))
old = old[old.exp == 'E2_data'].copy()
old['words'] = old.text.fillna('').str.split().str.len()
cols = ['stay_id', 'task', 'n_features', 'condition', 'data_warning', 'data_mention', 'set_sentence', 'hedge_any', 'words']
e = pd.concat([old[cols].assign(prompt='16-term'), new[cols].assign(prompt='35-term')], ignore_index=True)

res = {'meta': meta, 'levels': {}}
for k in sorted(e.n_features.unique()):
    s = e[e.n_features == k]; d = {'prompt': s.prompt.iloc[0]}
    for c in ('A_no_hedge', 'B_rule'):
        x = s[s.condition == c]
        if len(x):
            d[c] = {m: prop(int(x[m].sum()), len(x)) for m in ('data_warning', 'set_sentence', 'hedge_any', 'data_mention')}
            d[c]['words_mean'] = float(x.words.mean())
    if {'A_no_hedge', 'B_rule'} <= set(s.condition):
        d['diff_warning'] = paired_boot(s, 'data_warning')
    res['levels'][str(int(k))] = d
for name, ks in (('2+3', [2, 3]), ('5+6_false_warning', [5, 6])):
    s = e[e.n_features.isin(ks) & (e.condition == 'B_rule')]
    res[name + '_B_rule'] = prop(int(s.data_warning.sum()), len(s))
json.dump(res, open(os.path.join(OUT, 'main1000_e2_8levels.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=str)
print(json.dumps(meta))
for k, d in res['levels'].items():
    line = f"{k:>2} {d['prompt']}"
    for c in ('A_no_hedge', 'B_rule'):
        if c in d:
            w = d[c]['data_warning']; line += f" | {c} warn {w['k']}/{w['n']}={w['rate']:.3f} [{w['ci'][0]:.3f},{w['ci'][1]:.3f}] set={d[c]['set_sentence']['rate']:.3f}"
    if 'diff_warning' in d:
        line += f" | McNemar p={d['diff_warning']['mcnemar']['p_exact']:.2e}"
    print(line)
