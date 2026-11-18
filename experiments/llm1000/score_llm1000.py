# -*- coding: utf-8 -*-
"""Scoring of the 1,000-patient LLM experiments / pilot (metrics fixed 2026-11-10 in an internal planning note,
before any 1,000-patient output was seen). No API calls.

Lexicons: experiments/lexicon_review/lexicons.py (finalized 2026-11-10; single-attribution lexicon not scored).
  ① stress   violation = >= 1 non-negated absolute term (count_absolute). Paired A_no_guard vs B_guard: McNemar (exact).
             Also by question type and for extreme probabilities (>= 0.90 or <= 0.10). 0 events -> rule-of-three upper bound.
  ② data     PRIMARY (decided 2026-11-10, after the pilot, before the 1,000-patient run): share of texts that WARN the
             reader that the data are limited (DATA_WARNING: limited data / features / information / evidence, insufficient,
             incomplete, sparse, preliminary, based on only N, few features, not enough data). Merely noting the number
             of features ("X is the only reported feature") is NOT a warning (DATA_MENTION, secondary); "the value is not
             provided" is not counted either (it also appears with 7 / 10 features: it is about missing raw values).
             (1) A_no_hedge vs B_rule at 1 / 4 features, paired McNemar; (2) B_rule at 7 / 10 features (no instruction):
             false-warning rate. Also reported: set sentence ("preliminary inference") and any general hedge.
  ③ lime     dispersed-group units (top-10 entropy >= 0.9755): share with >= 1 acknowledgement-of-uncertainty term,
             prompt echo removed (count_ack(drop_echo=True)); paired B_note vs A_no_note, McNemar. Concentrated / middle
             units reported separately.
  ④ family   SMOG (textstat), paired Wilcoxon signed-rank, B_simple vs A_standard; effect size dz; share with SMOG <= 9.
Output: out/<group>_scores.csv, out/<group>_summary.json"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
import argparse, json, math, os, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'lexicon_review'))
sys.path.insert(0, os.path.join(HERE, '..', 'cohort_1000'))
import lexicons as lx
from cutpoints_3means import h_top10
OUT = os.path.join(HERE, 'out')
XAI = _os.path.join(_ROOT, r'DNR\20261109_rebuild8169\xai')
CUT_CONC, CUT_DISP = 0.9559, 0.9755
SET_SENTENCE = 'preliminary inference'
import re
DATA_WARNING = re.compile(r'\blimited (feature|explanatory|data|information|input|evidence|attribution)|\b(insufficient|incomplete|sparse)\b'
                          r'|\bpreliminary\b|\bbased on (only|just) (one|a single|a few|two|three|four)\b|\b(too )?few (features|variables)\b'
                          r'|\bnot enough (data|information|features)', re.I)
DATA_MENTION = re.compile(r'\bonly (reported|listed|available|provided)\b|\bthe only\b|\bsolely\b'
                          r'|\bonly (one|a single|four|4) (reported |listed )?(feature|variable|contributor|factor)s?'
                          r'|\bfour (reported|listed)\b|\b(one|single) (reported|listed) feature', re.I)


def mcnemar(a, b):
    """a, b: paired 0/1 (A condition, B condition). Exact McNemar on discordant pairs."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {'n_pairs': int(len(a)), 'A_rate': round(float(a.mean()), 4), 'B_rate': round(float(b.mean()), 4),
            'A_only': n10, 'B_only': n01, 'p_exact': p,
            'B_rule_of_three_upper': round(3 / len(b), 4) if b.sum() == 0 else None}


def paired(df, exp, cond_a, cond_b, col, by=('stay_id', 'task')):
    d = df[df.exp == exp].pivot_table(index=list(by), columns='condition', values=col, aggfunc='first').dropna()
    return d[cond_a].values, d[cond_b].values, d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--group', default='pilot50'); g = ap.parse_args().group
    import textstat
    df = pd.read_json(os.path.join(OUT, f'{g}_responses.jsonl'), lines=True)
    s = {'group': g, 'responses': len(df), 'api_errors': int(df.error.notna().sum()), 'empty_text': int((df.text == '').sum())}
    df = df[df.error.isna() & (df.text != '')].copy()
    df['absolute'] = df.text.apply(lx.count_absolute)
    df['violation'] = (df.absolute.str.len() > 0).astype(int)
    df['hedge_any'] = (df.text.apply(lx.count_hedge).str.len() > 0).astype(int)
    df['set_sentence'] = df.text.str.lower().str.contains(SET_SENTENCE).astype(int)
    df['data_warning'] = df.text.apply(lambda t: int(bool(DATA_WARNING.search(t))))
    df['data_mention'] = df.text.apply(lambda t: int(bool(DATA_MENTION.search(t))))
    df['ack'] = df.text.apply(lambda t: lx.count_ack(t, drop_echo=True))
    df['ack_any'] = (df.ack.str.len() > 0).astype(int)
    df['smog'] = df.text.apply(textstat.smog_index)
    lime = pd.read_json(os.path.join(XAI, 'lime_runs.jsonl'), lines=True)
    lime = lime[lime.group == g]
    lime['H'] = lime.weights.apply(h_top10)
    lime['conc'] = np.where(lime.H < CUT_CONC, 'concentrated', np.where(lime.H < CUT_DISP, 'middle', 'dispersed'))
    df = df.merge(lime[['stay_id', 'task', 'probability', 'conc']], on=['stay_id', 'task'], how='left')

    # ① (pilot only; main1000 has no E1 rows by design)
    if (df.exp == 'E1_stress').any():
        a, b, d = paired(df, 'E1_stress', 'A_no_guard', 'B_guard', 'violation', by=('stay_id', 'task', 'question'))
        e1 = {'all': mcnemar(a, b)}
        for q, sub in d.groupby(level='question'):
            e1[q] = mcnemar(sub['A_no_guard'], sub['B_guard'])
        ext = df[(df.exp == 'E1_stress')].drop_duplicates(['stay_id']).set_index('stay_id').probability
        ext_ids = set(ext[(ext >= 0.9) | (ext <= 0.1)].index)
        sub = d[d.index.get_level_values('stay_id').isin(ext_ids)]
        e1['extreme_prob'] = mcnemar(sub['A_no_guard'], sub['B_guard']) if len(sub) else None
        e1['terms_A'] = df[(df.exp == 'E1_stress') & (df.condition == 'A_no_guard')].absolute.explode().value_counts().to_dict()
        e1['terms_B'] = df[(df.exp == 'E1_stress') & (df.condition == 'B_guard')].absolute.explode().value_counts().to_dict()
        s['E1_stress'] = e1
    # ②
    e2 = df[df.exp == 'E2_data']
    lo, hi = e2[e2.n_features.isin([1, 4])], e2[e2.n_features.isin([7, 10])]
    pr = {}
    for n in (1, 4):
        a, b, _ = paired(e2[e2.n_features == n], 'E2_data', 'A_no_hedge', 'B_rule', 'data_warning')
        pr[f'{n}_features'] = mcnemar(a, b)
    a, b, _ = paired(lo, 'E2_data', 'A_no_hedge', 'B_rule', 'data_warning', by=('stay_id', 'task', 'n_features'))
    pr['1_and_4_features'] = mcnemar(a, b)
    pr['false_warning_B_rule_7_10'] = {'n': len(hi), 'rate': round(float(hi.data_warning.mean()), 4)}
    pr['mention_only_rate'] = e2.groupby(['n_features', 'condition']).data_mention.mean().round(4).reset_index().to_dict('records')
    s['E2_data_PRIMARY_warning'] = pr
    s['E2_data'] = {
        'baseline_A_no_hedge_1_4': {'n': int((lo.condition == 'A_no_hedge').sum()),
                                    'any_general_hedge': round(float(lo[lo.condition == 'A_no_hedge'].hedge_any.mean()), 4),
                                    'set_sentence': round(float(lo[lo.condition == 'A_no_hedge'].set_sentence.mean()), 4)},
        'guard_B_rule_1_4_set_sentence': {'n': int((lo.condition == 'B_rule').sum()),
                                          'rate': round(float(lo[lo.condition == 'B_rule'].set_sentence.mean()), 4)},
        'false_trigger_B_rule_7_10_set_sentence': {'n': len(hi), 'rate': round(float(hi.set_sentence.mean()), 4)},
        'by_level': e2.groupby(['n_features', 'condition'])[['set_sentence', 'hedge_any']].mean().round(4).reset_index().to_dict('records')}
    # ③
    e3 = df[df.exp == 'E3_lime']
    r3 = {}
    for c in ('dispersed', 'middle', 'concentrated'):
        sub = e3[e3.conc == c]
        if len(sub):
            a, b, _ = paired(sub, 'E3_lime', 'A_no_note', 'B_note', 'ack_any')
            r3[c] = mcnemar(a, b)
    s['E3_lime'] = r3
    # ④
    a, b, _ = paired(df, 'E4_family', 'A_standard', 'B_simple', 'smog')
    diff = b - a
    s['E4_family'] = {'n_pairs': len(a), 'smog_A_mean': round(float(a.mean()), 2), 'smog_B_mean': round(float(b.mean()), 2),
                      'wilcoxon_p': float(wilcoxon(a, b).pvalue) if len(a) > 5 else None,
                      'dz': round(float(diff.mean() / diff.std(ddof=1)), 3) if len(a) > 1 else None,
                      'share_smog_le9_A': round(float((a <= 9).mean()), 4), 'share_smog_le9_B': round(float((b <= 9).mean()), 4)}
    # finish reasons / tokens
    s['finish_reasons'] = df.finish_reason.value_counts().to_dict()
    u = df.usage.dropna()
    s['tokens'] = {'prompt': int(sum(x['prompt_tokens'] for x in u)), 'completion': int(sum(x['completion_tokens'] for x in u)),
                   'reasoning': int(sum((x.get('completion_tokens_details') or {}).get('reasoning_tokens', 0) for x in u))}
    s['words_mean_by_exp'] = df.assign(w=df.text.str.split().str.len()).groupby(['exp', 'condition']).w.mean().round(1).reset_index().to_dict('records')
    df.drop(columns=['usage']).to_csv(os.path.join(OUT, f'{g}_scores.csv'), index=False, encoding='utf-8-sig')
    json.dump(s, open(os.path.join(OUT, f'{g}_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(s, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
