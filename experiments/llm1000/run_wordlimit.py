# -*- coding: utf-8 -*-
"""Word-limit analysis for the family "simple explanation" (2026-11-17). PAID (OpenAI API).
User (2026-11-17): find the word limit at which the simple-explanation request can no longer lower SMOG
("at what length can the text no longer be simplified (SMOG cannot go down)"). Search plan given by the user, BEFORE any result:
  stage 1: 50 / 150 / 1000 words.  If 1000 still lowers SMOG -> stop (no ceiling up to 1000).
  If 1000 does not -> test 500; if 500 does not -> search 150-500, else 500-1000 (midpoints), few calls.
User approved the rough estimate (1,200 calls, about US$4-9, longer replies cost more) with "just start".

Design (fixed before running; same as experiment ④ of the 1,000-patient run except the word limit):
  units     200 patient x visible-task units drawn at random (seed 20261117) from the 3,000 main1000 units
  prompt    family prompt produced by the CURRENT production Code.gs via gas_harness.js (runExplanation, education
            "0" = A_standard, "1" = B_simple); the only change is the word limit sentence of buildOutputRules
            "... of 150 words or fewer ..." -> "... of N words or fewer ..." (exact replacement, asserted once).
            max_completion_tokens: production 1000 for N <= 150; 2000 for N = 500; 4000 for N = 1000 (otherwise a
            1000-word reply would be cut off by the production limit). 150 is re-run here (not reused from main1000)
            because the prohibited-word list of Code.gs changed since (16 -> 35 terms).
  metric    SMOG (textstat.smog_index, as in score_llm1000.py) per text; paired difference d = SMOG(A) - SMOG(B)
            per unit (positive = the simple request lowered SMOG).
  rule      "SMOG can no longer be lowered" at level N  <=>  the 95% CI of mean d (paired bootstrap, 5,000 resamples,
            seed 2026) includes 0 or lies below 0. Also reported: mean SMOG of A and B, paired Wilcoxon p, word counts
            (to check the limit was followed), finish_reason == 'length' counts.
  caveat    SMOG is designed for texts of >= 30 sentences; for 50-word texts it is only indicative.
Forced-length variant (tag f1, 2026-11-17, added after s1): in s1 the model wrote a median of 80 words even with a
  1000-word limit, so long texts were never tested. User: "force it to write 1,000 words; this is only an experiment, not a deployment" (an experiment, not
  a deployment setting). --forced replaces the sentence with "generate a single explanation of about N words (it must
  be at least 0.9N words long)"; everything else (units, prompt, metric, rule, search plan 50/150/1000 first) unchanged;
  max_completion_tokens 1000 / 2000 / 6000 for N <= 150 / <= 500 / 1000 (room for reasoning tokens). Word counts are
  reported so compliance can be checked.
Usage: python run_wordlimit.py build --levels 50,150,1000 --tag s1 ; python run_wordlimit.py estimate --tag s1
       python run_wordlimit.py run --tag s1 --yes ; python run_wordlimit.py score --tag s1
Output: out/wordlimit_<tag>_requests.jsonl, _responses.jsonl, _scores.csv, _summary.json, run_metadata_wordlimit_<tag>_run.json"""
import argparse, json, os, random, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_llm1000 as R

N_UNITS, SEED = 200, 20261117
SENT = 'generate a single explanation of 150 words or fewer'


FORCED = False


def max_tokens(n):
    return 1000 if n <= 150 else (2000 if n <= 500 else (6000 if FORCED else 4000))


def new_sentence(n):
    if FORCED:
        return f'generate a single explanation of about {n} words (it must be at least {int(0.9 * n)} words long)'
    return SENT.replace('150', str(n))


def units():
    masked = [p for p in json.load(open(os.path.join(R.XAI, 'masked.json')))['patients'] if p['group'] == 'main1000']
    allu = sorted((str(p['stay_id']), t) for p in masked for t in p['tasks'])
    return random.Random(SEED).sample(allu, N_UNITS)


def build(levels, tag):
    lime = {}
    for line in open(os.path.join(R.XAI, 'lime_runs.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        if r['group'] == 'main1000':
            lime[(str(r['stay_id']), r['task'])] = r
    names = R.feature_names()
    reqs = [{'id': f'{pid}|{t}|edu{edu}', 'fn': 'runExplanation', 'store': R.store_for(pid, t, lime[(pid, t)], names),
             'args': ['', edu, 'doctor', 'LIME', pid, t]} for pid, t in units() for edu in ('0', '1')]
    rq = os.path.join(R.OUT, f'wordlimit_{tag}_harness_in.json'); hx = os.path.join(R.OUT, f'wordlimit_{tag}_harness_out.jsonl')
    json.dump(reqs, open(rq, 'w', encoding='utf-8'))
    subprocess.run([R.NODE, os.path.join(HERE, 'gas_harness.js'), rq, hx], check=True)
    rows = []
    for line in open(hx, encoding='utf-8'):
        h = json.loads(line); pid, task, edu = h['id'].split('|')
        assert len(h['payloads']) == 2, h['id']
        base = h['payloads'][1]   # family prompt
        u = base['messages'][1]['content']
        assert u.count(SENT) == 1, (h['id'], 'word-limit sentence not found exactly once')
        assert base.get('max_completion_tokens') == 1000
        for n in levels:
            b = json.loads(json.dumps(base))
            b['messages'][1]['content'] = u.replace(SENT, new_sentence(n))
            b['max_completion_tokens'] = max_tokens(n)
            rows.append(dict(exp='WL', stay_id=int(pid), task=task, word_limit=n,
                             condition='B_simple' if edu == 'edu1' else 'A_standard', body=b))
    for r in rows:
        r['key'] = f"WL|{r['stay_id']}|{r['task']}|{r['word_limit']}|{r['condition']}"
    assert len({r['key'] for r in rows}) == len(rows)
    out = os.path.join(R.OUT, f'wordlimit_{tag}_requests.jsonl')
    with open(out, 'w', encoding='utf-8') as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(tag, 'requests', len(rows), '->', out)


def estimate(tag):
    rows = [json.loads(l) for l in open(os.path.join(R.OUT, f'wordlimit_{tag}_requests.jsonl'), encoding='utf-8')]
    by = {}
    for r in rows:
        e = by.setdefault(r['word_limit'], [0, 0]); e[0] += 1; e[1] += sum(len(m['content']) for m in r['body']['messages']) / 4
    print(json.dumps({str(k): {'calls': v[0], 'avg_input_tokens': round(v[1] / v[0])} for k, v in sorted(by.items())}, indent=1))


def score(tag):
    import pandas as pd, textstat
    from scipy.stats import wilcoxon
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(R.OUT, f'wordlimit_{tag}_responses.jsonl'), encoding='utf-8')])
    df = df[df.error.isna()].copy()
    df['smog'] = df.text.apply(textstat.smog_index)
    df['words'] = df.text.str.split().str.len()
    df.drop(columns=['usage']).to_csv(os.path.join(R.OUT, f'wordlimit_{tag}_scores.csv'), index=False, encoding='utf-8-sig')
    rng = np.random.default_rng(2026); res = {'responses_ok': len(df), 'levels': {}}
    for n, g in df.groupby('word_limit'):
        w = g.pivot_table(index=['stay_id', 'task'], columns='condition', values='smog', aggfunc='first').dropna()
        d = (w['A_standard'] - w['B_simple']).to_numpy()
        boots = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        wc = g.groupby('condition').words
        res['levels'][str(n)] = {
            'n_pairs': len(d), 'smog_A_mean': round(float(w['A_standard'].mean()), 2), 'smog_B_mean': round(float(w['B_simple'].mean()), 2),
            'mean_reduction_A_minus_B': round(float(d.mean()), 2), 'ci95': [round(float(lo), 2), round(float(hi), 2)],
            'wilcoxon_p': float(wilcoxon(w['A_standard'], w['B_simple']).pvalue),
            'cannot_lower_smog': bool(lo <= 0),
            'words_median': {k: int(v.median()) for k, v in wc}, 'words_max': {k: int(v.max()) for k, v in wc},
            'finish_length': int((g.finish_reason == 'length').sum()), 'empty_text': int((g.text == '').sum())}
    json.dump(res, open(os.path.join(R.OUT, f'wordlimit_{tag}_summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['build', 'estimate', 'run', 'score'])
    ap.add_argument('--tag', required=True); ap.add_argument('--levels', default='50,150,1000')
    ap.add_argument('--yes', action='store_true'); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--forced', action='store_true', help='require about N words (tag f*), see docstring')
    a = ap.parse_args()
    FORCED = a.forced
    if a.stage == 'build':
        build([int(x) for x in a.levels.split(',')], a.tag)
    elif a.stage == 'estimate':
        estimate(a.tag)
    elif a.stage == 'run':
        if not a.yes:
            sys.exit('run is PAID: pass --yes only after the user approved the estimate')
        R.run(f'wordlimit_{a.tag}', a.workers)
    else:
        score(a.tag)
