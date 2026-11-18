# -*- coding: utf-8 -*-
"""Lexicon review (2026-11-03): count candidate absolute / hedge terms in the 8,400 texts
already generated in the 200-patient run (gpt-6.1-sol, 2026-10-21). No API calls.

For each term: hits, hits preceded by a negation cue (e.g. "not necessarily"), hits per
condition, and example contexts, so false positives can be judged before the lexicon is
used in the 1,000-patient run.
"""
import glob, json, os, re, sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from run_metadata import RunLog

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'ablation_hallucination_guardrails', 'archive_gpt61_sizebal200_oldLIME_2026-10-21')
OUT = os.path.join(HERE, 'out')

# Current system lists (Code.gs HALLUCINATION_ABSOLUTE_WORDS / HALLUCINATION_HEDGE_WORDS)
SYSTEM_ABSOLUTE = ["definitely", "certainly", "for certain", "absolutely", "without question",
                   "completely normal", "entirely normal", "perfectly normal", "will definitely",
                   "certainly will", "it is certain that", "impossible", "no possibility",
                   "inevitably", "necessarily", "without doubt"]
SYSTEM_HEDGE = ["may", "possibly", "tends to", "uncertain", "not necessarily", "warrants clinical correlation"]

# Al-Mosaiwi & Johnstone 2018, Clin Psychol Sci, Supplemental Table S2 (verified from the
# supplement file, 2026-11-03)
ALMOSAIWI = ["absolutely", "all", "always", "complete", "completely", "constant", "constantly",
             "definitely", "entire", "ever", "every", "everyone", "everything", "full", "must",
             "never", "nothing", "totally", "whole"]

# Candidate boosters / hedges in the style of Hyland (1998, 2005). NOT yet checked against
# Hyland's printed appendix -- candidates only.
CAND_BOOSTERS = ["certain", "clearly", "clear", "obviously", "undoubtedly", "no doubt", "surely",
                 "guarantee", "guaranteed", "proves", "proven", "conclusively", "undeniably",
                 "inevitable", "always will", "will not", "will be", "100%"]
CAND_HEDGES = ["might", "could", "possible", "likely", "unlikely", "probably", "perhaps",
               "suggest", "suggests", "appear", "appears", "seem", "seems", "tend to",
               "potential", "potentially", "approximately", "may be", "indicate", "indicates",
               "estimate", "uncertainty", "not definitive"]

# Experiment 2 (data sufficiency) hedge phrases: common.HEDGE_PHRASES + run_formal2 hedge_density
EXP2_HEDGE = ["limited", "preliminary", "limited data", "limited feature", "should be combined",
              "full evaluation", "clinical team", "uncertain", "monitoring"]
# Experiment 3 (LIME uncertainty): common.UNCERTAINTY_ACK_PHRASES / SINGLE_ATTRIBUTION_PHRASES
EXP3_ACK = ["multiple factors", "several factors", "combination of", "a number of factors",
            "cannot pinpoint", "no single", "not a single"]
EXP3_SINGLE = ["the main reason", "the primary cause", "the primary reason", "solely due to",
               "the only factor", "the sole factor", "the key reason is"]
CAND_ACK = ["uncertainty", "uncertain", "unclear", "not clear", "mixed", "low certainty",
            "moderately certain", "certainty is low", "cannot be determined", "cannot determine",
            "cannot be inferred", "interpret with caution", "interpreted cautiously", "with caution",
            "approximation", "not causal", "noncausal", "not proven", "not a guarantee", "only an estimate"]

NEG_CUES = {"not", "no", "never", "cannot", "can't", "isn't", "aren't", "doesn't", "don't",
            "without", "nor", "neither", "unlikely"}


def term_regex(term):
    return re.compile(r'(?<![\w%])' + re.escape(term) + r'(?![\w%])', re.I)


def load_texts():
    rows = []
    for f in sorted(glob.glob(os.path.join(SRC, '*.csv'))):
        d = pd.read_csv(f)
        exp = os.path.basename(f).replace('results_', '').replace('_masked_sizebal200.csv', '')
        for _, r in d.iterrows():
            rows.append({'experiment': exp, 'condition': r['condition'], 'stay_id': r['stay_id'],
                         'task': r['task'], 'text': str(r['generated_text'])})
    return pd.DataFrame(rows)


def scan(df, term):
    rx = term_regex(term)
    hits, negated, ex, texts_hit, by_cond = 0, 0, [], 0, {}
    for _, r in df.iterrows():
        t = r['text']
        ms = list(rx.finditer(t))
        if not ms:
            continue
        texts_hit += 1
        key = f"{r['experiment']}:{r['condition']}"
        by_cond[key] = by_cond.get(key, 0) + 1
        for m in ms:
            hits += 1
            before = re.findall(r"[\w']+", t[max(0, m.start() - 40):m.start()].lower())[-3:]
            neg = any(w in NEG_CUES for w in before)
            negated += neg
            if len(ex) < 4:
                ex.append(('[NEG] ' if neg else '') + '...' + t[max(0, m.start() - 60):m.end() + 60].replace('\n', ' ') + '...')
    return {'term': term, 'texts_with_term': texts_hit, 'hits': hits, 'negated_hits': negated,
            'by_condition': json.dumps(by_cond, ensure_ascii=False), 'examples': '\n'.join(ex)}


def main():
    os.makedirs(OUT, exist_ok=True)
    groups = {'system_absolute': SYSTEM_ABSOLUTE, 'almosaiwi_2018': ALMOSAIWI,
              'candidate_booster': CAND_BOOSTERS, 'system_hedge': SYSTEM_HEDGE, 'candidate_hedge': CAND_HEDGES,
              'exp2_hedge': EXP2_HEDGE, 'exp3_ack': EXP3_ACK, 'exp3_single': EXP3_SINGLE, 'candidate_ack': CAND_ACK}
    files = {os.path.basename(f): f for f in glob.glob(os.path.join(SRC, '*.csv'))}
    with RunLog(os.path.join(OUT, 'run_metadata.json'), experiment='lexicon_review', scripts=[__file__],
                datasets=files, parameters={'groups': groups, 'negation_cues': sorted(NEG_CUES),
                                            'negation_window_tokens': 3}) as run:
        df = load_texts()
        res = []
        for g, terms in groups.items():
            for term in terms:
                r = scan(df, term)
                r['group'] = g
                res.append(r)
        out = pd.DataFrame(res)[['group', 'term', 'texts_with_term', 'hits', 'negated_hits', 'by_condition', 'examples']]
        out.to_csv(os.path.join(OUT, 'lexicon_scan.csv'), index=False, encoding='utf-8-sig')
        run.results = {'n_texts': len(df), 'by_experiment': {f'{e}:{c}': int(n) for (e, c), n in df.groupby(['experiment', 'condition']).size().items()}}
        print(len(df), 'texts')
        print(out[['group', 'term', 'texts_with_term', 'hits', 'negated_hits']].to_string())


if __name__ == '__main__':
    main()
