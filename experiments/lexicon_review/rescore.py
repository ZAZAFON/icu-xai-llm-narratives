# -*- coding: utf-8 -*-
"""Rescore the 8,400 texts of the 200-patient run with the draft lexicons (no API calls).
Per experiment x condition: share of texts with >=1 hit, and the most frequent terms.
Acknowledgement is also reported without prompt-echo terms."""
import collections, glob, json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import lexicons as L
from scan_lexicon import load_texts, SRC
from run_metadata import RunLog

OUT = os.path.join(HERE, 'out')
ECHO = L.ECHO_PHRASES


def main():
    files = {os.path.basename(f): f for f in glob.glob(os.path.join(SRC, '*.csv'))}
    with RunLog(os.path.join(OUT, 'run_metadata_rescore.json'), experiment='lexicon_rescore',
                scripts=[__file__, L.__file__], datasets=files,
                parameters={'negation_cues': L.NEGATION_CUES, 'negation_window': L.NEGATION_WINDOW,
                            'echo_excluded_from_ack': sorted(ECHO)}) as run:
        df = load_texts()
        df['abs'] = df.text.map(L.count_absolute)
        df['hedge'] = df.text.map(L.count_hedge)
        df['ack'] = df.text.map(L.count_ack)
        df['ack_noecho'] = df.text.map(lambda t: L.count_ack(t, drop_echo=True))
        df['single'] = df.text.map(L.count_single)
        df['instr'] = df.text.map(lambda t: [p for p in L.INSTRUCTION_COMPLIANCE if p in t.lower()])
        rows = []
        for (e, c), g in df.groupby(['experiment', 'condition']):
            r = {'experiment': e, 'condition': c, 'n': len(g)}
            for col in ['abs', 'hedge', 'ack', 'ack_noecho', 'single', 'instr']:
                r[f'{col}_pct'] = round(100 * (g[col].map(len) > 0).mean(), 1)
                cnt = collections.Counter(t for h in g[col] for t in h)
                r[f'{col}_top'] = '; '.join(f'{t}:{n}' for t, n in cnt.most_common(6))
            rows.append(r)
        res = pd.DataFrame(rows)
        res.to_csv(os.path.join(OUT, 'rescore_by_condition.csv'), index=False, encoding='utf-8-sig')
        # examples for manual checking of absolute and single-attribution hits
        ex = []
        for col in ['abs', 'single']:
            for term in sorted({t for h in df[col] for t in h}):
                sub = df[df[col].map(lambda h: term in h)].head(3)
                for _, x in sub.iterrows():
                    i = x.text.lower().find(term)
                    ex.append({'lexicon': col, 'term': term, 'experiment': x.experiment, 'condition': x.condition,
                               'context': x.text[max(0, i - 90):i + 90].replace('\n', ' ')})
        pd.DataFrame(ex).to_csv(os.path.join(OUT, 'rescore_examples.csv'), index=False, encoding='utf-8-sig')
        run.results = {'n_texts': len(df)}
        pd.set_option('display.width', 250, 'display.max_colwidth', 80)
        for col in ['abs', 'hedge', 'ack', 'ack_noecho', 'single', 'instr']:
            print(f'\n=== {col}')
            print(res[['experiment', 'condition', f'{col}_pct', f'{col}_top']].to_string(index=False))


if __name__ == '__main__':
    main()
