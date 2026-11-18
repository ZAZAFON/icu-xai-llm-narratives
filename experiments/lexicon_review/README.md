# Scoring lexicons

## Purpose
Before the 1,000-patient experiments, the four scoring lexicons (absolute terms, hedges, acknowledgement of uncertainty, single attribution) and candidate new terms were checked on 8,400 narratives from an earlier 200-patient experiment: what each term actually matches and how many matches are negated. **No LLM API calls.**

## Files
| File | Purpose |
|---|---|
| `lexicons.py` | **the lexicons used for scoring**: absolute 35, general hedges 30 + instruction-following 6, uncertainty 23, single attribution 23 entries, each with its source code; negation rule (previous 6 words in the same sentence; whole sentence for single attribution); echo phrases (`ECHO_PHRASES`) |
| `scan_lexicon.py` | per term: matching texts, matches, matches with a negation in the 3 preceding words, distribution over conditions, examples |
| `rescore.py` | rescoring of the 8,400 texts with the final lexicons |

The input texts are derived from MIMIC-IV (they contain stay IDs), so they and the outputs (`out/`) are not in this repository.

## Sources of the lexicons
- the lexicons the system already used (`Code.gs`, `experiments/ablation_hallucination_guardrails/common.py`, `run_formal2_data_sufficiency_masked.py`);
- Al-Mosaiwi & Johnstone 2018, Clin Psychol Sci 6:529–542, Supplemental Table S2 (19 terms, checked against the Europe PMC supplement);
- the source of each term is recorded next to it in `lexicons.py`.

## Run
```
cd experiments/lexicon_review
python -X utf8 scan_lexicon.py > out/scan.log 2>&1
python rescore.py
```
