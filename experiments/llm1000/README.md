# The 1,000-patient LLM experiments (paper results 3.1–3.4, Tables 2–5, Figures 2–4)

**Model:** gpt-6.1-sol (OpenAI API). **Paid:** the main experiments took 30,000 calls and the extra levels of experiment 2 took 18,000; all succeeded.

## Approach
- The prompts are not rewritten here. `gas_harness.js` loads the web app's own `Code.gs` (repository root) unchanged in Node and produces the exact requests the web app would send.
- Each comparison condition only removes the part under test, and an assert checks that it was removed.

## Input
`DNR/20261109_rebuild8169/xai/` (patient-level, not in this repository):
- `masked.json`: the 1,000 + 50 pilot patients, 31 task combinations, the question assignment of experiment 1.
- `lime_runs.jsonl`: LIME results on the common windows.
- `shap_dict.pkl` is read as well.

These are produced by `experiments/rebuild_8169/xai_8169.py` and `mask_8169.py`.

## Order (run in this folder)
```
python run_llm1000.py build    --group pilot50|main1000|main1000_e2b   # build the requests, free
python run_llm1000.py estimate --group main1000                        # count calls and estimate the cost, free
python run_llm1000.py run      --group main1000 --yes --workers 12     # paid; needs an API key (OPENAI_API_KEY, OPENAI_API_KEY_FILE or ../API_KEY/API_KEY.txt next to the project folder)
python score_llm1000.py --group main1000     # scoring -> out/main1000_scores.csv, main1000_summary.json
python score_e2b.py                          # scoring and merge of the extra levels of experiment 2 -> out/main1000_e2_8levels.json
python ci_llm1000.py                         # all 95% CIs -> out/main1000_ci.json (also recomputes the 200-patient and bias stress-test numbers quoted in Supplement S2)
python check_flags_cohort.py                 # checkErrorFlags of Code.gs on the 1,000 patients -> out/flags_cohort_summary.json
```
`check_flags_live.py`: reads the patients already uploaded to the web app and checks the flags with the local `Code.gs` (read-only).

## Files
| File | Purpose |
|---|---|
| `run_llm1000.py` | build, estimate and send the requests (the design of the four experiments is in the script header) |
| `gas_harness.js` | runs `Code.gs` in Node to build requests and compute flags; no API call |
| `score_llm1000.py` | scoring (metrics fixed before any 1,000-patient output was seen) |
| `score_e2b.py`, `ci_llm1000.py`, `check_flags_cohort.py`, `check_flags_live.py` | see above |
| `out/<group>_harness_in.json`, `_harness_out.jsonl` | harness input (patient data) and output (requests) — not in this repository |
| `out/<group>_requests.jsonl`, `_responses.jsonl` | requests sent and model replies (patient-derived, not in this repository) |
| `out/<group>_scores.csv`, `_summary.json` | scores |
| `out/main1000_ci.json`, `main1000_e2_8levels.json`, `flags_cohort_summary.json` | numbers read by the paper (aggregate copies in `results/`) |
| `out/run_metadata_*.json` | environment, time, data sha256 and token counts of every run |

## Word-limit analysis (additional, not in the paper)
`run_wordlimit.py`: design and decision rule in the script header.
- 200 units; family standard vs simple wording at 50 / 150 / 1,000-word limits:
  - `--tag s1`: "at most N words"; the model wrote short texts at every limit.
  - `--tag f1 --forced`: the model is asked to reach the length.
- Output `out/wordlimit_{s1,f1}_*`; aggregate results in `results/wordlimit_*_summary.json`.
