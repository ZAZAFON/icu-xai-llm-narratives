# Personalized ICU narratives from multitask prediction, XAI and LLMs — with safety controls

Code for the study *"Generating personalized ICU explanations with multitask explainable AI and large language models:
design of safety controls and a 1,000-patient stress-test evaluation"* (manuscript in preparation; citation will be added).

**What it does.**
- Bidirectional LSTM models predict five ICU tasks from 3 days of daily data (MIMIC-IV v2.0, 8,169 adults):
  - vasopressor need
  - invasive ventilation
  - dialysis
  - 30-day mortality
  - do-not-resuscitate (DNR) status
- Global SHAP and patient-level LIME explain each prediction.
- An LLM turns the explanations into narratives for clinicians and families.
- A Google Apps Script web app wraps the LLM with nine controls:
  - certainty-language guard
  - data-sufficiency note
  - LIME-concentration note
  - bias-avoidance instruction
  - chat-scope guard
  - staged disclosure of mortality and DNR
  - two-level physician review
  - family privacy
  - cross-task consistency flags
- Each control was evaluated with paired stress tests (with vs. without the control) on 1,000 held-out patients
  (48,000 LLM calls).

**No patient data are included.** MIMIC-IV is distributed under the PhysioNet Credentialed Health Data Use Agreement. The following are therefore not in this repository:
- the data themselves
- anything derived from them at patient level: model inputs, model weights, SHAP/LIME values, LLM prompts and responses
- logs and screenshots

What is included:
- **Aggregate results** (`results/`): proportions, CIs, AUROCs and counts, the same numbers as the paper's tables.
- **Simulated patients** in `simulated_data/`: a 600-patient CSV and an example website upload, both fictitious, plus the
  format description. Any table in the same format runs through the whole pipeline (`run_synthetic_demo.py --data your.csv`).

## Repository layout
| Path | Content |
|---|---|
| `Code.gs`, `index.html`, `appsscript.json` | The web app: prompt assembly, the nine controls, chat, review workflow, flags. Deploy with clasp |
| `xai_multitask.py`, `xai_error.py` | Compute SHAP/LIME (and error analysis) and upload them to the web app |
| `[1]`–`[9]*.ipynb` | Preprocessing and model notebooks inherited from the previous study (outputs cleared; run by `experiments/rebuild_8169/run_senior_notebooks.py`) |
| `senior_sql_derived_tables/` | SQL that builds the derived tables (`data_9.*`, `pj_dnr.*`) from MIMIC-IV, from the previous study |
| `experiments/rebuild_8169/` | Cohort (8,169 stays), labels, preprocessing, training, XAI, task masking, flags — steps 0–8 (README) |
| `experiments/llm1000/` | The 1,000-patient LLM experiments: request building through the unchanged `Code.gs`, scoring, CIs |
| `experiments/lexicon_review/lexicons.py` | Scoring lexicons (absolute, hedging, uncertainty, single-attribution), each term with its source |
| `simulated_data/` | **Fictitious patients to start with**: `simulated_patients.csv` (one row per patient-day), `example_upload_LIME.json` (website upload format), README with the format |
| `experiments/synthetic_demo/` | **Whole pipeline on simulated data or your own CSV**: data → windows → Bi-LSTM → SHAP/LIME → web app prompts and flags → scoring |
| `experiments/upload_interface_check/` | Check with simulated data that the web app accepts XAI results from **any** data set or model |
| other `experiments/*` files | Library code imported by the steps above, and the earlier stress tests cited in the supplement |
| `results/` | Aggregate results of the study (no patient-level data) for comparison with a re-run; see `results/README.md` |
| `docs/REPRODUCING.md` | How to reproduce the study with MIMIC-IV, or use the framework with your own data, model or XAI |

## Quick start (no MIMIC, no API key)
```
git clone https://github.com/ZAZAFON/icu-xai-llm-narratives.git && cd icu-xai-llm-narratives
pip install -r requirements.txt          # or: conda env create -f environment.yml (Windows export)
                                         # Python 3.12; also install Node.js v24
cd experiments/synthetic_demo && python run_synthetic_demo.py            # whole pipeline on simulated data (~2 min on GPU)
python run_synthetic_demo.py --data your.csv                              # same, on your own table (format: simulated_data/README.md)
cd ../upload_interface_check && python check_upload_interface.py         # 13 checks of the web app on simulated patients
```

## How far can the study be reproduced?
| Level | What | How |
|---|---|---|
| **Runs without MIMIC** | the code chain and the web app's behaviour | `experiments/synthetic_demo`, `experiments/upload_interface_check` |
| **Exact, with MIMIC-IV v2.0** | cohort counts, labels, preprocessing, models (AUROC), SHAP/LIME and concentration cut points, task masking, flag rates | route A in `docs/REPRODUCING.md`. Seeds are fixed; compare with `results/` (GPU arithmetic may change the last decimals) |
| **Approximate, with MIMIC + an API key** | the LLM experiments (proportions, CIs) | LLM responses are not deterministic and the model (`gpt-6.1-sol`) may be retired. The study's own responses cannot be shared (patient-derived), so re-run proportions will differ slightly from `results/` |
| **Not reproducible outside the lab** | the earlier stress tests in Supplementary S1/S2 (200-patient cohort, bias and chat-scope tests) | they used the previous study's model and data release, which are not public; the scripts are included for transparency |

Known limitation: the SQL that builds the derived tables was used by the previous study, but we did not re-run it from a fresh MIMIC-IV load. Check the cohort counts against `results/` after step 1–2.

## Expected results (checkpoints)
| Step | Expected | File in `results/` |
|---|---|---|
| Cohort | 8,169 stays; 833 with a DNR record; 1,000 experiment patients (500 test + 500 validation) + 50 pilot | `flow_counts.json` |
| Models (test AUROC) | DNR 0.851, 30-day mortality 0.871, vasopressor 0.966, ventilation 0.992, dialysis 0.991 | `training_results.csv`, `model_ci.json` |
| LIME concentration | cut points 0.9559 / 0.9755; 142 concentrated, 1,782 middle, 3,076 dispersed (1,000 patients × 5 tasks) | `cutpoints.json` |
| Data-sufficiency note | 1–4 features: warning 0.25% without vs 100% with the note; ≥5 features: 9/12,000 false warnings | `main1000_e2_8levels.json` |
| LIME-concentration note | "no single dominant factor" for dispersed explanations 20.0% → 83.3% | `main1000_ci.json` (E3) |
| Family simple wording | SMOG 14.01 → 12.13; no probability in 6,000 family narratives | `main1000_ci.json` (E4) |
| Cross-task flags | 254 of 1,000 patients with any flag | `flags_cohort_summary.json`, `flag_rates.json` |

## Reproducing the study
See `docs/REPRODUCING.md`:
- **Route A:** MIMIC-IV v2.0, the same data as the study.
- **Route B:** your own data, model or precomputed SHAP/LIME. Includes the upload format and the three settings that must be recomputed for a new data set.

## Notes
- **Paths:** scripts locate the project root from their own location (or `MIMIC_ROOT`). Node and `pg_restore` are found on the PATH (or set `NODE_EXE` / `PG_RESTORE`).
- **Language:** code, comments, documentation and folder names are in English. The previous study's notebooks `[1]`–`[9]` and SQL (`senior_sql_derived_tables/`) are included unchanged, so their comments are in Chinese. The LLM prompts and the scoring lexicons are English.
- **License:** to be decided with the research team. Until a license file is added, all rights are reserved.
