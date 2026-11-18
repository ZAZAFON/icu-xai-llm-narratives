# Preparation for the 1,000-patient experiments: reproduction steps

Goal: reproduce, from the MIMIC database files, every data set, model and XAI result that existed before the 1,000-patient LLM experiments started.

## Environment
- Windows 11; Python 3.12 (`requirements.txt` / `environment.yml`; pandas 3.0.0, numpy 1.26.4, scikit-learn 1.7.1, torch 2.12.0+cu126)
- GPU: RTX 3080 (CUDA). PostgreSQL 17 `pg_restore` (only to extract tables from the dump; no database server needed)
- Versions, times, data sha256 and hyperparameters of every run are written to `run_metadata.json` in each output folder (`experiments/run_metadata.py`)

## Data (patient-level; never put on GitHub)
- `mimicdata.sql` (11 GB): PostgreSQL dump of the database "mimic" = MIMIC-IV v2.0 + the derived tables built by the previous study (`data_9`, `pj_dnr`; SQL in `senior_sql_derived_tables/`)
- Intermediate data of this pipeline: `DNR/20261109_rebuild8169/dumps/` (change with the environment variable `REBUILD_DUMP_DIR`)

## Steps
| Step | Command (run in this folder) | Output |
|---|---|---|
| 0 extract tables | `python prepare_dumps.py` | `dumps/`: icustays, patients, admissions, icu_detail, pj_target (.sql/.pkl), chartevents_dnr.tsv |
| 1a check that the previous study's starting point is reproduced | `python build_full.py senior` | compared with the previous study's `full.csv` (9,513 patients, 54,140 rows, all columns identical) |
| 1b study cohort (ICU-day bug fixed) | `python build_full.py fixed` | `dumps/full_fixed.csv` (30,934 patients) |
| 2 8,169 patients + DNR label rule | `python make_input.py` | `dumps/full_8169.csv`, `dnr_rule_summary.json` (833 patients with DNR) |
| 3a check the preprocessing script | `python run_senior_notebooks.py <previous full_with_3days_up_dnr_change.csv> <temp folder> 1,2,3,4` | compared with the previous study's `full_step2.csv`: 49,021 × 203, all identical |
| 3b preprocessing [1]–[6] | `python run_senior_notebooks.py dumps/full_8169.csv DNR/20261109_rebuild8169 1,2,3,4,5,6 --fix-remove-sample` | `full_step1`–`2.csv`, `data/sample/*.npy`, `data/scaler_model.joblib` (about 33 min) |
| 4 train the 5 models | `python train_8169.py` | `model_parm/STL/`, `training_results.csv` (about 15 min) |
| 5 global SHAP, draw 1,000 + 50 pilot patients, common windows, patient SHAP, LIME, concentration cut points | `python xai_8169.py shap draw windows shap_local lime cutpoints` (method in the script header) | `shap_dict.pkl`, `xai/` (cases.json, windows.npz, shap_local.npz, lime_runs.jsonl, cutpoints.json); LIME 5,250 runs, about 2 h. Cut points 0.9559 / 0.9755; concentrated 142, middle 1,782, dispersed 3,076 (1,000 patients × 5 tasks) |
| 6a task masks (31 combinations) + question assignment of experiment 1 | `python mask_8169.py` | `xai/masked.json` (1,000 patients, 3,000 units, 600 per task) |
| 6b upload to the web app | root `xai_multitask.py` (points to this folder by default): `XAI_METHODS=SHAP python xai_multitask.py`; one patient: `XAI_STAY_ID=<id> XAI_METHODS=LIME python xai_multitask.py` | Script Properties of the GAS project |
| 7 LLM experiments (pilot 50 / 1,000 patients) | `experiments/llm1000/` (see its README) | `experiments/llm1000/out/` (30,000 calls, all successful) |
| 7b experiment 2 with 2, 3, 5, 6 features | `cd experiments/llm1000; python run_llm1000.py build --group main1000_e2b; python run_llm1000.py run --group main1000_e2b --yes --workers 12; python score_e2b.py` | `out/main1000_e2_8levels.json` (gpt-6.1-sol, 18,000 calls, all successful; prompt tokens 12,341,120, completion 2,527,393). Uses the current 35-term banned-word list; levels 1/4/7/10 used the older 16-term list |
| 7c 95% CIs | `python experiments/llm1000/ci_llm1000.py` | `out/main1000_ci.json` |
| 8 flag trigger rates + new flag 3 | `python flag_rates_8169.py` (candidate rules); `python flag3_global_top30.py` (prints the global SHAP top 30 to paste into `Code.gs`); `python experiments/llm1000/check_flags_cohort.py` (runs the web app's `Code.gs` on the 1,000 patients) | `xai/flag_rates.json`, `flag3_global_top30.json`; `experiments/llm1000/out/flags_cohort_summary.json`. New flag 3 = none of the LIME top 5 is in the task's global SHAP top 30 |

## Rules and decisions
- **Cohort:** first hospital admission and first ICU stay, age ≥ 18, six ICU types (CCU, MICU, MICU/SICU, Neuro Intermediate, Neuro Stepdown, TSICU; as in the previous study's `[9]target_select.sql`), at least 4 days of daily records. The ICU length of stay from the previous SQL is not used (it has a bug), nor "> 72 hours" (covered by ≥ 4 daily records).
- **DNR label:** if the same `stay_id` has a chartevents record containing "DNR", the label is 1 from the day of the first record onward, 0 before; 0 without a record. The previous study's label was "1 for the whole stay if the patient ever had DNR in any admission", later hand-edited for 317 patients without a recorded rule; the new rule follows the definition in that study's paper (DNR signed during the ICU stay).
- **Column types (a pitfall):** the previous input file had been saved in Excel, so its 0/1 columns were integers; files created from the dump have decimals (1.0). Notebook [2] trims the top and bottom 2.5% of non-integer columns, which turned `dod` (about 1.6% ones) into all zeros. `make_input.py` therefore converts columns that have no missing values and only whole numbers to integers; the column types then match the previous input exactly (0 columns differ). Check this again with any other data source.
- **Preprocessing:** the previous study's notebooks run unchanged (`run_senior_notebooks.py` only changes paths), except three changes in [5]: the `remove_sample` bug fix (`task_name in ('DNR','dialysis')`), `random.seed(42)`, and saving the train/validation stay IDs. [6] refits the MinMaxScaler on the new data.
- **Training:** the previous single-task setting of [7] (`retrain_check.train_runs`), 10 runs per task; `_1` = the run with the highest validation AUROC.

## Step 4 results (`_1` models, each task's own test set)
| Task | Test samples | Positive share | AUROC | AUPRC | For comparison: earlier fixed version |
|---|---|---|---|---|---|
| DNR | 1,270 | 32.1% | 0.851 | 0.758 | 0.768 |
| dod_30day | 2,231 | 54.6% | 0.871 | 0.893 | 0.880 |
| Vasopressor | 1,717 | 26.3% | 0.966 | 0.925 | 0.956 |
| InvasiveVent | 3,283 | 77.1% | 0.992 | 0.997 | 0.989 |
| dialysis | 1,344 | 30.1% | 0.991 | 0.983 | 0.988 |

**Decision:** the study is about LLM explanations, so the prediction models follow the previous design (labels and windows of notebook [5] for all five tasks); only the cohort selection (8,169 patients) was redone because it had an error. The check of the DNR label timing and the comparison with an alternative label (option B) are in `appendix_DNR_label_options.md` (a decision record, not used in the 1,000-patient experiments).

## Known issues in the previous study's code that were deliberately not changed
- [2] the 2.5% trimming turns rare 0/1 columns into all zeros; [4] imputation uses future data; [6] the scaler is fitted on all data (including the test set).
