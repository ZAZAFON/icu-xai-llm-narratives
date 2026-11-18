# Reproducing the study and using the framework with your own data

Pipeline:
```
data → ① cohort & labels → ② preprocessing → ③ 5 prediction models → ④ XAI (SHAP, LIME) → ⑤ web app (Code.gs)
     → ⑥ LLM experiments → ⑦ scoring & statistics
```

**No MIMIC access?** Start with `simulated_data/`: fictitious patients and the input format. `experiments/synthetic_demo/run_synthetic_demo.py` runs the whole pipeline on them, or on your own CSV in the same format (`--data`).

## Environment
- **Python 3.12:** `pip install -r requirements.txt` (versions the study actually used; torch with CUDA 12.6: see the comment in the file), or `conda env create -f environment.yml` on Windows.
  - The file was exported on Windows. On other systems, install the same package versions with pip if some conda builds are missing.
- **Node.js v24:** steps ⑤–⑥ run `Code.gs` locally. Found on the PATH, or set `NODE_EXE`.
- **PostgreSQL 17:** route A step 0 only; it uses `pg_restore`, found on the PATH, or set `PG_RESTORE`.
- **GPU:** recommended for ③–④; the code runs on CPU, more slowly.
- **Project root:** found from each script's location, or set the environment variable `MIMIC_ROOT`.

## OpenAI API key (only for ⑥ and the web app)
Create a key at platform.openai.com (it is shown once), set up billing, and preferably set a monthly usage limit. The scripts look for a key in this order:
1. The environment variable `OPENAI_API_KEY`.
2. The file named by `OPENAI_API_KEY_FILE`.
3. `API_KEY/API_KEY.txt` in the folder **next to** the project folder (one line, the key only).

Keep the key outside the repository.

Check that a key is found without spending anything (run from the project root):
```
python -c "import sys; sys.path.insert(0,'experiments/ablation_hallucination_guardrails'); from common import resolve_api_key; print('key found' if resolve_api_key() else 'no key')"
```
**Web app:** Apps Script editor → Project Settings → Script Properties → add `OPENAI_API_KEY`. No redeploy is needed.

The study used the model `gpt-6.1-sol`. To use another model, change `model:` in `Code.gs` (two places).

## Route A — MIMIC-IV v2.0 (same data as the study)
1. **Data access:** obtain credentialed access to MIMIC-IV **v2.0** on PhysioNet (CITI course + data use agreement).
2. **Database:**
   - Load MIMIC-IV into PostgreSQL (database `mimic`) with MIT-LCP mimic-code (`mimic-iv/buildmimic/postgres`).
   - Build `mimiciv_derived` (`mimic-iv/concepts`).
   - Run the SQL in `senior_sql_derived_tables/` to create `data_9.*` and `pj_dnr.*` (order in its README).
   - Export: `pg_dump -Fc -d mimic -f mimicdata.sql` into the project root.
   - We have not rebuilt the derived tables from scratch ourselves (we used an existing dump), so use the checkpoints below.
3. **Steps 0–8:** in `experiments/rebuild_8169/` (details in its README; times on an RTX 3080):

| Step | Command | Checkpoint |
|---|---|---|
| 0 | `python prepare_dumps.py` | tables extracted to `DNR/20261109_rebuild8169/dumps/` (20–40 min) |
| 1a | `python build_full.py senior` | identical to the previous study's `full.csv`: 9,513 stays, 54,140 rows (needs that file in `DNR/senior_handoff/`) |
| 1b | `python build_full.py fixed` | 30,934 stays |
| 2 | `python make_input.py` | 8,169 stays; 833 with a DNR record |
| 3 | `python run_senior_notebooks.py ../../DNR/20261109_rebuild8169/dumps/full_8169.csv ../../DNR/20261109_rebuild8169 1,2,3,4,5,6 --fix-remove-sample` | preprocessed arrays and scaler (~33 min) |
| 4 | `python train_8169.py`; `python ci_model_8169.py` | test AUROC: DNR 0.851, 30-day mortality 0.871, vasopressor 0.966, ventilation 0.992, dialysis 0.991 (~15 min) |
| 5 | `python xai_8169.py shap draw windows shap_local lime cutpoints` | 1,000 + 50 patients; LIME concentration cut points 0.9559 / 0.9755 (LIME ~2 h) |
| 6–8 | `python mask_8169.py`; `python flow_counts_8169.py`; `python flag_rates_8169.py`; `python flag3_global_top30.py` | 3,000 patient×task units, 600 per task |

4. **LLM experiments (paid):** in `experiments/llm1000/`:
   - For each group (`pilot50`, `main1000`, `main1000_e2b`): `python run_llm1000.py build --group <g>`, then `estimate`, then `run --yes`.
   - Then: `score_llm1000.py --group main1000`, `score_e2b.py`, `ci_llm1000.py`, `check_flags_cohort.py`.
   - Volumes in the study: 1,600 / 30,000 / 18,000 calls.
   - LLM responses are not deterministic, so re-run proportions will differ slightly from the paper.
5. **Web app (optional):**
   - Create an Apps Script project and push `Code.gs`, `index.html`, `appsscript.json` with clasp.
   - Set the key and deploy as a web app. Deploy new versions from the UI; `clasp deploy` resets access to "only myself".
   - Put the deployment URL into `GAS_URL` in `xai_multitask.py`.
   - Upload with `XAI_METHODS=SHAP python xai_multitask.py` (global) and `XAI_STAY_ID=<id> XAI_METHODS=LIME python xai_multitask.py` (per patient).

## Route B — your own data, model or XAI
Start at the layer you already have:
- **Only raw clinical data:** build daily rows per patient. The study uses 3 consecutive days as input and day 4 as the label (see `[5]generate_sample.ipynb` and `experiments/rebuild_8169/train_8169.py`). Any model that outputs a probability per patient and task works.
- **A model:** compute per-patient feature weights.
  - LIME as in `experiments/rebuild_8169/xai_8169.py` (`lime_tabular`, seed 42, 5,000 samples), or SHAP with the explainer that suits your model.
  - Also compute a global SHAP ranking (mean |SHAP| over the test set).
- **Probabilities and XAI results:** upload them to the web app. For each patient and task, send:
```python
import json, requests
payload = {"action": "setTopFeatures", "task": "dod_30day",   # DNR | dod_30day | Vasopressor | InvasiveVent | dialysis
           "xaiMethod": "LIME", "patientId": "P0001",          # use a study code, never a real identifier
           "topFeatures":    [{"rank": 1, "feature": "Lactate (day 3)", "direction": "↑", "shap_mean": 0.12,
                               "value": 0.12, "weight_share": 0.21}, ...],   # top 10
           "allTopFeatures": [...],                            # top 20, same format
           "prediction": 1, "probability": 0.7745}
requests.post("YOUR_GAS_WEB_APP_URL/exec", data=json.dumps(payload), headers={"Content-Type": "application/json"})
```
  - `direction`: ↑ raises the predicted risk, ↓ lowers it.
  - `shap_mean` / `value`: the signed weight.
  - `weight_share`: |weight| / sum of |weights| over all features.
  - Reference implementation: `stored_features()` in `experiments/llm1000/run_llm1000.py`.
  - For the clinician's global SHAP card, send `xaiMethod: "SHAP"` without `patientId`.
  - Use readable feature names: they appear in the LLM prompt verbatim.

**Recompute three data-dependent settings in `Code.gs`.** Our simulated check showed that flag 3 fires on every task if the MIMIC feature list is kept.
1. `FLAG3_GLOBAL_SHAP_TOP30`: your model's global SHAP top 30 per task (see `experiments/rebuild_8169/flag3_global_top30.py`).
2. `LIME_ENTROPY_CUT_CONCENTRATED` / `_DISPERSED`: 3-means cut points on your cohort (`experiments/cohort_1000/cutpoints_3means.py`).
3. `FLAG4_ENTROPY_CUT`: per-task 95th percentile of LIME entropy among your cohort.

**If your tasks differ from the five above,** edit:
- `taskLabel()`
- `ACUTE_TASKS` and `ALL_TASKS`
- the staged-disclosure functions (`checkDisplayGates`, `setTaskOpenState`)
- flags 1–2 in `checkErrorFlags`

**Check your adaptation:** edit `FEATURES` and the scenarios `P` in `experiments/upload_interface_check/check_upload_interface.py`, then run it with `CODE_GS=<your Code.gs>`. All 13 checks should pass.

**To repeat the paired LLM experiments on your cohort:**
- Provide `masked.json` (patients, visible tasks, stress question) and `lime_runs.jsonl` (`{group, stay_id, task, weights, probability}` per line) in the format produced by `experiments/rebuild_8169/mask_8169.py` and `xai_8169.py`.
- Point `XAI` and `SHAP_PKL` in `experiments/llm1000/run_llm1000.py` to them.
- The scoring lexicons are English only.

**Limitation:** the safety controls were evaluated on MIMIC-IV with our models only; with other data, only the interface was verified (with simulated data). Evaluate the controls on your own data before relying on them.
