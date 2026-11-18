# Can the web app take XAI results from other data sets and models?

**Question:** can someone use our web app with their own data set, their own prediction model and their own SHAP / LIME?

**Approach:**
- No MIMIC data at all. The script simulates a fictitious hospital: 40 readable feature names (e.g. `Lactate (day 3)`, none of them MIMIC columns) and the model outputs of 6 patients.
- Stage 1 (free):
  - upload through the web app's own entry point (`doPost` in `Code.gs`) into a simulated Script Properties store that keeps state (`harness_upload.js`);
  - run the web app's real functions: narrative prompts, data-sufficiency check, LIME concentration, cross-task flags, staged disclosure, physician review, family view.
- Stage 2 (paid, 6 calls): send 3 clinician / family prompt pairs to gpt-6.1-sol.

**Two runs:**
- **A:** the production `Code.gs`, unchanged.
- **B:** only two data-dependent constants replaced by values for the simulated data, to show what an adopter must change:
  - `FLAG3_GLOBAL_SHAP_TOP30`
  - `FLAG4_ENTROPY_CUT`

## Results (`out/summary.json`)
- **All 13 checks pass:**
  1. all 15 uploads are accepted;
  2. the clinician prompt contains the uploaded features, directions and probability;
  3. the family prompt has the features but no exact probability;
  4. with fewer than 5 features the prompt adds the data-sufficiency note;
  5. with no features a fixed refusal is returned and the LLM is not called;
  6. LIME concentration is classified correctly from the uploaded weights (concentrated / dispersed);
  7. flags 1 and 2 fire from the uploaded probabilities;
  8. **with the production list, flag 3 fires on every task**: the list holds MIMIC feature names, so it must be replaced;
  9. with the new model's top 30, flag 3 behaves normally;
  10. uploading a single task causes no error;
  11. an unknown task name still gets a narrative but takes no part in staged disclosure, flags or the family view;
  12. the family view shows mortality only after the physician opens and approves it;
  13. the new model's global SHAP is shown in the clinician view.
- **LLM:** all 6 narratives use the uploaded features; none of the 3 family narratives contains a percentage. Texts in `out/llm_narratives.json`.

## Run
```
python check_upload_interface.py          # stage 1, no API call
python check_upload_interface.py --llm    # also stage 2 (6 API calls)
```
After adapting your own `Code.gs`, edit `FEATURES` and `P` (patient scenarios) in this script and run it with `CODE_GS=<your Code.gs>` to check your version.

## Files
| File | Purpose |
|---|---|
| `check_upload_interface.py` | simulated data, upload steps, the 13 checks, LLM calls |
| `harness_upload.js` | runs `Code.gs` unchanged in Node with a Script Properties store that keeps state |
| `out/steps_*.json`, `out/result_*.jsonl` | input of every step and the return value of the web-app function (including full prompts) |
| `out/Code_adapted_simulated.gs` | version B (two constants replaced) |
| `out/summary.json`, `out/llm_narratives.json` | results |

The upload format and the code to adapt are described in `docs/REPRODUCING.md` (route B) and `simulated_data/README.md`.
