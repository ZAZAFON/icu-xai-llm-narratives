# Appendix: timing of the DNR label and option B (decision record, not used for the paper's results)

The study kept the previous study's design (option A); this file records the check and the comparison. Code: `dnr_predict_variant.py`, `dnr_cross_eval.py`.

**The question.** In notebook [5], the DNR label of day t = DNR on day t (or the 2 days before); the input = days t-3 to t-1.
Of the 3,833 positive samples of the 833 DNR patients, only 362 (9.4%) have no DNR yet in the input and DNR on the next day; in the other 90.6%, the 3 input days already include days after DNR. 471 patients had their first DNR within the first 3 days and have no window "before signing".
→ The higher DNR AUROC may mainly come from recognising that DNR is already signed, not from predicting that it will be signed.

**Both options were run.** Option B = `python dnr_predict_variant.py` (only windows before the first DNR; label 1 = first DNR on the next day; days after signing are not samples; everything else shared with A) → `variant_B_dnr_predict/`; cross-evaluation = `python dnr_cross_eval.py` → `cross_eval.json`.

| | A previous design | B true prediction |
|---|---|---|
| DNR positive samples (all) | 3,833 (833 patients) | 362 (362 patients; 471 signed within the first 3 days and have no positive sample) |
| Own test set | 1,270 samples, 32.1% positive: AUROC 0.851, AUPRC 0.758 | 923 samples, 38 positive (4.1%): AUROC 0.776 (mean of 10 runs 0.777), AUPRC 0.266 |
| The same "before signing" test set (746 patients seen by neither model, 899 samples, 37 positive) | AUROC 0.785, AUPRC 0.206 | AUROC 0.773, AUPRC 0.270 |

→ Both predict "first DNR on the next day" about equally well (about 0.77–0.79; only 37 positives, so wide uncertainty); A's extra AUROC up to 0.851 comes from windows after signing. On this test set A's probabilities are generally higher (mean 0.32 for negatives) than B's (0.11).

**The other tasks show the same pattern** (all windows of `full_step2`, before `remove_sample`): share of positive samples whose label is already 1 within the 3 input days — DNR 90.6%, Vasopressor 87.8%, InvasiveVent 98.7%, dialysis 92.0% (`dod_30day` is a patient-level label, the same every day, so not applicable). Patients with a window before their first positive day (first positive on day 4 or later): DNR 362, Vasopressor 324, InvasiveVent 205, dialysis 254. The inputs include features such as `Consecutive_Vasopressor_*`, `first_day_Vasopressor`, `dialysis_acc/over3/over7`, so the model can see that a treatment is already in use.
→ The acute tasks mainly learn "will it still be needed tomorrow" (including continued use), not "will it start for the first time".
