# Aggregate results of the study

These files contain **only aggregate numbers**: counts, proportions, confidence intervals, AUROCs and cut points. They hold no stay IDs, no feature values of any patient, and no LLM text. They are the numbers behind the paper's tables, so a re-run can be compared with them.

| File | Produced by | Content |
|---|---|---|
| `flow_counts.json` | `experiments/rebuild_8169/flow_counts_8169.py` | cohort flowchart counts (stays, windows, splits, 1,000 + 50 draw) |
| `training_results.csv` | `experiments/rebuild_8169/train_8169.py` | test metrics of the 10 training runs per task (`_1` = model used) |
| `model_ci.json` | `experiments/rebuild_8169/ci_model_8169.py` | 95% bootstrap CIs of the selected models (Table 1) |
| `cutpoints.json` | `experiments/rebuild_8169/xai_8169.py cutpoints` | LIME concentration cut points and group sizes |
| `flag_rates.json` | `experiments/rebuild_8169/flag_rates_8169.py` | cross-task flag trigger rates; flag-3 rule comparison |
| `pilot50_summary.json` | `experiments/llm1000/score_llm1000.py --group pilot50` | 50-patient pilot (incl. the certainty-language stress test) |
| `main1000_summary.json` | `experiments/llm1000/score_llm1000.py --group main1000` | 1,000-patient experiments 2–4, paired tests |
| `main1000_e2_8levels.json` | `experiments/llm1000/score_e2b.py` | data-sufficiency experiment, 1–7 and 10 features |
| `main1000_ci.json` | `experiments/llm1000/ci_llm1000.py` | 95% CIs and SDs of every result; also the earlier stress-test counts quoted in the supplement |
| `flags_cohort_summary.json` | `experiments/llm1000/check_flags_cohort.py` | flags computed by the web app's own code for the 1,000 patients |
| `wordlimit_s1_summary.json`, `wordlimit_f1_summary.json` | `experiments/llm1000/run_wordlimit.py score` | additional analysis, not in the paper: family SMOG at 50 / 150 / 1,000-word limits (s1: limit only; f1: length enforced) |
