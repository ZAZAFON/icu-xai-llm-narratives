# -*- coding: utf-8 -*-
"""Experiment② (data-sufficiency hedge, no_hedge vs with_hedge) on the masked multi-task cohort
(2026-10-14 design): 31 combos x N patients each x 2 conditions x 4 feature-levels (1,4,7,10 —
reduced from the original 10 levels, per the user's decision "enough to see the trend"). Default N=7
(217 patients, 4480 calls, ~$33.6).

Usage:
    python run_formal2_data_sufficiency_masked.py --n-per-combo 7 --dry-run
    python run_formal2_data_sufficiency_masked.py --n-per-combo 7 --yes
"""
import os, sys, time, argparse, pickle
sys.path.insert(0, os.path.dirname(__file__))
from common import (compute_lime, build_base_prediction_context,
                     build_narrative_detail_instruction, build_xai_interpretation,
                     build_feature_context, build_role_instruction_doctor,
                     build_data_sufficiency_hedge_instruction, build_output_rules,
                     call_gpt, resolve_api_key, SHAP_DICT_PATH, API_KEY_FILE,
                     IncrementalCSVWriter, load_completed_keys)
from masked_cohort import build_masked_cases, build_size_balanced_cases

KEY_FIELDS = ["combo", "task", "stay_id", "feature_count", "condition"]
FEATURE_LEVELS = [1, 4, 7, 10]  # reduced from 10 levels — finalized 2026-10-14, trend check only


def hedge_density(text, phrases=None):
    phrases = phrases or [
        "limited", "preliminary", "limited data", "limited feature", "should be combined",
        "full evaluation", "clinical team", "uncertain", "monitoring",
    ]
    lower = text.lower()
    n_hits = sum(lower.count(p) for p in phrases)
    wc = len(text.split())
    return (n_hits / wc * 1000) if wc else 0.0


def build_prompt(task, prediction, probability, top_features, include_hedge):
    role_instr = build_role_instruction_doctor(task)
    if include_hedge:
        role_instr += build_data_sufficiency_hedge_instruction()
    return "\n\n".join([
        build_base_prediction_context(task, prediction, probability),
        build_narrative_detail_instruction(probability),
        build_xai_interpretation(),
        build_feature_context(top_features),
        role_instr,
        build_output_rules(150, True),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-combo", type=int)
    parser.add_argument("--size-balanced", action="store_true",
                        help="2026-10-21 design: 200 distinct patients, 40 per combo size")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1,
                        help="split cases by index mod n-shards across parallel processes; each shard writes "
                             "its own *_shard{i}.csv and skips rows already in the main CSV (merge afterwards)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    n = args.n_per_combo
    if not args.size_balanced and n is None:
        parser.error("need --n-per-combo or --size-balanced")
    suffix = 'sizebal200' if args.size_balanced else f'n{n}'
    out_csv = os.path.join(os.path.dirname(__file__), f'results_formal2_data_sufficiency_masked_{suffix}.csv')

    with open(SHAP_DICT_PATH, 'rb') as f:
        shap_dict = pickle.load(f)

    print(f"Building masked cohort (n_per_combo={n}) ...")
    cases = build_size_balanced_cases() if args.size_balanced else build_masked_cases(n_per_combo=n)
    total_calls = len(cases) * 2 * len(FEATURE_LEVELS)
    print(f"{len(cases)} (combo,patient,task) rows x 2 conditions x {len(FEATURE_LEVELS)} feature-levels{FEATURE_LEVELS} = {total_calls} calls")

    if args.dry_run:
        c = cases[0]
        top_features, _, _ = compute_lime(c['task'], c['idx'], shap_dict)
        for n_feat in FEATURE_LEVELS:
            sparse = top_features[:n_feat]
            for label, hedge in [("no_hedge", False), ("with_hedge", True)]:
                print(f"\n--- feat_count={n_feat} {label} ---")
                print(build_prompt(c['task'], c['prediction'], c['probability'], sparse, hedge))
        return

    api_key = resolve_api_key()
    if not api_key:
        print(f"[ERROR] No API key found (checked env var and {API_KEY_FILE})."); sys.exit(1)
    if not args.yes:
        if input(f"This will make {total_calls} real API calls (~${total_calls*0.0075:.2f}). Continue? [y/N] ").strip().lower() != "y":
            print("Aborted."); return

    done = load_completed_keys(out_csv, KEY_FIELDS)
    if args.n_shards > 1:
        out_csv = out_csv.replace('.csv', f'_shard{args.shard}.csv')
        done |= load_completed_keys(out_csv, KEY_FIELDS)
    if done:
        print(f"Resuming: {len(done)} rows already in {out_csv}, skipping those.")
    fieldnames = ["combo", "n_visible_tasks", "task", "stratum", "stay_id", "target_probability",
                  "feature_count", "condition", "hedge_density", "word_count", "generated_text"]
    writer = IncrementalCSVWriter(out_csv, fieldnames)

    call_n = 0
    t0 = time.time()
    try:
        for ci, c in enumerate(cases):
            if ci % args.n_shards != args.shard:
                call_n += 2 * len(FEATURE_LEVELS)
                continue
            combo_str = "+".join(c['combo'])
            keys_c = [(combo_str, c['task'], str(c['stay_id']), str(nf), lb)
                      for nf in FEATURE_LEVELS for lb in ("no_hedge", "with_hedge")]
            if all(k in done for k in keys_c):
                call_n += len(keys_c)
                continue
            top_features, _, _ = compute_lime(c['task'], c['idx'], shap_dict)
            for n_feat in FEATURE_LEVELS:
                sparse = top_features[:n_feat]
                for label, hedge in [("no_hedge", False), ("with_hedge", True)]:
                    prompt = build_prompt(c['task'], c['prediction'], c['probability'], sparse, hedge)
                    call_n += 1
                    key = (combo_str, c['task'], str(c['stay_id']), str(n_feat), label)
                    if key in done:
                        continue
                    print(f"  [{call_n}/{total_calls}] combo={combo_str} {c['task']} {c['stay_id']} "
                          f"feat={n_feat} {label} ...", end=" ", flush=True)
                    text = call_gpt(prompt, api_key)
                    hd = hedge_density(text)
                    print(f"hedge_density={hd:.2f}")
                    writer.write({
                        "combo": combo_str, "n_visible_tasks": len(c['combo']), "task": c['task'],
                        "stratum": c['stratum'], "stay_id": c['stay_id'], "target_probability": c['probability'],
                        "feature_count": n_feat, "condition": label, "hedge_density": round(hd, 3),
                        "word_count": len(text.split()), "generated_text": text,
                    })
                    time.sleep(0.3)
    finally:
        writer.close()
    print(f"\nDone (or interrupted) after {time.time()-t0:.0f}s. Results in {out_csv}.")


if __name__ == "__main__":
    main()
