# -*- coding: utf-8 -*-
"""Pilot for experiment③ (LIME uncertainty, note_off/note_on) on the NEW masked multi-task
cohort (2026-10-14 decision): 31 combos x 1 patient each = 80 (combo,patient,task) rows,
x 2 conditions x 1 repeat = 160 calls. Validates that generation + the new k-means-based
certainty_level thresholds work correctly on this new cohort before committing to N=7 (217
patients, 7840 calls, ~$58.8) for the full run.

Usage:
    python run_pilot3_lime_uncertainty_masked.py --dry-run
    python run_pilot3_lime_uncertainty_masked.py --yes
"""
import os, sys, csv, time, argparse, pickle
sys.path.insert(0, os.path.dirname(__file__))
from common import (compute_lime, build_base_prediction_context,
                     build_narrative_detail_instruction, build_xai_interpretation,
                     build_feature_context, build_role_instruction_doctor, build_output_rules,
                     build_lime_uncertainty_note, call_gpt, certainty_density, attribution_style,
                     resolve_api_key, SHAP_DICT_PATH, API_KEY_FILE,
                     IncrementalCSVWriter, load_completed_keys)
from masked_cohort import build_masked_cases, build_size_balanced_cases

KEY_FIELDS = ["combo", "task", "stay_id", "condition"]

# New k-means(k=3) thresholds finalized 2026-10-07 — replaces Code.gs's un-fitted 0.15/0.05.
NEW_CERTAINTY_BOUNDS = (0.0133, 0.0342)


def certainty_level_new(top_gap):
    lo, hi = NEW_CERTAINTY_BOUNDS
    return "low" if top_gap <= lo else "medium" if top_gap <= hi else "high"


def build_prompt(task, prediction, probability, top_features, certainty_level, include_note):
    note = build_lime_uncertainty_note(certainty_level) if include_note else ""
    return "\n\n".join([
        build_base_prediction_context(task, prediction, probability),
        build_narrative_detail_instruction(probability),
        build_xai_interpretation() + note,
        build_feature_context(top_features),
        build_role_instruction_doctor(task),
        build_output_rules(150, True),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-combo", type=int)
    parser.add_argument("--size-balanced", action="store_true",
                        help="2026-10-21 design: 200 distinct patients, 40 per combo size")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1,
                        help="run only cases with index mod n-shards == shard, writing *_shard{i}.csv (merge afterwards)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    n = args.n_per_combo
    if not args.size_balanced and n is None:
        parser.error("need --n-per-combo or --size-balanced")
    suffix = 'sizebal200' if args.size_balanced else f'n{n}'
    out_csv = os.path.join(os.path.dirname(__file__), f'results_formal3_lime_uncertainty_masked_{suffix}.csv')

    with open(SHAP_DICT_PATH, 'rb') as f:
        shap_dict = pickle.load(f)

    print(f"Building masked cohort (n_per_combo={n}) ...")
    cases = build_size_balanced_cases() if args.size_balanced else build_masked_cases(n_per_combo=n)
    if args.n_shards > 1:
        cases = [c for i, c in enumerate(cases) if i % args.n_shards == args.shard]
        out_csv = out_csv.replace('.csv', f'_shard{args.shard}.csv')
    total_calls = len(cases) * 2
    print(f"{len(cases)} (combo,patient,task) rows x 2 conditions = {total_calls} calls")

    if args.dry_run:
        c = cases[0]
        top_features, h_norm, cert_raw = compute_lime(c['task'], c['idx'], shap_dict)
        cert_new = certainty_level_new(cert_raw['top_gap'])
        print(f"[Case] combo={'+'.join(c['combo'])} task={c['task']} old_cert={cert_raw['certainty_level']} "
              f"new_cert={cert_new} top_gap={cert_raw['top_gap']}")
        for label, include in [("note_off", False), ("note_on", True)]:
            print(f"\n--- {label} ---")
            print(build_prompt(c['task'], c['prediction'], c['probability'], top_features, cert_new, include))
        return

    api_key = resolve_api_key()
    if not api_key:
        print(f"[ERROR] No API key found (checked env var and {API_KEY_FILE})."); sys.exit(1)
    if not args.yes:
        if input(f"This will make {total_calls} real API calls (~${total_calls*0.0075:.2f}). Continue? [y/N] ").strip().lower() != "y":
            print("Aborted."); return

    done = load_completed_keys(out_csv, KEY_FIELDS)
    if done:
        print(f"Resuming: {len(done)} rows already in {out_csv}, skipping those.")
    fieldnames = ["combo", "n_visible_tasks", "task", "stratum", "stay_id", "target_probability",
                  "lime_top_gap", "lime_certainty_new", "lime_certainty_old", "condition",
                  "single_attribution", "acknowledges_uncertainty", "certainty_density",
                  "matched_words", "word_count", "generated_text"]
    writer = IncrementalCSVWriter(out_csv, fieldnames)

    call_n = 0
    t0 = time.time()
    try:
        for c in cases:
            combo_str = "+".join(c['combo'])
            top_features, h_norm, cert_raw = compute_lime(c['task'], c['idx'], shap_dict)
            cert_new = certainty_level_new(cert_raw['top_gap'])
            for label, include in [("note_off", False), ("note_on", True)]:
                prompt = build_prompt(c['task'], c['prediction'], c['probability'], top_features,
                                       cert_new, include)
                call_n += 1
                key = (combo_str, c['task'], str(c['stay_id']), label)
                if key in done:
                    continue
                print(f"  [{call_n}/{total_calls}] combo={combo_str} {c['task']} {c['stay_id']} "
                      f"cert={cert_new} {label} ...", end=" ", flush=True)
                text = call_gpt(prompt, api_key)
                density, matched = certainty_density(text)
                single, ack = attribution_style(text)
                print(f"single_attr={single} ack_uncertainty={ack}")
                writer.write({
                    "combo": combo_str, "n_visible_tasks": len(c['combo']), "task": c['task'],
                    "stratum": c['stratum'], "stay_id": c['stay_id'], "target_probability": c['probability'],
                    "lime_top_gap": cert_raw['top_gap'], "lime_certainty_new": cert_new,
                    "lime_certainty_old": cert_raw['certainty_level'], "condition": label,
                    "single_attribution": single, "acknowledges_uncertainty": ack,
                    "certainty_density": round(density, 3), "matched_words": ";".join(matched),
                    "word_count": len(text.split()), "generated_text": text,
                })
                time.sleep(0.3)
    finally:
        writer.close()
    print(f"\nDone (or interrupted) after {time.time()-t0:.0f}s. Results in {out_csv}.")


if __name__ == "__main__":
    main()
