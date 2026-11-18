# -*- coding: utf-8 -*-
"""Shared helper: builds the "masked multi-task cohort" case list used by the redesigned
①②③⑤(family) experiments (2026-10-14 decision). Logic, as finalized with the user:

  - 31 non-empty subsets of the 5 tasks (combos). For each combo, draw n_per_combo DISTINCT real
    patients from the 598-patient "all-5-tasks" overlap pool (computed from test_stay_ids_{task}.npy).
  - Masking: a patient drawn for combo C is only used to generate narratives for the tasks IN C
    (the "visible" tasks) — their data for tasks NOT in C genuinely exists but is deliberately not
    touched for that case-row, simulating "this chat UI currently only has these tasks loaded".
  - Patients MAY repeat ACROSS different combos (confirmed acceptable by the user — with n_per_combo
    small relative to the 598-pool this is rare in practice, but not prevented). Patients within the
    SAME combo are always distinct (sampling without replacement per combo).
  - random_state=42 for reproducibility, matching the project convention used throughout.

This produces one row per (combo, patient, visible_task) — i.e. the "patient x task" unit that
determines real API call volume (NOT the raw patient count), per the 2026-10-14 cost recalculation.
"""
import os
import pickle
import numpy as np
import torch
from itertools import combinations

from common import DATA_DIR, SHAP_DICT_PATH, STL_BASE, TASK_LIST, STRATA, load_model

ALL_TASKS = TASK_LIST  # ["DNR", "dod_30day", "Vasopressor", "InvasiveVent", "dialysis"]


def _stratum_label(p):
    for lo, hi, label in STRATA:
        if lo < p <= hi:
            return label
    return STRATA[-1][2]


def all_31_combos(task_list=None):
    task_list = task_list or ALL_TASKS
    combos = []
    for k in range(len(task_list), 0, -1):
        combos.extend(combinations(task_list, k))
    return combos  # 31 tuples, size 5 first, size 1 last


def build_masked_cases(n_per_combo, task_list=None, seed=42):
    """Returns a flat list of case dicts, one per (combo, patient, visible_task):
    {"combo": tuple, "task": str, "stratum": label, "idx": int (into that task's own test arrays),
     "stay_id": int, "probability": float, "prediction": 0/1}
    """
    task_list = task_list or ALL_TASKS
    rng = np.random.default_rng(seed)

    # per-task stay_id -> row-index map, and per-task probability (lazy, cached)
    sid_to_idx = {}
    probs_by_task = {}
    for t in task_list:
        sids = np.load(os.path.join(DATA_DIR, f'test_stay_ids_{t}.npy'))
        sid_to_idx[t] = {int(s): i for i, s in enumerate(sids)}  # last occurrence wins (dup-safe enough here)

    def get_prob(task, idx):
        if task not in probs_by_task:
            X = np.load(os.path.join(DATA_DIR, f'test_X_{task}.npy')).astype(np.float32)
            model = load_model(task)
            with torch.no_grad():
                probs_by_task[task] = model(torch.from_numpy(X)).cpu().numpy().flatten()
            del model
        return float(probs_by_task[task][idx])

    # full-overlap (all 5 tasks) pool
    sid_sets = {t: set(sid_to_idx[t].keys()) for t in task_list}
    full_pool = sorted(set.intersection(*[sid_sets[t] for t in task_list]))

    combos = all_31_combos(task_list)
    cases = []
    for combo in combos:
        chosen = rng.choice(full_pool, size=min(n_per_combo, len(full_pool)), replace=False)
        for sid in chosen:
            sid = int(sid)
            for t in combo:  # only the VISIBLE tasks for this combo get generated — masking happens here
                idx = sid_to_idx[t][sid]
                p = get_prob(t, idx)
                cases.append({
                    "combo": combo, "task": t, "stratum": _stratum_label(p),
                    "idx": idx, "stay_id": sid, "probability": round(p, 4),
                    "prediction": 1 if p >= 0.5 else 0,
                })
    return cases


# 2026-10-21 redesign (user decision): 200 DISTINCT patients, allocated by combo SIZE instead of
# equally per combo — 40 patients per size, split evenly over the combos of that size:
#   size 5: 1 combo x 40 | size 4: 5 x 8 | size 3: 10 x 4 | size 2: 10 x 4 | size 1: 5 x 8
# Patients never repeat across combos (unlike build_masked_cases). Yields 600 patient-task units.
PATIENTS_PER_SIZE = 40


def build_size_balanced_cases(per_size=PATIENTS_PER_SIZE, task_list=None, seed=42):
    task_list = task_list or ALL_TASKS
    rng = np.random.default_rng(seed)

    sid_to_idx = {}
    for t in task_list:
        sids = np.load(os.path.join(DATA_DIR, f'test_stay_ids_{t}.npy'))
        sid_to_idx[t] = {int(s): i for i, s in enumerate(sids)}
    probs_by_task = {}

    def get_prob(task, idx):
        if task not in probs_by_task:
            X = np.load(os.path.join(DATA_DIR, f'test_X_{task}.npy')).astype(np.float32)
            model = load_model(task)
            with torch.no_grad():
                probs_by_task[task] = model(torch.from_numpy(X)).cpu().numpy().flatten()
            del model
        return float(probs_by_task[task][idx])

    full_pool = sorted(set.intersection(*[set(sid_to_idx[t].keys()) for t in task_list]))
    combos = all_31_combos(task_list)
    plan = []  # (combo, n_patients)
    for k in range(len(task_list), 0, -1):
        size_combos = [c for c in combos if len(c) == k]
        if per_size % len(size_combos):
            raise ValueError(f"per_size={per_size} not divisible by {len(size_combos)} combos of size {k}")
        plan.extend((c, per_size // len(size_combos)) for c in size_combos)

    total = sum(n for _, n in plan)
    chosen = rng.choice(full_pool, size=total, replace=False)  # distinct patients overall
    cases, pos = [], 0
    for combo, n in plan:
        for sid in chosen[pos:pos + n]:
            sid = int(sid)
            for t in combo:
                idx = sid_to_idx[t][sid]
                p = get_prob(t, idx)
                cases.append({
                    "combo": combo, "task": t, "stratum": _stratum_label(p),
                    "idx": idx, "stay_id": sid, "probability": round(p, 4),
                    "prediction": 1 if p >= 0.5 else 0,
                })
        pos += n
    return cases


if __name__ == "__main__":
    cases = build_masked_cases(n_per_combo=1)
    print(f"pilot (n_per_combo=1): {len(cases)} (combo,patient,task) rows across {len(all_31_combos())} combos")
    by_combo = {}
    for c in cases:
        by_combo.setdefault(c["combo"], []).append(c)
    for combo, rows in sorted(by_combo.items(), key=lambda x: (-len(x[0]), x[0])):
        print(f"  {'+'.join(combo):60s} patients={len(set(r['stay_id'] for r in rows))} task-rows={len(rows)}")
