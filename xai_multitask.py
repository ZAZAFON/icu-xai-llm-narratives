# -*- coding: utf-8 -*-
"""
xai_multitask.py — computes SHAP + LIME for the 5 tasks (DNR/dod_30day/Vasopressor/InvasiveVent/dialysis) and uploads them to GAS

How to run:
    conda activate medical
    python xai_multitask.py

SAMPLE_IDX = None  -> SHAP global mode; LIME is skipped (production LIME needs a patient)
SAMPLE_IDX = 5     -> LIME patient mode (sample 5); SHAP stays global
LIME needs STAY_ID or SAMPLE_IDX; no global LIME is produced.
"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.stdout.reconfigure(encoding='utf-8')

import os, pickle, json, requests, base64, io
import numpy as np
import torch, torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Settings ──────────────────────────────────────────────────────────
# 2026-11-10: 8,169-stay rebuild (DNR/20261109_rebuild8169, experiments/rebuild_8169/README.md); before: DNR/20251024_fix.
# XAI_BASE=...\20251024_fix reproduces the old uploads (shared window from experiments/cohort_1000/common_window.py).
FIX_DIR        = os.environ.get('XAI_BASE', _os.path.join(_ROOT, r'DNR\20261109_rebuild8169'))
SHAP_DICT_PATH = os.path.join(FIX_DIR, 'shap_dict.pkl')   # rebuild: experiments/rebuild_8169/xai_8169.py shap (same method as [8]SHAP)
DATA_DIR       = os.path.join(FIX_DIR, 'data', 'sample')
SCALED_DIR     = os.path.join(DATA_DIR, 'standard_data')   # standardized input the model was trained on
DRY_RUN        = os.environ.get('XAI_DRY_RUN', '').strip().lower() in ('1', 'true', 'yes', 'y')  # compute only, no upload
GAS_URL        = "YOUR_GAS_WEB_APP_URL/exec"
TASK_LIST      = ["DNR", "dod_30day", "Vasopressor", "InvasiveVent", "dialysis"]
XAI_METHODS    = ["SHAP", "LIME"]
SKIP_IMAGE     = False
TOP_N          = 10
ALL_TOP_N      = 20
STAY_ID        = None      # * stay_id of the patient to explain (int); None = use SAMPLE_IDX
SAMPLE_IDX     = None  # patient mode: index set by hand; None = global mode (STAY_ID takes precedence)
PATIENT_ID     = ""    # patient mode: GAS key prefix; set automatically from STAY_ID
N_LIME_SAMPLES = 100
# ──────────────────────────────────────────────────────────────────────

if os.environ.get("XAI_TASKS"):
    TASK_LIST = [t.strip() for t in os.environ["XAI_TASKS"].split(",") if t.strip()]
if os.environ.get("XAI_METHODS"):
    XAI_METHODS = [m.strip() for m in os.environ["XAI_METHODS"].split(",") if m.strip()]
if os.environ.get("XAI_STAY_ID"):
    STAY_ID = int(os.environ["XAI_STAY_ID"])
# 2026-11-17 (demo case; internal work report of 2026-11-17): XAI_WINDOW_DAY=D uploads the window that
# predicts ICU day D (daily rows D-4..D-2, demo_rolling_8169.py) under the key prefix "<stay_id>-dDD" instead of the
# last window under "<stay_id>". Unset = unchanged behaviour. Only for the rebuild data (xai_8169.common_window).
WINDOW_DAY = int(os.environ["XAI_WINDOW_DAY"]) if os.environ.get("XAI_WINDOW_DAY") else None
if os.environ.get("XAI_SAMPLE_IDX"):
    SAMPLE_IDX = int(os.environ["XAI_SAMPLE_IDX"])
if os.environ.get("XAI_SKIP_IMAGE"):
    SKIP_IMAGE = os.environ["XAI_SKIP_IMAGE"].strip().lower() in ("1", "true", "yes", "y")

print("=" * 60)
print("Loading shap_dict ...")
with open(SHAP_DICT_PATH, 'rb') as f:
    shap_dict = pickle.load(f)
print(f"  Tasks: {list(shap_dict.keys())}\n")

# ── Load the models (needed for LIME) ─────────────────────────────────

N_TEMPORAL = 126; N_STATIC = 145; SEQ_DAY = 3
INPUT_DIM  = N_TEMPORAL + N_STATIC
MODEL_PATH = _os.path.join(_ROOT, r'DNR\20250507\model_parm\STL\DNR\DNR_1')
device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class RNN_MTL(nn.Module):
    def __init__(self, input_dim, task_name_list, window_size=3, dropout_ratio=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout_ratio); self.relu = nn.ReLU(); self.sigmoid = nn.Sigmoid()
        self.task_name_list = task_name_list; self.num_tasks = len(task_name_list)
        hidden_dim = [256, 64]
        self.bi_lstm  = nn.LSTM(input_dim, hidden_dim[0], num_layers=2, batch_first=True, bidirectional=True)
        self.task_fc0 = nn.ModuleList([nn.Linear(hidden_dim[0]*window_size*2, hidden_dim[1]) for _ in range(self.num_tasks)])
        self.task_fc1 = nn.ModuleList([nn.Linear(hidden_dim[1], 1) for _ in range(self.num_tasks)])
    def forward(self, x):
        if isinstance(x, np.ndarray): x = torch.tensor(x, dtype=torch.float32)
        x = x.to(device); h, _ = self.bi_lstm(x); h = torch.relu(h); h = torch.flatten(h, start_dim=1)
        task_out = {}
        for i in range(self.num_tasks):
            name = self.task_name_list[i]; hi = self.task_fc0[i](h); hi = self.relu(hi)
            hi = self.dropout(hi); hi = self.task_fc1[i](hi); hi = self.sigmoid(hi); task_out[name] = hi
        return task_out[self.task_name_list[0]] if self.num_tasks == 1 else task_out

def unflatten(X_flat_in):
    n = X_flat_in.shape[0]; X3d = np.zeros((n, SEQ_DAY, INPUT_DIM), dtype=np.float32)
    for j in range(N_TEMPORAL):
        for k in range(SEQ_DAY): X3d[:, k, j] = X_flat_in[:, j*SEQ_DAY+k]
    for s in range(N_STATIC):
        val = X_flat_in[:, N_TEMPORAL*SEQ_DAY+s]
        for k in range(SEQ_DAY): X3d[:, k, N_TEMPORAL+s] = val
    return X3d

def flatten_like_shap(X3d):
    """As in the SHAP notebook: static features taken from day 2, divided by SEQ_DAY"""
    n = X3d.shape[0]
    Xf = np.zeros((n, N_TEMPORAL*SEQ_DAY+N_STATIC), dtype=np.float32)
    count = 0
    for j in range(N_TEMPORAL+N_STATIC):
        if j >= N_TEMPORAL:
            Xf[:, count] = X3d[:, 2, j].astype(np.float32) / SEQ_DAY
            count += 1
        else:
            for k in range(SEQ_DAY):
                Xf[:, count] = X3d[:, k, j].astype(np.float32)
                count += 1
    return Xf

# DNR model (for LIME)
print("Loading model for LIME ...")
lime_model = {}
for task in TASK_LIST:
    m = RNN_MTL(INPUT_DIM, [task]).to(device)
    try:
        task_model_path = MODEL_PATH.replace("DNR_1", task + "_1").replace("DNR\\DNR", task + "\\" + task)
        # try a few possible paths
        import os
        # the dod_30day folder is called dod_30d (not dod_30day)
        folder = "dod_30d" if task == "dod_30day" else task
        stl_base = os.path.join(FIX_DIR, 'model_parm', 'STL')
        candidates = [
            os.path.join(stl_base, folder, f"{task}_1"),
            os.path.join(stl_base, folder, f"{task}_1.zip"),  # dialysis is stored as zip
            MODEL_PATH.replace("DNR/DNR", f"{task}/{task}").replace("DNR\\DNR", f"{task}\\{task}"),
        ]
        loaded = False
        for cp in candidates:
            if os.path.exists(cp):
                m.load_state_dict(torch.load(cp, map_location='cpu')); m.eval()
                lime_model[task] = m; print(f"  {task}: {cp}"); loaded = True; break
        if not loaded:
            print(f"  {task}: model not found, skip LIME for this task")
    except Exception as e:
        print(f"  {task}: {e}")
print()

TASK_LABEL = {
    "DNR":          "DNR Risk",
    "dod_30day":    "30-day Mortality",
    "Vasopressor":  "Shock (Vasopressor)",
    "InvasiveVent": "Invasive Ventilation",
    "dialysis":     "Dialysis Need",
}

# ── Stay_ID lookup (builds the sample index of every task when STAY_ID is set) ──
_task_idx   = {}   # task -> valid sample index
_task_extra = {}   # task -> {'x_flat', 'x_3d'} when idx is outside shap_dict

if STAY_ID is not None:
    PATIENT_ID = str(STAY_ID) if WINDOW_DAY is None else f"{STAY_ID}-d{WINDOW_DAY:02d}"
    print(f"Looking up stay_id={STAY_ID} ...")
    for task in TASK_LIST:
        sid_path  = os.path.join(DATA_DIR, f'test_stay_ids_{task}.npy')
        testx_path = os.path.join(DATA_DIR, f'test_X_{task}.npy')
        if not os.path.exists(sid_path):
            print(f'  [{task}] test_stay_ids file not found, skip'); continue
        sids  = np.load(sid_path, allow_pickle=True)
        match = np.where(sids == int(STAY_ID))[0]
        if len(match) == 0:
            # 2026-11-10: the 1,000-patient cohort is test 500 + validation 500; validation patients are not used to fit
            # the model and the window is the shared window anyway, so they are accepted too
            vpath = os.path.join(DATA_DIR, f'validation_stay_ids_{task}.npy')
            if os.path.exists(vpath) and int(STAY_ID) in set(np.load(vpath, allow_pickle=True).astype(int).tolist()):
                _task_idx[task] = 0
                print(f'  [{task}] stay_id {STAY_ID} in the validation split (accepted; shared window used)'); continue
            print(f'  [{task}] stay_id {STAY_ID} not found in test or validation set'); continue
        idx    = int(match[-1])  # only used to confirm the patient is in this task's test set; the window itself = shared window (below)
        shap_n = shap_dict[task]['shap_data'].shape[0]
        _task_idx[task] = idx
        if idx >= shap_n:
            testx = np.load(testx_path)
            xf    = flatten_like_shap(testx[idx:idx+1])
            _task_extra[task] = {'x_flat': xf[0], 'x_3d': testx[idx:idx+1]}
            print(f'  [{task}] idx={idx} (outside shap_dict n={shap_n}, will compute on-the-fly)')
        else:
            print(f'  [{task}] idx={idx}')
    # 2026-11-08: ONE shared 3-day window for all 5 tasks (experiments/cohort_1000/common_window.py):
    # daily rows n-3..n-1 of the stay (the last 3 days before the ICU discharge/death day). Before, each task
    # used its own last stored window, so the 5 predictions of one patient often came from different days.
    if os.path.basename(FIX_DIR) == '20261109_rebuild8169':
        # 2026-11-10: rebuild data, scaler and SHAP background (experiments/rebuild_8169/xai_8169.py)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiments', 'rebuild_8169'))
        from xai_8169 import common_window, local_shap, lime_aligned
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiments', 'cohort_1000'))
        from common_window import common_window
        from run_common_window import local_shap, lime_aligned
    _cw = common_window(int(STAY_ID)) if WINDOW_DAY is None else common_window(int(STAY_ID), start_row=WINDOW_DAY - 4)
    _CASE_X3D = _cw['scaled']
    print(f"  shared window: daily rows {_cw['start_row'] + 1}-{_cw['start_row'] + 3} of {_cw['n_days']}")
    print()

def flatten_raw(X3d):
    """2026-10-21 fix: same column order as flatten_like_shap, but static features keep their raw value (not divided by 3).
    In shap_data the static features of DNR/dod_30day/Vasopressor are raw/3; feeding them to the model after unflatten turned age,
    APS III etc. into a third, so patient probabilities and LIME were wrong (mean difference 0.11-0.22). Patient probabilities and LIME
    now always use the raw test_X data."""
    n = X3d.shape[0]
    Xf = np.zeros((n, N_TEMPORAL*SEQ_DAY+N_STATIC), dtype=np.float32)
    c = 0
    for j in range(N_TEMPORAL):
        for k in range(SEQ_DAY):
            Xf[:, c] = X3d[:, k, j]; c += 1
    for j in range(N_TEMPORAL, N_TEMPORAL+N_STATIC):
        Xf[:, c] = X3d[:, 2, j]; c += 1
    return Xf

def _test_x(task):
    # 2026-11-04: standardized input. The model was trained on standard_data scalar_X; feeding the
    # unscaled test_X (as before) gave wrong probabilities and LIME weights
    return np.load(os.path.join(SCALED_DIR, f'test_scalar_X_{task}.npy')).astype(np.float32)

def _varying_static(task):
    """'Static' columns whose value differs across the 3 days (e.g. use_vent_acc). The 523-column layout
    keeps only day 3, so days 1-2 get the patient's own values back (found 2026-11-04; up to 0.11 shift)."""
    X = np.concatenate([np.load(os.path.join(SCALED_DIR, f'{sp}_scalar_X_{task}.npy')) for sp in ('train', 'test')])
    return [c for c in range(N_TEMPORAL, INPUT_DIM)
            if (X[:, 0, c] != X[:, 2, c]).any() or (X[:, 1, c] != X[:, 2, c]).any()]

def _eff_idx(task):
    """Return the valid sample index of this task (STAY_ID > SAMPLE_IDX > None)"""
    if STAY_ID is not None:
        return _task_idx.get(task, None)
    return SAMPLE_IDX

def make_bar_chart(feat_names_plot, vals_plot, title, x_label):
    colors = ["#e05c5c" if v >= 0 else "#5b8cdb" for v in vals_plot]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(feat_names_plot[::-1], vals_plot[::-1], color=colors[::-1])
    ax.axvline(0, color='white', linewidth=0.8)
    ax.set_xlabel(x_label, color='white')
    ax.set_title(title, color='white', fontsize=12)
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#444')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight'); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def make_beeswarm_chart(shap_vals, X_data, feat_names_all, top_idx, title):
    """SHAP beeswarm summary plot: top features × all samples, colored by feature value"""
    n_show = len(top_idx)
    fig, ax = plt.subplots(figsize=(7, max(4, n_show * 0.42)))
    cmap = plt.cm.RdYlBu_r
    for y_pos, fi in enumerate(top_idx[::-1]):
        sv = shap_vals[:, fi]
        fv = X_data[:, fi]
        fv_min, fv_max = fv.min(), fv.max()
        fv_norm = (fv - fv_min) / (fv_max - fv_min) if fv_max > fv_min else np.zeros_like(fv)
        rng = np.random.RandomState(int(fi))
        y_jitter = y_pos + rng.uniform(-0.35, 0.35, size=len(sv))
        ax.scatter(sv, y_jitter, c=cmap(fv_norm), s=6, alpha=0.5, linewidths=0)
    ax.axvline(0, color='white', linewidth=0.8, alpha=0.6)
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([feat_names_all[fi] for fi in top_idx[::-1]], fontsize=8)
    ax.set_xlabel("SHAP Value", color='white')
    ax.set_title(title, color='white', fontsize=11)
    # colorbar (blue = low, red = high)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.02)
    cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High'])
    cb.ax.yaxis.set_tick_params(color='white'); cb.outline.set_edgecolor('#444')
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='white', fontsize=7)
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')
    ax.tick_params(colors='white')
    for spine in ax.spines.values(): spine.set_edgecolor('#444')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight'); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ── Precompute the predicted probability of every task ────────────────
task_prob = {}   # task → {'prediction': 0/1, 'probability': float}
for task in TASK_LIST:
    if task not in lime_model:
        continue
    try:
        eff = _eff_idx(task) if STAY_ID is not None or SAMPLE_IDX is not None else None
        if eff is not None:
            # patient mode: the probability of that sample
            x3d = _CASE_X3D[None] if STAY_ID is not None else _test_x(task)[eff:eff+1]  # 2026-11-08: shared window
            with torch.no_grad():
                prob = float(lime_model[task](torch.from_numpy(x3d).float().to(device)).cpu().numpy().flatten()[0])
        else:
            # global mode: mean probability over the test set
            test_y_path = os.path.join(DATA_DIR, f"test_Y_{task}.npy")
            test_x_path = os.path.join(SCALED_DIR, f"test_scalar_X_{task}.npy")
            if not os.path.exists(test_x_path):
                continue
            X_test = np.load(test_x_path).astype(np.float32)  # (n, 3, 271)
            X_3d   = X_test  # already (n, seq, feat)
            with torch.no_grad():
                probs_all = lime_model[task](torch.from_numpy(X_3d).float().to(device)).cpu().numpy().flatten()
            prob = float(np.mean(probs_all))
        pred = 1 if prob >= 0.5 else 0
        task_prob[task] = {'prediction': pred, 'probability': round(prob, 4)}
    except Exception as e:
        print(f"  prob [{task}]: {e}")

# ── Main loop: task × method ──────────────────────────────────────────
for task in TASK_LIST:
    if task not in shap_dict:
        print(f"[SKIP] {task} not in shap_dict"); continue

    feat_imp_dict   = shap_dict[task]['feature_important_dict']
    shap_value      = shap_dict[task]['shap_value']
    X_flat          = shap_dict[task]['shap_data']
    full_feat_names = list(feat_imp_dict.keys())
    n_samples       = shap_value.shape[0]

    for method in XAI_METHODS:
        print(f"── [{task}] {method} ──")

        local_shap_map = None
        # ── SHAP ─────────────────────────────────────────────────────
        if method == "SHAP":
            vals = np.mean(shap_value, axis=0)
            sorted_feats = sorted(feat_imp_dict.items(), key=lambda x: x[1], reverse=True)
            if PATIENT_ID:
                print("  SHAP uses global task-level data; patient id is ignored for SHAP output.")
            feat_to_val = dict(zip(full_feat_names, vals))
            result = []
            for rank, (fn, _) in enumerate(sorted_feats[:TOP_N], 1):
                v = float(feat_to_val[fn]); d = "↑" if v >= 0 else "↓"
                result.append({"rank": rank, "feature": fn, "direction": d, "shap_mean": round(v, 4)})
                print(f"  {rank:2d}. {fn} {d}  ({v:+.4f})")
            all_result = [{"rank": r, "feature": fn, "direction": "↑" if float(feat_to_val[fn]) >= 0 else "↓",
                           "shap_mean": round(float(feat_to_val[fn]), 4)}
                          for r, (fn, _) in enumerate(sorted_feats[:ALL_TOP_N], 1)]
            top_feat_indices = [list(full_feat_names).index(fn) for fn, _ in sorted_feats[:TOP_N]]
            img = make_beeswarm_chart(shap_value, X_flat, full_feat_names,
                                      top_feat_indices,
                                      f"SHAP Top {TOP_N} - {TASK_LABEL.get(task, task)}")
            xai_key = "shap_mean"

        # ── LIME ─────────────────────────────────────────────────────
        elif method == "LIME":
            if task not in lime_model:
                print(f"  SKIP (no model)"); continue
            try:
                from lime import lime_tabular
            except ImportError:
                print("  SKIP (lime not installed)"); continue

            model_t = lime_model[task]
            var_static = _varying_static(task)
            eff0 = _eff_idx(task)
            row3d = (_CASE_X3D if STAY_ID is not None else _test_x(task)[eff0]) if eff0 is not None else None
            def predict_proba_fn(X_in, _m=model_t, _t=task):
                X3d = unflatten(X_in.astype(np.float32))
                if row3d is not None and var_static:
                    X3d[:, :2, var_static] = row3d[:2, var_static]
                with torch.no_grad():
                    out = _m(torch.from_numpy(X3d))
                p1 = out.cpu().numpy().flatten()
                return np.column_stack([1-p1, p1])

            X_lime = flatten_raw(_test_x(task))  # 2026-11-04: LIME background = the task's test set, standardized; 2026-10-21: background and patient both use raw static features
            explainer = lime_tabular.LimeTabularExplainer(
                X_lime, feature_names=full_feat_names, mode='classification', discretize_continuous=True,
                random_state=42)  # 2026-10-20: fixed seed, as in the paper experiments (common.py), so results are reproducible

            eff = _eff_idx(task)
            if eff is None:
                print("  SKIP (LIME requires STAY_ID or SAMPLE_IDX; global LIME is disabled)")
                continue
            if eff is not None:
                if eff >= X_lime.shape[0]:
                    print(f"  [{task}] LIME idx={eff} out of range, skip"); continue
                x_sample = flatten_raw(row3d[None])[0]  # 2026-11-08: shared window (= X_lime[eff] when SAMPLE_IDX is used)
                # check: flattened row + days 1-2 kept reproduces the model's real prediction
                assert abs(predict_proba_fn(x_sample[None])[0, 1] - task_prob[task]['probability']) < 1e-3, 'flatten/unflatten mismatch'
                exp = explainer.explain_instance(x_sample, predict_proba_fn,
                                                 num_features=len(full_feat_names), labels=(1,))
                w = np.zeros(len(full_feat_names)); w_abs = np.zeros(len(full_feat_names))
                for fi, wt in exp.local_exp[1]: w[fi] = wt; w_abs[fi] = abs(wt)
            top_idx = np.argsort(w_abs)[::-1]
            # weight_share = |weight| / sum of |weights| over all features; Code.gs buildLimeUncertaintySkill() uses it (2026-10-20)
            w_total = float(w_abs.sum()) or 1.0
            result = []
            for rank, fi in enumerate(top_idx[:TOP_N], 1):
                v = float(w[fi]); d = "↑" if v >= 0 else "↓"
                result.append({"rank": rank, "feature": full_feat_names[fi], "direction": d,
                                "shap_mean": round(v, 4), "value": round(v, 4),
                                "weight_share": round(float(w_abs[fi]) / w_total, 6)})
                print(f"  {rank:2d}. {full_feat_names[fi]} {d}  ({v:+.4f})")
            all_result = [{"rank": r, "feature": full_feat_names[fi], "direction": "↑" if float(w[fi]) >= 0 else "↓",
                           "shap_mean": round(float(w[fi]), 4), "value": round(float(w[fi]), 4),
                           "weight_share": round(float(w_abs[fi]) / w_total, 6)}
                          for r, fi in enumerate(top_idx[:ALL_TOP_N], 1)]
            img = make_bar_chart([r["feature"] for r in result], [r["shap_mean"] for r in result],
                                 f"LIME Top {TOP_N} - {TASK_LABEL.get(task, task)}", "Mean LIME Weight")
            local_shap_map = None
            if STAY_ID is not None:
                # 2026-11-08: this patient's own SHAP on the same window, LIME-aligned 523 columns
                # (run_common_window.py: GradientExplainer, same background as the global SHAP, nsamples 200).
                # Stored: LIME top-20 features + this patient's SHAP top-30.
                sv = lime_aligned(local_shap(model_t, task, row3d[None]), var_static)[0]
                keep = [r["feature"] for r in all_result] + [full_feat_names[i] for i in np.argsort(-np.abs(sv))[:30]]
                local_shap_map = {fn: round(float(sv[full_feat_names.index(fn)]), 6) for fn in dict.fromkeys(keep)}
                # 2026-11-10: total |SHAP| over all 523 columns, for Flag 3 (share carried by the LIME top-5)
                local_shap_map["__abs_total__"] = round(float(np.abs(sv).sum()), 6)

        # ── Upload to GAS ─────────────────────────────────────────────
        payload = {"action": "setTopFeatures", "task": task, "xaiMethod": method,
                   "topFeatures": result, "allTopFeatures": all_result,
                   "imageData": "" if SKIP_IMAGE else img}
        if PATIENT_ID and method != "SHAP":
            if os.environ.get("XAI_LEGACY_PATIENT_TASK_KEYS", "").strip().lower() in ("1", "true", "yes", "y"):
                payload["task"] = f"{PATIENT_ID}_{task}"
            else:
                payload["patientId"] = PATIENT_ID
        if method == "LIME" and PATIENT_ID and local_shap_map:
            payload["localShap"] = local_shap_map
        if task in task_prob and (method != "SHAP" or not PATIENT_ID):
            payload["prediction"]  = task_prob[task]['prediction']
            payload["probability"] = task_prob[task]['probability']
        if DRY_RUN:
            os.makedirs('xai_dry_run', exist_ok=True)
            fn = f"xai_dry_run/{PATIENT_ID or 'global'}_{task}_{method}.json"
            json.dump({k: v for k, v in payload.items() if k != 'imageData'}, open(fn, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            print(f'  -> DRY RUN, saved {fn}' + chr(10)); continue
        resp = requests.post(GAS_URL, data=json.dumps(payload),
                             headers={"Content-Type": "application/json"}, timeout=30)
        resp_text = resp.text[:80]
        # quota exceeded: retry automatically without the image
        if "超出資源儲存空間配額" in resp.text or "quota" in resp.text.lower():
            print(f"  → GAS quota exceeded, retrying without image ...")
            payload["imageData"] = ""
            resp = requests.post(GAS_URL, data=json.dumps(payload),
                                 headers={"Content-Type": "application/json"}, timeout=30)
            resp_text = "(no image) " + resp.text[:60]
        print(f"  → GAS {resp.status_code}  {resp_text}\n")

print("All tasks done.")
