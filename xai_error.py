# -*- coding: utf-8 -*-
"""
xai_error.py — error analysis: FP/FN feature analysis + model metrics uploaded to GAS

How to run:
    conda activate medical
    python xai_error.py
"""
import os as _os  # 2026-11-17: project root from this file's location (or env MIMIC_ROOT); no personal paths
_ROOT = _os.environ.get('MIMIC_ROOT') or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__))))
import sys
sys.stdout.reconfigure(encoding='utf-8')

import os, pickle, json, requests, base64, io
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from sklearn.metrics import (confusion_matrix, roc_auc_score, accuracy_score,
                             f1_score, precision_score, recall_score, brier_score_loss)
from sklearn.tree import DecisionTreeClassifier

# ── Settings ──────────────────────────────────────────────────────────
# 2026-11-04: fixed pipeline (DNR/20251024_fix); 20250507 is not touched
FIX_DIR        = _os.path.join(_ROOT, r'DNR\20251024_fix')
SHAP_DICT_PATH = FIX_DIR + r'\shap_dict.pkl'
DATA_DIR       = FIX_DIR + r'\data\sample'
SCALED_DIR     = DATA_DIR + r'\standard_data'   # standardized input the model was trained on
MODEL_BASE     = FIX_DIR + r'\model_parm\STL'
DRY_RUN        = os.environ.get('XAI_DRY_RUN', '').strip().lower() in ('1', 'true', 'yes', 'y')
GAS_URL        = "YOUR_GAS_WEB_APP_URL/exec"
PRED_THR       = 0.5
TOP_FEAT_N     = 20

TASK_LIST = ["DNR", "dod_30day", "Vasopressor", "InvasiveVent", "dialysis"]

TASK_CFG = {
    "DNR": {
        "test_x":     DATA_DIR + r"\test_X_DNR.npy",
        "test_y":     DATA_DIR + r"\test_Y_DNR.npy",
        "model_path": MODEL_BASE + r"\DNR\DNR_1",
    },
    "dod_30day": {
        "test_x":     DATA_DIR + r"\test_X_dod_30day.npy",
        "test_y":     DATA_DIR + r"\test_Y_dod_30day.npy",
        "model_path": MODEL_BASE + r"\dod_30d\dod_30day_1",
    },
    "Vasopressor": {
        "test_x":     DATA_DIR + r"\test_X_Vasopressor.npy",
        "test_y":     DATA_DIR + r"\test_Y_Vasopressor.npy",
        "model_path": MODEL_BASE + r"\Vasopressor\Vasopressor_1",
    },
    "InvasiveVent": {
        "test_x":     DATA_DIR + r"\test_X_InvasiveVent.npy",
        "test_y":     DATA_DIR + r"\test_Y_InvasiveVent.npy",
        "model_path": MODEL_BASE + r"\InvasiveVent\InvasiveVent_1",
    },
    "dialysis": {
        "test_x":     DATA_DIR + r"\test_X_dialysis.npy",
        "test_y":     DATA_DIR + r"\test_Y_dialysis.npy",
        "model_path": MODEL_BASE + r"\dialysis\dialysis_1",
    },
}

TASK_LABEL = {
    "DNR":          "DNR Risk",
    "dod_30day":    "30-day Mortality",
    "Vasopressor":  "Shock (Vasopressor)",
    "InvasiveVent": "Invasive Ventilation",
    "dialysis":     "Dialysis Need",
}

FLAT_FEAT_NAMES_CSV = DATA_DIR + r'\full_feature_name.csv'

N_TEMPORAL = 126
N_STATIC   = 145
SEQ_DAY    = 3
INPUT_DIM  = N_TEMPORAL + N_STATIC
# ──────────────────────────────────────────────────────────────────────

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class RNN_MTL(nn.Module):
    def __init__(self, input_dim, task_name_list, window_size=3, dropout_ratio=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout_ratio)
        self.relu    = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.task_name_list = task_name_list
        self.num_tasks      = len(task_name_list)
        hidden_dim = [256, 64]
        self.bi_lstm  = nn.LSTM(input_dim, hidden_dim[0], num_layers=2,
                                batch_first=True, bidirectional=True)
        self.task_fc0 = nn.ModuleList([
            nn.Linear(hidden_dim[0] * window_size * 2, hidden_dim[1])
            for _ in range(self.num_tasks)])
        self.task_fc1 = nn.ModuleList([
            nn.Linear(hidden_dim[1], 1) for _ in range(self.num_tasks)])

    def forward(self, x):
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32)
        x = x.to(device)
        h, _ = self.bi_lstm(x)
        h = torch.relu(h)
        h = torch.flatten(h, start_dim=1)
        task_out = {}
        for i in range(self.num_tasks):
            name = self.task_name_list[i]
            hi = self.task_fc0[i](h); hi = self.relu(hi)
            hi = self.dropout(hi);    hi = self.task_fc1[i](hi)
            hi = self.sigmoid(hi);    task_out[name] = hi
        return task_out[self.task_name_list[0]] if self.num_tasks == 1 else task_out

def unflatten(X_flat_in):
    n   = X_flat_in.shape[0]
    X3d = np.zeros((n, SEQ_DAY, INPUT_DIM), dtype=np.float32)
    for j in range(N_TEMPORAL):
        for k in range(SEQ_DAY):
            X3d[:, k, j] = X_flat_in[:, j * SEQ_DAY + k]
    for s in range(N_STATIC):
        val = X_flat_in[:, N_TEMPORAL * SEQ_DAY + s]
        for k in range(SEQ_DAY):
            X3d[:, k, N_TEMPORAL + s] = val
    return X3d

def flatten(X3d):
    n      = X3d.shape[0]
    X_flat = np.zeros((n, N_TEMPORAL * SEQ_DAY + N_STATIC), dtype=np.float32)
    for j in range(N_TEMPORAL):
        for k in range(SEQ_DAY):
            X_flat[:, j * SEQ_DAY + k] = X3d[:, k, j]
    for s in range(N_STATIC):
        X_flat[:, N_TEMPORAL * SEQ_DAY + s] = X3d[:, 0, N_TEMPORAL + s]
    return X_flat

def compute_metrics(y_true, y_pred, probs):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel() if len(np.unique(y_true)) == 2 else (0,0,0,0)
    spec = round(float(tn / (tn + fp)), 4) if (tn + fp) > 0 else 0.0
    loss_val = round(float(
        nn.BCELoss()(torch.tensor(probs, dtype=torch.float32),
                     torch.tensor(y_true.astype(np.float32)))), 4)
    return {
        "auroc":       round(float(roc_auc_score(y_true, probs)), 4),
        "acc":         round(float(accuracy_score(y_true, y_pred)), 4),
        "f1":          round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pre":         round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":      round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": spec,
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "loss":        loss_val,
    }

def make_beeswarm_chart(shap_vals, X_data, feat_names, top_idx, title):
    n_show = len(top_idx)
    fig, ax = plt.subplots(figsize=(7, max(4, n_show * 0.42)))
    cmap = plt.cm.RdYlBu_r
    for y_pos, fi in enumerate(top_idx[::-1]):
        sv = shap_vals[:, fi]; fv = X_data[:, fi]
        fv_min, fv_max = fv.min(), fv.max()
        fv_norm = (fv - fv_min) / (fv_max - fv_min) if fv_max > fv_min else np.zeros_like(fv)
        rng = np.random.RandomState(int(fi))
        y_j = y_pos + rng.uniform(-0.35, 0.35, size=len(sv))
        ax.scatter(sv, y_j, c=cmap(fv_norm), s=6, alpha=0.5, linewidths=0)
    ax.axvline(0, color='white', linewidth=0.8, alpha=0.6)
    ax.set_yticks(range(n_show))
    ax.set_yticklabels([feat_names[fi] for fi in top_idx[::-1]], fontsize=8)
    ax.set_xlabel("SHAP Value", color='white')
    ax.set_title(title, color='white', fontsize=11)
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

def build_error_tree(X_flat, is_error, feat_names, max_depth=3, title="Error Analysis Tree"):
    """Train a shallow DecisionTree to find feature subgroups where the model errs, drawn like
    the Responsible-AI-Toolbox ErrorAnalysisDashboard tree (count/total nodes,
    grey-to-red error-rate scale, blue split boxes), and return the rule of every leaf for the LLM analysis."""
    n = len(is_error)
    min_leaf = max(20, int(0.03 * n))
    clf = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=42)
    clf.fit(X_flat, is_error)
    tree_ = clf.tree_

    # ── Layout: leaves in order along x; internal node x = mean of its children ──
    xpos, ypos = {}, {}
    leaf_counter = [0]
    def assign_pos(node_id, depth):
        ypos[node_id] = -depth
        left, right = tree_.children_left[node_id], tree_.children_right[node_id]
        if left == -1 and right == -1:
            xpos[node_id] = leaf_counter[0]
            leaf_counter[0] += 1
        else:
            assign_pos(left, depth + 1)
            assign_pos(right, depth + 1)
            xpos[node_id] = (xpos[left] + xpos[right]) / 2.0
    assign_pos(0, 0)

    # Note: tree_.value holds class proportions, not counts (depends on the sklearn version);
    # the sample count is n_node_samples, and the error count is derived from the proportion.
    node_ids = list(range(tree_.node_count))
    stats = {}
    for nid in node_ids:
        vals  = tree_.value[nid][0]
        total = int(tree_.n_node_samples[nid])
        rate  = float(vals[1]) if len(vals) > 1 else 0.0
        err   = int(round(rate * total))
        stats[nid] = (err, total, rate)

    rates = [stats[nid][2] for nid in node_ids]
    vmin, vmax = min(rates), max(rates)
    if vmax - vmin < 1e-6: vmax = vmin + 1e-6
    cmap = mcolors.LinearSegmentedColormap.from_list("err_rate", ["#3a3d55", "#c0392b"])
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    max_x  = max(leaf_counter[0] - 1, 1)
    fig_w  = max(6, (max_x + 1) * 1.6)
    fig_h  = max(4, (max_depth + 1) * 1.9)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('#1e1e2e'); ax.set_facecolor('#1e1e2e')

    node_r = 0.32
    def pos(nid): return (xpos[nid] * 1.6, ypos[nid] * 1.9)

    for nid in node_ids:
        left, right = tree_.children_left[nid], tree_.children_right[nid]
        if left == -1: continue
        x0, y0 = pos(nid)
        for child in (left, right):
            x1, y1 = pos(child)
            ax.plot([x0, x1], [y0 - node_r, y1 + node_r], color="#5a5d75",
                     lw=1.4, zorder=1, solid_capstyle='round')
        feat  = feat_names[tree_.feature[nid]]
        thr   = tree_.threshold[nid]
        label = f"{feat} ≤ {thr:.2f}"
        ax.annotate(label, xy=(x0, y0 - 0.95), ha='center', va='center',
                    fontsize=7.5, color='white',
                    bbox=dict(boxstyle="round,pad=0.35", fc="#2f6fb3", ec="none"), zorder=2)

    for nid in node_ids:
        x, y = pos(nid)
        err, total, rate = stats[nid]
        circ = mpatches.Circle((x, y), node_r, facecolor=cmap(norm(rate)),
                                edgecolor="#8fb8e8", linewidth=1.3,
                                linestyle=(0, (3, 2)), zorder=3)
        ax.add_patch(circ)
        ax.text(x, y, f"{err}/{total}", ha='center', va='center',
                 fontsize=7.5, color='white', fontweight='bold', zorder=4)

    ax.set_xlim(-1, max_x * 1.6 + 1)
    ax.set_ylim(min(ypos.values()) * 1.9 - 1.3, 1.0)
    ax.axis('off')
    ax.set_title(title, color='white', fontsize=11, pad=14)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    img_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    # ── Collect the condition path of every leaf, sorted by error rate, for the LLM ──
    leaf_rules = []
    def collect_path(node_id, conds):
        left, right = tree_.children_left[node_id], tree_.children_right[node_id]
        if left == -1 and right == -1:
            err, total, rate = stats[node_id]
            leaf_rules.append({
                "path":       " AND ".join(conds) if conds else "(All samples)",
                "errorCount": err, "total": total, "errorRate": round(rate, 4),
            })
            return
        feat, thr = feat_names[tree_.feature[node_id]], tree_.threshold[node_id]
        collect_path(left,  conds + [f"{feat} ≤ {thr:.2f}"])
        collect_path(right, conds + [f"{feat} > {thr:.2f}"])
    collect_path(0, [])
    leaf_rules.sort(key=lambda r: r['errorRate'], reverse=True)

    # ── Features the tree actually splits on, top 3 by importance, for the PDP ──
    importances  = clf.feature_importances_
    ranked_idx   = np.argsort(importances)[::-1]
    top_pdp_idx  = [int(i) for i in ranked_idx if importances[i] > 0][:3]

    return img_b64, leaf_rules, top_pdp_idx

def compute_pdp(model, X3d_scaled, X3d_raw, feature_indices, feat_names, grid_size=25):
    """Global Partial Dependence: set one feature to a grid value for every test row and average the
    model's prediction. 2026-11-04: works on the 3-day array directly (no flatten/unflatten, so the
    'static' columns that change over the days keep their other days), feeds the model the
    STANDARDIZED value, and reports the grid in original units (affine map raw -> scaled per column)."""
    results = []
    for fi in feature_indices:
        if fi < N_TEMPORAL * SEQ_DAY:
            j, days = fi // SEQ_DAY, [fi % SEQ_DAY]
        else:
            j, days = N_TEMPORAL + (fi - N_TEMPORAL * SEQ_DAY), list(range(SEQ_DAY))
        raw = X3d_raw[:, days[-1], j]
        lo, hi = np.percentile(raw, 5), np.percentile(raw, 95)
        if hi <= lo:
            lo, hi = float(raw.min()), float(raw.max())
        grid = np.linspace(lo, hi, grid_size)
        r_all, z_all = X3d_raw[:, :, j].ravel(), X3d_scaled[:, :, j].ravel()
        slope, icpt = np.polyfit(r_all, z_all, 1) if np.ptp(r_all) > 0 else (0.0, float(z_all.mean()))
        means = []
        for g in grid:
            X3d_mod = X3d_scaled.copy()
            X3d_mod[:, days, j] = slope * g + icpt
            with torch.no_grad():
                p = model(torch.from_numpy(X3d_mod)).cpu().numpy().flatten()
            means.append(float(p.mean()))
        results.append({
            "feature":  str(feat_names[fi]),
            "grid":     [round(float(g), 4) for g in grid],
            "meanPred": [round(float(m), 4) for m in means],
        })
    return results

def make_pdp_chart(pdp_curves, title):
    n = len(pdp_curves)
    if n == 0:
        return ""
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, curve in zip(axes, pdp_curves):
        ax.plot(curve['grid'], curve['meanPred'], color='#7eb8f7',
                 linewidth=2, marker='o', markersize=3)
        ax.set_xlabel(curve['feature'], color='white', fontsize=8.5)
        ax.set_ylabel('Mean Predicted Prob.', color='white', fontsize=8)
        ax.tick_params(colors='white', labelsize=7.5)
        ax.set_facecolor('#1e1e2e')
        ax.grid(alpha=0.15, color='#666')
        for spine in ax.spines.values(): spine.set_edgecolor('#444')
    fig.suptitle(title, color='white', fontsize=11)
    fig.patch.set_facecolor('#1e1e2e')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=110, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ── Load shap_dict ────────────────────────────────────────────────────
print("=" * 60)
print("Loading shap_dict ...")
with open(SHAP_DICT_PATH, 'rb') as f:
    shap_dict = pickle.load(f)
print(f"  Tasks: {list(shap_dict.keys())}\n")

# ── Main loop over the tasks ──────────────────────────────────────────
for task in TASK_LIST:
    print(f"── [{task}] ──")
    cfg = TASK_CFG[task]

    # data
    X_3d   = np.load(cfg['test_x']).astype(np.float32)   # (n, 3, 271) original units: error tree, PDP axis
    X_3d_s = np.load(cfg['test_x'].replace(DATA_DIR, SCALED_DIR).replace('test_X_', 'test_scalar_X_')).astype(np.float32)  # model input (2026-11-04)
    X_flat = flatten(X_3d)                                # (n, 523)
    y_true = np.load(cfg['test_y']).flatten()

    # feature names: from shap_dict if present, otherwise flat names built from the CSV
    if task in shap_dict:
        feat_imp_dict   = shap_dict[task]['feature_important_dict']
        full_feat_names = np.array(list(feat_imp_dict.keys()))
        shap_value      = shap_dict[task]['shap_value']
        X_shap          = shap_dict[task]['shap_data']
    else:
        import pandas as _pd
        _base_names = _pd.read_csv(FLAT_FEAT_NAMES_CSV, nrows=0).columns.tolist()
        _N_TEMPORAL, _N_STATIC, _SEQ = 126, 145, 3
        _flat = []
        for n in _base_names[:_N_TEMPORAL]:
            for d in range(1, _SEQ+1): _flat.append(f"{n}_D{d}")
        for n in _base_names[_N_TEMPORAL:]:
            _flat.append(n)
        full_feat_names = np.array(_flat)
        feat_imp_dict   = {n: 1.0 for n in full_feat_names}
        shap_value      = None
        X_shap          = None
    print(f"  X: {X_flat.shape}, y: {y_true.shape}, pos={np.sum(y_true==1)}, neg={np.sum(y_true==0)}")

    # model inference
    model = RNN_MTL(INPUT_DIM, [task]).to(device)
    model.load_state_dict(torch.load(cfg['model_path'], map_location='cpu'))
    model.eval()
    with torch.no_grad():
        probs = model(torch.from_numpy(X_3d_s)).cpu().numpy().flatten()
    y_pred = (probs >= PRED_THR).astype(int)

    TP_idx = np.where((y_true == 1) & (y_pred == 1))[0]
    FP_idx = np.where((y_true == 0) & (y_pred == 1))[0]
    FN_idx = np.where((y_true == 1) & (y_pred == 0))[0]
    TN_idx = np.where((y_true == 0) & (y_pred == 0))[0]
    counts = {"TP": int(len(TP_idx)), "FP": int(len(FP_idx)),
              "FN": int(len(FN_idx)), "TN": int(len(TN_idx)),
              "total": int(len(y_true))}
    print(f"  TP={counts['TP']}, FP={counts['FP']}, FN={counts['FN']}, TN={counts['TN']}")

    # metrics
    metrics_after = compute_metrics(y_true, y_pred, probs)
    metrics       = {"after": metrics_after}
    print(f"  AUROC={metrics_after['auroc']}, F1={metrics_after['f1']}, Recall={metrics_after['recall']}")

    # error-analysis decision tree (replaces the old confusion matrix / FP-FN feature table / filter analysis)
    is_error = (y_pred != y_true).astype(int)
    img_tree, tree_rules, pdp_feat_idx = build_error_tree(
        X_flat, is_error, full_feat_names, max_depth=3,
        title=f"Error Analysis Tree - {TASK_LABEL.get(task, task)}"
    )
    if tree_rules:
        top_rule = tree_rules[0]
        print(f"  Tree top error subgroup: {top_rule['path']} "
              f"(error rate={top_rule['errorRate']*100:.1f}%, {top_rule['errorCount']}/{top_rule['total']})")

    # PDP (global partial dependence of the top 3 features the tree splits on)
    if pdp_feat_idx:
        pdp_curves = compute_pdp(model, X_3d_s, X_3d, pdp_feat_idx, full_feat_names, grid_size=25)
        img_pdp = make_pdp_chart(pdp_curves, title=f"Partial Dependence - {TASK_LABEL.get(task, task)}")
        print(f"  PDP generated for: {[c['feature'] for c in pdp_curves]}")
    else:
        pdp_curves, img_pdp = [], ""
        print(f"  PDP: skipped (tree had no informative splits)")

    # SHAP scatter plot
    if shap_value is not None:
        sorted_feats = sorted(feat_imp_dict.items(), key=lambda x: x[1], reverse=True)
        top_shap_idx = [int(np.where(full_feat_names == fn)[0][0]) for fn, _ in sorted_feats[:TOP_FEAT_N]
                        if fn in full_feat_names]
        img_shap = make_beeswarm_chart(shap_value, X_shap, full_feat_names,
                                       top_shap_idx, f"SHAP Top {TOP_FEAT_N} - {TASK_LABEL.get(task, task)}")
        print(f"  SHAP beeswarm generated")
    else:
        img_shap = ""
        print(f"  SHAP: skipped (not in shap_dict)")

    # upload to GAS
    payload = {
        "action":         "setErrorAnalysis",
        "task":           task,
        "metrics":        metrics,
        "counts":         counts,
        "errorTreeImage": img_tree,
        "errorTreeRules": tree_rules,
        "pdpImage":       img_pdp,
        "pdpCurves":      pdp_curves,
        "shapImage":      img_shap,
    }
    if DRY_RUN:
        os.makedirs('xai_dry_run', exist_ok=True)
        json.dump({k: v for k, v in payload.items() if not k.endswith('Image')}, open(f'xai_dry_run/error_{task}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('  -> DRY RUN' + chr(10)); continue
    resp = requests.post(GAS_URL, data=json.dumps(payload),
                         headers={"Content-Type": "application/json"}, timeout=30)
    print(f"  → GAS {resp.status_code}  {resp.text[:80]}\n")

print("All tasks done.")
