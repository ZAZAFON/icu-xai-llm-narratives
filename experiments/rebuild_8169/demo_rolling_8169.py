# -*- coding: utf-8 -*-
"""Demo case (A), 2026-11-17 (1111 meeting: "change over consecutive days"; user: one patient for the day-by-day trajectory). No API calls.
Rolling 3-day windows for the 1,000 cohort patients: window k = daily rows k..k+2, k = 0..n-4 (the label day k+3 must
exist), same preprocessing as stage_windows / common_window in xai_8169.py (correction_DNR, first-day columns, rebuild
scaler) and the same 5 single-task models. The last window (k = n-4) is the one used on the website and in the
experiments. Output: xai/demo_rolling.json (all trajectories) + printed candidate list for choosing the demo patient.
Candidate rule (fixed before looking): >= 7 daily rows (>= 4 windows), and the largest change of any task between the
first and the last window; ties broken by stay_id."""
import json, os, sys
import numpy as np, pandas as pd, joblib, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xai_8169 as X

TASKS = X.TASKS
df = pd.read_csv(X.FULL_STEP2)
scaler = joblib.load(X.SCALER)
cases = [c for c in json.load(open(X.CASES)) if c.get('group', 'main1000') == 'main1000']
models = {t: X.load_model(t) for t in TASKS}
out = []
for c in cases:
    P = df[df['stay_id'] == c['stay_id']].reset_index(drop=True)
    n = len(P)
    P = X.rc.add_first_day_columns(X.rc.correction_DNR(P))
    vals = P.loc[:, ~P.columns.isin(X.rc.EXCLUDED)].values.astype(np.float64)
    sc = scaler.transform(vals).astype(np.float32)
    ks = list(range(0, n - X.rc.WINDOW))
    W = np.stack([sc[k:k + X.rc.WINDOW] for k in ks])
    with torch.no_grad():
        prob = {t: models[t](torch.from_numpy(W).to(X.device)).cpu().numpy().ravel().round(4).tolist() for t in TASKS}
    lab = {t: [None if pd.isna(P[t].iloc[k + X.rc.WINDOW]) else int(P[t].iloc[k + X.rc.WINDOW]) for k in ks] for t in TASKS}
    out.append({'stay_id': int(c['stay_id']), 'split': c.get('split'), 'n_days': n, 'windows': ks, 'prob': prob, 'labels': lab})
json.dump(out, open(os.path.join(X.OUT, 'demo_rolling.json'), 'w'), indent=0)
rows = []
for r in out:
    if r['n_days'] >= 7:
        ch = {t: r['prob'][t][-1] - r['prob'][t][0] for t in TASKS}
        t = max(ch, key=lambda t: abs(ch[t]))
        rows.append((abs(ch[t]), r['stay_id'], r['n_days'], t, r['prob'][t][0], r['prob'][t][-1]))
rows.sort(key=lambda x: (-x[0], x[1]))
print('patients', len(out), 'with >= 7 days', len(rows))
for x in rows[:15]:
    print(f'{x[1]} days={x[2]} {x[3]}: {x[4]:.2f} -> {x[5]:.2f}')


def plot(stay_id, path, lang='zh'):
    """Risk of the 5 tasks by window; x = ICU day predicted (label day k+4, days counted from 1)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(r'C:\Windows\Fonts\msjh.ttc')
    plt.rcParams.update({'font.family': 'Microsoft JhengHei' if lang == 'zh' else 'DejaVu Sans', 'font.size': 11})
    r = next(x for x in json.load(open(os.path.join(X.OUT, 'demo_rolling.json'))) if x['stay_id'] == stay_id)
    lab = {'zh': {'DNR': 'DNR', 'dod_30day': '30 天死亡率', 'Vasopressor': '休克（升壓劑）', 'InvasiveVent': '侵入性呼吸器', 'dialysis': '洗腎'},
           'en': {'DNR': 'DNR', 'dod_30day': '30-day mortality', 'Vasopressor': 'Vasopressor', 'InvasiveVent': 'Invasive ventilation', 'dialysis': 'Dialysis'}}[lang]
    col = {'DNR': '#7B3FA0', 'dod_30day': '#C0392B', 'Vasopressor': '#E08A1E', 'InvasiveVent': '#2F6DB5', 'dialysis': '#2E8B57'}
    day = [k + 4 for k in r['windows']]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for t in TASKS:
        ax.plot(day, [v * 100 for v in r['prob'][t]], marker='o', ms=4, lw=2, color=col[t], label=lab[t])
    ax.axhline(65, color='#5F6368', ls='--', lw=1)
    ax.text(day[-1], 62, '高風險參考線 65%' if lang == 'zh' else 'High-risk reference 65%', fontsize=9, color='#5F6368', ha='right', va='top')
    ax.set_ylim(0, 105); ax.set_xticks(day)
    ax.set_xlabel('預測的 ICU 日（用前 3 天資料）' if lang == 'zh' else 'ICU day predicted (from the previous 3 days)')
    ax.set_ylabel('預測機率 (%)' if lang == 'zh' else 'Predicted probability (%)')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color='#E8EAED'); ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=9.5)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_story(stay_id, path, lang='zh', marks=None):
    """Demo timeline (2026-11-17): predicted risks by day (top) and the actual status from the labels (bottom strip).
    The website shows only the last window, marked on the axis."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(r'C:\Windows\Fonts\msjh.ttc')
    plt.rcParams.update({'font.family': 'Microsoft JhengHei', 'font.size': 11})
    r = next(x for x in json.load(open(os.path.join(X.OUT, 'demo_rolling.json'))) if x['stay_id'] == stay_id)
    en = lang == 'en'  # 2026-11-18: English version for the English manuscript
    lab = ({'DNR': 'DNR', 'dod_30day': '30-day mortality', 'Vasopressor': 'Shock (vasopressor)', 'InvasiveVent': 'Invasive ventilation',
            'dialysis': 'Dialysis'} if en else
           {'DNR': 'DNR', 'dod_30day': '30 天死亡率', 'Vasopressor': '休克（升壓劑）', 'InvasiveVent': '侵入性呼吸器', 'dialysis': '洗腎'})
    col = {'DNR': '#7B3FA0', 'dod_30day': '#C0392B', 'Vasopressor': '#E08A1E', 'InvasiveVent': '#2F6DB5', 'dialysis': '#2E8B57'}
    day = [k + 4 for k in r['windows']]
    fig, (ax, st) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={'height_ratios': [4, 1.3], 'hspace': 0.08})
    for t in TASKS:
        ax.plot(day, [v * 100 for v in r['prob'][t]], marker='o', ms=4, lw=2, color=col[t], label=lab[t])
    ax.axhline(65, color='#5F6368', ls='--', lw=1)
    if en:  # the longer English label would cross the curves at the left; put it above the line where it is free
        ax.text(day[0] - 0.3, 66.5, 'High-risk\nreference 65%', fontsize=9, color='#5F6368', va='bottom', linespacing=1.1)
    else:
        ax.text(day[0] - 0.3, 62, '高風險參考線 65%', fontsize=9, color='#5F6368', va='top')
    if marks:  # {ICU day: label}, the days uploaded to the website for the demo screenshots
        for d0, m in marks.items():
            ax.axvspan(d0 - 0.4, d0 + 0.4, color='#FFF3C4', zorder=0)
            ax.text(d0, 103, m, ha='center', fontsize=9, color='#5F6368')
    else:
        ax.axvspan(day[-1] - 0.4, day[-1] + 0.4, color='#FFF3C4', zorder=0)
        ax.text(day[-1], 103, 'Window shown on the website' if en else '網站顯示的時間窗', ha='center', fontsize=9, color='#5F6368')
    ax.set_ylim(0, 108); ax.set_ylabel('Predicted probability (%)' if en else '預測機率 (%)')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color='#E8EAED'); ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.04), ncol=5, frameon=False, fontsize=9.5)
    rows = ([('Vasopressor', 'Actual: vasopressor'), ('InvasiveVent', 'Actual: ventilation'), ('DNR', 'Actual: DNR recorded')] if en else
            [('Vasopressor', '實際：使用升壓劑'), ('InvasiveVent', '實際：使用呼吸器'), ('DNR', '實際：已有 DNR 紀錄')])
    for j, (t, name) in enumerate(rows):
        for d, y in zip(day, r['labels'][t]):
            st.add_patch(plt.Rectangle((d - 0.45, j - 0.35), 0.9, 0.7, color=col[t] if y == 1 else '#EEEEEE', lw=0))
    st.set_yticks(range(len(rows)), [n for _, n in rows], fontsize=9.5); st.set_ylim(-0.6, len(rows) - 0.4)
    st.set_xticks(day); st.set_xlabel('ICU day (each point predicts that day from the previous 3 days)' if en else
                                      'ICU 第幾天（每點用前 3 天資料預測當天）')
    for s in ('top', 'right', 'left'):
        st.spines[s].set_visible(False)
    st.tick_params(axis='y', length=0)
    fig.savefig(path, dpi=200, bbox_inches='tight'); plt.close(fig)
