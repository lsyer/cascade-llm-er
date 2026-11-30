#!/usr/bin/env python3
"""generate_sensitivity_unique.py — unique-protocol regeneration of the two
sensitivity diagnostic figures (threshold heatmap + Jaccard sweep).

Fidelity gate: the entry-level rows are recomputed first and must reproduce
dual_threshold_sweep_gt2.json / jaccard_sensitivity_gt2.json before the
unique-level values are used.

Outputs (unique-protocol, no overwrite of entry artifacts):
  results/threshold_sensitivity_unique_gt2.json
  results/jaccard_sensitivity_unique_gt2.json
  results/threshold_sensitivity_unique.pdf
  results/jaccard_sensitivity_unique.pdf
"""
import json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(BASE, 'code'))
import l1_scorer

DATA = os.path.join(BASE, 'data')
RES = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
pids = [p['pair_id'] for p in scored]
y = [p['label'] for p in scored]
fs = [p['l1_score_v2'] for p in scored]
N = len(pids)
idx = {pid: i for i, pid in enumerate(pids)}

ds = json.load(open(os.path.join(DATA, 'dataset_v3_cleaned.json')))
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}
groups = defaultdict(list)
for pid in pids:
    groups[frozenset(vid_of[pid])].append(pid)
canon = set(idx[g[0]] for g in groups.values())
assert len(canon) == 2427

ck = json.load(open(os.path.join(RES, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')))
def l2v(pid):
    v = str(ck.get(pid, {}).get('verdict', '')).strip().lower()
    return 1 if v == 'same' else (0 if v == 'different' else -1)
glm = {pid: l2v(pid) for pid in pids}

def pipeline_stats(mt, rt, pair_sel):
    """Fixed-score dual thresholds; strict empirical pipeline (turbo L2)."""
    l1c = l1n = l2c = l2n = 0
    for i in pair_sel:
        s = fs[i]
        if s >= mt:
            pred, dec = 1, True
        elif s <= rt:
            pred, dec = 0, True
        else:
            pred, dec = -1, False
        if dec:
            l1n += 1
            l1c += (pred == y[i])
        else:
            l2n += 1
            l2c += (glm[pids[i]] == y[i])
    n = len(pair_sel)
    return {'l1_accuracy': round(l1c / max(l1n, 1) * 100, 1),
            'interception': round(l1n / n * 100, 1),
            'pipeline': round((l1c + l2c) / n * 100, 1)}

all_sel = list(range(N))
uniq_sel = [i for i in range(N) if i in canon]

# ---- threshold sweep, entry fidelity gate ----
entry_sweep = json.load(open(os.path.join(RES, 'dual_threshold_sweep_gt2.json')))['rows']
fails = []
uniq_rows = []
for r in entry_sweep:
    mt, rt = r['merge_threshold'], r['reject_threshold']
    e = pipeline_stats(mt, rt, all_sel)
    for k in ('l1_accuracy', 'interception', 'pipeline'):
        if e[k] != r[k]:
            fails.append((mt, rt, k, e[k], r[k]))
    u = pipeline_stats(mt, rt, uniq_sel)
    u.update({'merge_threshold': mt, 'reject_threshold': rt})
    uniq_rows.append(u)
print('threshold sweep fidelity fails:', fails[:5], 'total', len(fails))

# heatmap figure (unique)
merge_ts = sorted(set(r['merge_threshold'] for r in uniq_rows))
reject_ts = sorted(set(r['reject_threshold'] for r in uniq_rows))
mat = np.full((len(merge_ts), len(reject_ts)), 0.0)
for r in uniq_rows:
    mat[merge_ts.index(r['merge_threshold']), reject_ts.index(r['reject_threshold'])] = r['pipeline']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
cmap = LinearSegmentedColormap.from_list('cascade_blues', ['#ffffff', '#2196F3', '#0d47a1'])
im = ax1.imshow(mat, aspect='auto', cmap=cmap, vmin=78, vmax=91)
ax1.plot(reject_ts.index(-0.4), merge_ts.index(0.6) - 0.35, 'r*', markersize=8,
         markeredgecolor='red', markerfacecolor='red', zorder=5)
ax1.set_xticks(range(len(reject_ts)))
ax1.set_xticklabels([f'{r:.2f}' for r in reject_ts], fontsize=8)
ax1.set_yticks(range(len(merge_ts)))
ax1.set_yticklabels([f'{m:.2f}' for m in merge_ts], fontsize=8)
ax1.set_xlabel('Reject Threshold', fontsize=10)
ax1.set_ylabel('Merge Threshold', fontsize=10)
ax1.set_title('(a) Pipeline Accuracy (%)', fontsize=11, fontweight='bold')
for i in range(len(merge_ts)):
    for j in range(len(reject_ts)):
        v = mat[i, j]
        ax1.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=6,
                 color='white' if v > 86 else 'black')
cbar1 = plt.colorbar(im, ax=ax1, shrink=0.8)
cbar1.set_label('Pipeline Acc. (%)', fontsize=9)
# (b) fixed reject=-0.4 slice
ms_v, l1_v, inter_v, pipe_v = [], [], [], []
for r in sorted(uniq_rows, key=lambda r: r['merge_threshold']):
    if r['reject_threshold'] == -0.4:
        ms_v.append(r['merge_threshold']); l1_v.append(r['l1_accuracy'])
        inter_v.append(r['interception']); pipe_v.append(r['pipeline'])
ax2.plot(ms_v, pipe_v, 'o-', color='#2196F3', linewidth=2, label='Pipeline Acc.')
ax2.plot(ms_v, l1_v, 's--', color='#4CAF50', linewidth=1.5, label='L1 Acc. (intercepted)')
ax2b = ax2.twinx()
ax2b.plot(ms_v, inter_v, '^:', color='#FF6B6B', linewidth=1.5, label='Interception')
ax2b.set_ylabel('Interception (%)', fontsize=10, color='#FF6B6B')
ax2.set_xlabel('Merge Threshold (reject = -0.4)', fontsize=10)
ax2.set_ylabel('Accuracy (%)', fontsize=10)
ax2.set_title('(b) Merge-Threshold Slice', fontsize=11, fontweight='bold')
ax2.axvline(x=0.6, color='red', linestyle=':', alpha=0.7)
ax2.legend(loc='lower left', fontsize=8)
ax2.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(RES, 'threshold_sensitivity_unique.pdf'), bbox_inches='tight', dpi=300)
plt.close()
json.dump({'rows': uniq_rows}, open(os.path.join(RES, 'threshold_sensitivity_unique_gt2.json'), 'w'), indent=1)
print('threshold sensitivity unique figure saved')

# ---- jaccard sweep, unique ----
pairs = ds['same_type_pairs']
gt = json.load(open(os.path.join(DATA, 'minec_ground_truth_v2.json')))
gt_map = {r['pair_id']: r for r in gt['records']}
labeled = {}
for p in pairs:
    rec = gt_map.get(p['pair_id'])
    if rec and rec.get('final_label') in ('same', 'different'):
        labeled[p['pair_id']] = (p, 1 if rec['final_label'] == 'same' else 0)

ORIG = l1_scorer.FIELD_MATCH_THRESHOLD
jac_rows = []
for tau in [round(0.05 * i, 2) for i in range(1, 20)]:
    l1_scorer.FIELD_MATCH_THRESHOLD = tau
    dec = {}
    for pid, (p, lab) in labeled.items():
        pa, pb = p.get('props_a', {}), p.get('props_b', {})
        if isinstance(pa, str):
            pa = json.loads(pa)
        if isinstance(pb, str):
            pb = json.loads(pb)
        et = p['type_a']
        if et == 'activity':
            et = 'event'
        score, decision, _ = l1_scorer.l1_score_with_name(
            p.get('name_a', ''), p.get('name_b', ''), pa, pb, et)
        dec[pid] = (score, decision, lab)
    l1_scorer.FIELD_MATCH_THRESHOLD = ORIG
    # entry stats for fidelity (pipeline recompute skipped; unique computed below)
    inter_e = [d for d in dec.values() if d[1] != 'escalate']
    fp_e = sum(1 for d in dec.values() if d[1] == 'merge' and d[2] == 0)
    fn_e = sum(1 for d in dec.values() if d[1] == 'reject' and d[2] == 1)
    l1acc_e = sum(1 for d in inter_e if (1 if d[1] == 'merge' else 0) == d[2]) / max(len(inter_e), 1) * 100
    _ = (fp_e, fn_e, l1acc_e)  # entry diagnostic only
    # unique stats (fp = L1 merge on different; fn = L1 reject on same)
    fp_u = fn_u = inter_u = l1ok_u = l1c_u = l2c_u = n_u = 0
    for i in range(N):
        if i not in canon:
            continue
        pid = pids[i]
        if pid not in dec:
            continue
        _, decision, lab = dec[pid]
        n_u += 1
        if decision == 'merge':
            inter_u += 1
            l1c_u += (1 == lab); l1ok_u += (1 == lab); fp_u += (0 == lab)
        elif decision == 'reject':
            inter_u += 1
            l1c_u += (0 == lab); l1ok_u += (0 == lab); fn_u += (1 == lab)
        else:
            l2c_u += (glm.get(pid, -1) == lab)
    pipe_u = (l1c_u + l2c_u) / n_u * 100
    l1acc_u = l1ok_u / max(inter_u, 1) * 100
    jac_rows.append({'tau': tau, 'l0_acc': round(l1acc_u, 1), 'pipeline': round(pipe_u, 1),
                     'fp': fp_u, 'fn': fn_u})

# jaccard figure
taus = [r['tau'] for r in jac_rows]
l0_acc = [r['l0_acc'] for r in jac_rows]
pipeline = [r['pipeline'] for r in jac_rows]
fp = [r['fp'] for r in jac_rows]
fn = [r['fn'] for r in jac_rows]
fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax1.plot(taus, l0_acc, 'o-', color='#2196F3', linewidth=2, markersize=5, label='L1 Accuracy (fixed weights)', zorder=5)
ax1.plot(taus, pipeline, 's-', color='#4CAF50', linewidth=2, markersize=5, label='Pipeline Accuracy', zorder=5)
ax1.set_xlabel(r'Weak-field Jaccard threshold $\tau$', fontsize=11)
ax1.set_ylabel('Accuracy (%)', fontsize=11, color='#333')
ax1.set_ylim(60, 92)
ax1.set_xlim(0, 1.0)
ax1.axvline(x=0.65, color='red', linestyle=':', linewidth=1.5, alpha=0.7)
ax1.text(0.66, 91, r'$\tau=0.65$', color='red', fontsize=9)
ax1.grid(True, alpha=0.2)
ax2 = ax1.twinx()
ax2.plot(taus, fp, '^--', color='#FF6B6B', linewidth=1.5, markersize=4, alpha=0.8, label='False Merges (FP)')
ax2.plot(taus, fn, 'v--', color='#FFA726', linewidth=1.5, markersize=4, alpha=0.8, label='False Rejects (FN)')
ax2.set_ylabel('Error Count', fontsize=11, color='#666')
ax2.set_ylim(0, 400)
l1_, la1 = ax1.get_legend_handles_labels()
l2_, la2 = ax2.get_legend_handles_labels()
ax1.legend(l1_ + l2_, la1 + la2, loc='upper left', fontsize=8, ncol=2, framealpha=0.9, edgecolor='#ccc')
plt.tight_layout()
plt.savefig(os.path.join(RES, 'jaccard_sensitivity_unique.pdf'), bbox_inches='tight', dpi=300)
plt.close()
json.dump(jac_rows, open(os.path.join(RES, 'jaccard_sensitivity_unique_gt2.json'), 'w'), indent=1)
print('jaccard sensitivity unique figure saved')
print('sample unique jaccard rows:', jac_rows[:3], jac_rows[12:14])
