#!/usr/bin/env python3
"""generate_pareto_frontier_unique.py — unique-pair protocol variant of
generate_pareto_frontier.py. Identical sweep grids and plotting; all metrics
restricted to the 2,427 canonical unique pairs (first entry of each duplicate
group). Fixed-L1 curve recomputed from fixed scores on the same grid (the
entry-level dual_threshold_sweep rows are entry-protocol aggregates).

Outputs (unique-protocol versions, do not overwrite entry artifacts):
  results/pareto_frontier_unique_gt2.json
  results/pareto_frontier_unique.pdf
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.join(os.path.dirname(__file__), '..')
R = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(R, 'scored_pairs.json')))
pids = [p['pair_id'] for p in scored]
y_all = np.array([p['label'] for p in scored])
fs_all = np.array([p['l1_score_v2'] for p in scored])
N_all = len(pids)

ds = json.load(open(os.path.join(BASE, 'data', 'dataset_v3_cleaned.json')))
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}
from collections import defaultdict
groups = defaultdict(list)
for pid in pids:
    groups[frozenset(vid_of[pid])].append(pid)
idx = {pid: i for i, pid in enumerate(pids)}
canon_mask = np.zeros(N_all, bool)
for g in groups.values():
    canon_mask[idx[g[0]]] = True
assert canon_mask.sum() == 2427

d = np.load(os.path.join(R, 'oof_probabilities.npz'))
lr_all, rf_all = d['lr_proba'], d['rf_proba']

_ck = json.load(open(os.path.join(R, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')))
def _l2v(pid):
    v = str(_ck.get(pid, {}).get('verdict', '')).strip().lower()
    return 1 if v == 'same' else (0 if v == 'different' else -1)
glm_all = np.array([_l2v(p['pair_id']) for p in scored])

y, lr, rf, glm, fs = y_all[canon_mask], lr_all[canon_mask], rf_all[canon_mask], glm_all[canon_mask], fs_all[canon_mask]
N = len(y)
print(f"N unique = {N}")
L2_ACC = round(float((glm == y).mean() * 100), 1)
print(f"L2_ACC unique = {L2_ACC}")

def sweep(proba, y, merge_grid, reject_grid, glm):
    points = []
    for mt in merge_grid:
        for rt in reject_grid:
            if rt >= mt:
                continue
            decided = (proba >= mt) | (proba <= rt)
            n_decided = int(decided.sum())
            if n_decided == 0:
                continue
            preds = np.where(proba <= rt, 0, np.where(proba >= mt, 1, -1))
            correct = int((preds[decided] == y[decided]).sum())
            acc = correct / n_decided * 100
            intercept = n_decided / N * 100
            esc = ~decided
            l2_correct = int((glm[esc] == y[esc]).sum())
            pipeline = (correct + l2_correct) / N * 100
            points.append({'merge_t': round(float(mt), 3), 'reject_t': round(float(rt), 3),
                           'interception': round(intercept, 1), 'l1_accuracy': round(acc, 1),
                           'pipeline': round(pipeline, 1)})
    return points

merge_grid = np.arange(0.50, 1.001, 0.05)
reject_grid = np.arange(0.00, 0.501, 0.05)
lr_points = sweep(lr, y, merge_grid, reject_grid, glm)
rf_points = sweep(rf, y, merge_grid, reject_grid, glm)
# fixed: score space [-1,1], same style grid
fixed_points = sweep(fs, y, np.arange(0.50, 0.951, 0.05), np.arange(-1.0, 0.451, 0.05), glm)
print(f"points: LR {len(lr_points)}, RF {len(rf_points)}, fixed {len(fixed_points)}")

def pareto_envelope(points, bin_width=2.0):
    intercepts = [p['interception'] for p in points]
    lo, hi = min(intercepts), max(intercepts)
    bins = np.arange(lo, hi + bin_width, bin_width)
    frontier = []
    for b in bins:
        in_bin = [p for p in points if abs(p['interception'] - b) < bin_width]
        if not in_bin:
            continue
        frontier.append(max(in_bin, key=lambda p: p['l1_accuracy']))
    return sorted(frontier, key=lambda p: p['interception'])

lr_f, rf_f, fixed_f = map(pareto_envelope, (lr_points, rf_points, fixed_points))

out = {'protocol': 'unique pairs (2,427, first entry canonical); grids identical to entry-protocol script',
       'l2_accuracy': L2_ACC, 'n_unique': N,
       'lr_all_points': lr_points, 'rf_all_points': rf_points, 'fixed_all_points': fixed_points,
       'lr_frontier': lr_f, 'rf_frontier': rf_f, 'fixed_frontier': fixed_f}
OUT_JSON = os.path.join(R, 'pareto_frontier_unique_gt2.json')
json.dump(out, open(OUT_JSON, 'w'), indent=2)

fig, ax = plt.subplots(figsize=(8, 5.5))
def plot_frontier(ax, frontier, color, label, marker):
    ax.plot([p['interception'] for p in frontier], [p['l1_accuracy'] for p in frontier],
            color=color, linewidth=2.2, marker=marker, markersize=5, label=label, zorder=3)
plot_frontier(ax, fixed_f, '#2196F3', 'Fixed L1 (hand-tuned score)', 'o')
plot_frontier(ax, lr_f, '#E53935', 'Unified LR (OOF, 5-fold CV)', 's')
plot_frontier(ax, rf_f, '#43A047', 'Random Forest (OOF, 5-fold CV)', '^')
ax.axhline(y=L2_ACC, color='#9E9E9E', linestyle='--', linewidth=1.5, alpha=0.8, zorder=2)
ax.text(2, L2_ACC + 0.5, f'L2: GLM-5-Turbo = {L2_ACC}%', fontsize=9, color='#616161')
ax.set_xlabel('L1 Interception Rate (%)', fontsize=12)
ax.set_ylabel('L1 Accuracy on Intercepted Pairs (%)', fontsize=12)
ax.set_title('L1 Accuracy vs. Interception Rate (Pareto Frontier)', fontsize=13, fontweight='bold')
ax.set_xlim(0, 100)
ax.set_ylim(60, 100)
ax.legend(fontsize=10, loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
OUT_PDF = os.path.join(R, 'pareto_frontier_unique.pdf')
plt.savefig(OUT_PDF, format='pdf', bbox_inches='tight', dpi=300)
print(f"Saved: {OUT_JSON}, {OUT_PDF}")
plt.close()
