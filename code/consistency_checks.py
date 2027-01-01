#!/usr/bin/env python3
"""Consistency checks on cached artifacts (no API calls).

1. Standalone matcher accuracy at a common 0.5 threshold (entry + unique
   protocols), LR scorer vs Ditto.
2. Fragment-ablation pairs that actually escalate under routing thresholds.
3. Merge precision vs L2 cost: deployed Layer-1 merge bucket vs the pure
   judge, plus a theta_m sweep showing how precision recovers with cost.

Output: results/consistency_checks.json
"""
import json, os
from collections import defaultdict
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda n: json.load(open(os.path.join(BASE, n)))
out = {}

sp = R('results/scored_pairs.json')
pids = [p['pair_id'] for p in sp]
N = len(pids)
gt = {e['pair_id']: (1 if e['final_label'] == 'same' else 0)
      for e in R('data/minec_ground_truth_v2.json')['records']}
gold = np.array([gt[p] for p in pids])
ck = R('results/checkpoints_v3/glm-5-turbo_checkpoint.json')
L2 = np.array([{'same': 1, 'different': 0}.get(ck.get(p, {}).get('verdict', ''), -1) for p in pids])
lr_p = np.array(R('results/classifier_operating_points_gt2.json')['oof_probabilities']['lr'])
ds = R('data/dataset_v3_cleaned.json')
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}
groups = defaultdict(list)
for pid in pids:
    groups[frozenset(vid_of[pid])].append(pid)
idx = {pid: i for i, pid in enumerate(pids)}
canon = np.zeros(N, bool)
for g in groups.values():
    canon[idx[g[0]]] = True

# --- R3-4: common 0.5 threshold, standalone accuracy ---
# ditto_oof.npz predates GT v2: its stored y reflects the v1 gold (8/2591 label
# diffs after the v2 refresh). Accuracy below is computed against v2 gold.
d = np.load(os.path.join(BASE, 'results/ditto_oof.npz'))
dp, dy = d['proba'], d['y']
out['ditto_label_version_note'] = {
    'y_vs_gt2_mismatches': int((dy != gold).sum()),
    'note': 'ditto_oof.npz stores v1-era labels; accuracy computed against GT v2'}
out['r3_4_common_threshold'] = {}
for name, p in (('LR', lr_p), ('Ditto', dp)):
    for prot, m in (('entry', np.ones(N, bool)), ('unique', canon)):
        acc = float(((p[m] >= 0.5).astype(int) == gold[m]).mean() * 100)
        out['r3_4_common_threshold'][f'{name}_{prot}'] = round(acc, 2)

# --- R3-7: fragment pairs reaching L2 under routing thresholds ---
fck = R('results/fragment_ablation_v2_checkpoint.json')
i290 = np.array([idx[k] for k in fck if k in idx])
out['r3_7_fragment_escalation'] = {'checkpoint_pairs': len(fck), 'mapped': int(len(i290))}
for label, tm, tr in (('deployed_0.85_0.05', 0.85, 0.05), ('clf_ablation_0.91_0.03', 0.91, 0.03)):
    esc = int(((lr_p[i290] > tr) & (lr_p[i290] < tm)).sum())
    out['r3_7_fragment_escalation'][label] = {'escalate': esc, 'total': int(len(i290))}

# --- R3-2: merge precision vs cost ---
l2m = (L2 == 1) & canon
glm_prec = float(gold[l2m].mean() * 100)
out['r3_2_merge_precision'] = {
    'pure_judge': {'merges': int(l2m.sum()), 'precision': round(glm_prec, 2),
                   'false_merges': int((gold[l2m] == 0).sum())},
    'l1_merge_bucket': {}, 'theta_m_sweep': []}
for tm, tr, name in ((0.85, 0.05, 'deployed'), (0.91, 0.03, 'clf_ablation')):
    mb = canon & (lr_p >= tm)
    prec = float(gold[mb].mean() * 100)
    fm = int((gold[mb] == 0).sum())
    icpt = canon & ((lr_p >= tm) | (lr_p <= tr))
    cost = 100 - icpt.sum() / canon.sum() * 100
    out['r3_2_merge_precision']['l1_merge_bucket'][name] = {
        'theta': f'{tm}/{tr}', 'merges': int(mb.sum()), 'precision': round(prec, 2),
        'false_merges': fm, 'l2_cost_pct': round(float(cost), 1)}
for tm in np.arange(0.86, 1.001, 0.01):
    mb = canon & (lr_p >= tm)
    if mb.sum() == 0:
        continue
    prec = float(gold[mb].mean() * 100)
    fm = int((gold[mb] == 0).sum())
    icpt = canon & ((lr_p >= tm) | (lr_p <= 0.05))
    cost = 100 - icpt.sum() / canon.sum() * 100
    out['r3_2_merge_precision']['theta_m_sweep'].append(
        {'theta_m': round(float(tm), 2), 'merges': int(mb.sum()),
         'precision': round(prec, 2), 'false_merges': fm,
         'l2_cost_pct': round(float(cost), 1)})
    if prec >= glm_prec:
        break

path = os.path.join(BASE, 'results/consistency_checks.json')
json.dump(out, open(path, 'w'), indent=1)
print(json.dumps(out, indent=1))
print(f'\nwritten: {path}')
