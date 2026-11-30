#!/usr/bin/env python3
"""classifier_operating_points_unique.py — unique-pair protocol for the
classifier-ablation table (P/R/F1 + all columns).

OOF probabilities are loaded FROZEN from classifier_operating_points_gt2.json
(no retraining — exactly the deployed artifact); thresholds frozen at the
published operating points. Entry-level replay must reproduce the published
table exactly (fidelity gate) before unique-level numbers are reported.

Output: results/classifier_operating_points_unique_gt2.json
"""
import json, os
from collections import defaultdict
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = lambda n: json.load(open(os.path.join(BASE, 'results', n)))

sp = R('scored_pairs.json')
pids = [p['pair_id'] for p in sp]
N = len(pids)
gt = {e['pair_id']: (1 if e['final_label'] == 'same' else 0)
      for e in R('../data/minec_ground_truth_v2.json')['records']}
gold = np.array([gt[p] for p in pids])
ck = R('checkpoints_v3/glm-5-turbo_checkpoint.json')
L2 = np.array([{'same': 1, 'different': 0}.get(ck.get(p, {}).get('verdict', ''), -1) for p in pids])
fs = np.array([p['l1_score_v2'] for p in sp])

co = R('classifier_operating_points_gt2.json')
lr_p = np.array(co['oof_probabilities']['lr'])
rf_p = np.array(co['oof_probabilities']['rf'])

ds = R('../data/dataset_v3_cleaned.json')
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}
groups = defaultdict(list)
for pid in pids:
    groups[frozenset(vid_of[pid])].append(pid)
idx = {pid: i for i, pid in enumerate(pids)}
canon = np.zeros(N, bool)
for g in groups.values():
    canon[idx[g[0]]] = True
assert canon.sum() == 2427

ROWS = {'unified_lr': (lr_p, 0.91, 0.03), 'random_forest': (rf_p, 1.0, 0.0),
        'fixed_l1': (fs, 0.74, -1.0)}

def evaluate(scores, mt, rt, mask):
    pred = np.full(N, -1); pred[scores >= mt] = 1; pred[scores <= rt] = 0
    it = (pred != -1) & mask
    esc = (pred == -1) & mask
    n = int(mask.sum())
    l1c = int((pred[it] == gold[it]).sum()); l1n = int(it.sum())
    l2ok = int(((L2 == gold) & esc).sum())
    final = np.where(pred != -1, pred, np.where(L2 >= 0, L2, -1))
    finalm = final[mask]; goldm = gold[mask]
    tp = int(((finalm == 1) & (goldm == 1)).sum())
    fp = int(((finalm == 1) & (goldm == 0)).sum()) + int(((finalm == -1) & (goldm == 0)).sum())
    fn = int(((finalm != 1) & (goldm == 1)).sum())
    P = tp / (tp + fp) * 100; Rc = tp / (tp + fn) * 100
    return {'l1_accuracy': round(l1c / l1n * 100, 1),
            'interception': round(l1n / n * 100, 1),
            'pipeline_strict': round((l1c + l2ok) / n * 100, 1),
            'llm_cost': round(esc.sum() / n * 100, 1),
            'precision': round(P, 1), 'recall': round(Rc, 1),
            'f1': round(2 * P * Rc / (P + Rc), 1),
            'n_decided': l1n}

out = {'protocol': 'unique entity pairs, first entry canonical; OOF probs and thresholds frozen',
       'n_unique': 2427, 'rows': {}, 'fidelity_fails': []}
allmask = np.ones(N, bool)
for name, (scores, mt, rt) in ROWS.items():
    ent = evaluate(scores, mt, rt, allmask)
    pub = co[name]
    for k in ('l1_accuracy', 'interception', 'pipeline_strict', 'llm_cost', 'precision', 'recall', 'f1'):
        if ent[k] != pub[k]:
            out['fidelity_fails'].append((name, k, ent[k], pub[k]))
    uni = evaluate(scores, mt, rt, canon)
    out['rows'][name] = {'entry': ent, 'unique': uni}

# pure L2
for tag, mask in (('entry', allmask), ('unique', canon)):
    l2m, gm = L2[mask], gold[mask]
    l2ok = int((l2m == gm).sum()); unres = int((l2m == -1).sum())
    tp = int(((l2m == 1) & (gm == 1)).sum())
    fp = int(((l2m == 1) & (gm == 0)).sum()) + int(((l2m == -1) & (gm == 0)).sum())
    fn = int(((l2m != 1) & (gm == 1)).sum())
    P = tp / (tp + fp) * 100; Rc = tp / (tp + fn) * 100
    d = {'pipeline_strict': round(l2ok / int(mask.sum()) * 100, 2), 'unresolved': unres,
         'precision': round(P, 1), 'recall': round(Rc, 1),
         'f1': round(2 * P * Rc / (P + Rc), 1)}
    if tag == 'entry':
        if d['pipeline_strict'] != co['pure_l2']['pipeline_strict'] or d['precision'] != co['pure_l2']['precision'] \
           or d['recall'] != co['pure_l2']['recall'] or d['f1'] != co['pure_l2']['f1']:
            out['fidelity_fails'].append(('pure_l2', 'entry', d, co['pure_l2']))
    out.setdefault('pure_l2', {})[tag] = d

# rf zero fraction unique
out['rf_zero_fraction_pct_unique'] = round((rf_p[canon] == 0).mean() * 100, 1)

json.dump(out, open(os.path.join(BASE, 'results', 'classifier_operating_points_unique_gt2.json'), 'w'), indent=1)
print('fidelity_fails:', out['fidelity_fails'])
for name, r in out['rows'].items():
    print(name, 'unique:', r['unique'])
print('pure_l2 unique:', out['pure_l2']['unique'])
print('rf_zero_frac unique:', out['rf_zero_fraction_pct_unique'])
