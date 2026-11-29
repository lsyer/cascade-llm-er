#!/usr/bin/env python3
"""significance_equal_budget_unique.py — P1-2 amendment: duplicate-removed (unique
entity-pair) protocol for the equal-budget McNemar table.

Motivation: v1 pair generator produced 164 duplicate entity-pair entries
(328/2,591 = 12.7% of the scored set; see v2_benchmark/audit_v1_duplicates.py).
This script replays the EXACT winning configurations of the archived
entry-level table (fidelity gate on entry-level first), then deduplicates to
2,427 unique entity pairs (first entry canonical) and reports the unique-level
accuracy and exact two-sided binomial McNemar vs ours.

Output: results/significance_equal_budget_unique_gt2.json
"""
import json, os, math
from collections import defaultdict
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
pair_ids = [p['pair_id'] for p in scored]
y = np.array([p['label'] for p in scored])
N = len(y)

ds = json.load(open(os.path.join(BASE, 'data', 'dataset_v3_cleaned.json')))
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}

# unique-pair canonical mask
groups = defaultdict(list)
for pid in pair_ids:
    groups[frozenset(vid_of[pid])].append(pid)
canon_mask = np.zeros(N, bool)
for key, g in groups.items():
    canon_mask[pair_ids.index(g[0])] = True
Nu = int(canon_mask.sum())
assert Nu == 2427, Nu

ckpt = json.load(open(os.path.join(RES, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')))
def l2(pid):
    v = str(ckpt.get(pid, {}).get('verdict', '')).strip().lower()
    return 1 if v == 'same' else (0 if v == 'different' else -1)
l2lab = np.array([l2(pid) for pid in pair_ids])
l2_valid = l2lab != -1
l2_correct = np.where(l2_valid, (l2lab == y).astype(int), 0)

proba = np.load(os.path.join(RES, 'oof_probabilities.npz'))['lr_proba']
l1_argmax = (proba >= 0.5).astype(int)

def pair_correct(esc):
    ok = np.zeros(N, int)
    int_ = ~esc
    ok[int_] = (l1_argmax[int_] == y[int_]).astype(int)
    ok[esc] = l2_correct[esc]
    return ok

def stats(esc):
    ok = pair_correct(esc)
    return {'strict_acc_pct': float(round(ok.sum() / N * 100, 2)),
            'unique_acc_pct': float(round(ok[canon_mask].sum() / Nu * 100, 2)),
            'llm_cost_pct': float(round(esc.mean() * 100, 2))}

def mcnemar_exact(ok_a, ok_b):
    b = int(np.sum(ok_a & ~ok_b)); c = int(np.sum(~ok_a & ok_b))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    pv = 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return b, c, min(pv, 1.0)

# ---- sweeps, identical to significance_equal_budget.py ----
rng = np.random.default_rng(42)
perm = rng.permutation(N)
b1 = []
for budget in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
    k = int(N * budget / 100)
    m = np.zeros(N, bool); m[perm[:k]] = True
    s = stats(m); s.update({'budget_pct': budget})
    b1.append((m, s))

conf = np.maximum(proba, 1 - proba)
b2 = []
for c in [round(0.5 + 0.002 * i, 4) for i in range(251)]:
    m = conf < c
    if m.sum() == 0:
        continue
    s = stats(m); s.update({'confidence_threshold': c})
    b2.append((m, s))

eps = 1e-12
ent = -proba * np.log2(proba + eps) - (1 - proba) * np.log2(1 - proba + eps)
b3 = []
for h in [round(0.002 * i, 4) for i in range(501)]:
    m = ent > h
    if m.sum() == 0:
        continue
    s = stats(m); s.update({'entropy_threshold': h})
    b3.append((m, s))

def ours_mask(mt, rt):
    return (proba < mt) & (proba > rt)

archived = json.load(open(os.path.join(RES, 'budget_table_gt2.json')))

out = {'convention': 'strict; unique entity-pair level (2,427 pairs, first entry canonical); '
                      'exact two-sided binomial McNemar',
       'n_entries': N, 'n_unique': Nu,
       'tiers': {}}
all_fidelity_ok = True
for b_ in ('20', '30', '50', '70', '90'):
    budget = int(b_)
    tier = {}
    cands = [(m, s) for m, s in b1 if s['budget_pct'] <= budget]
    rand_m, rand_s = max(cands, key=lambda t: t[1]['strict_acc_pct'])
    tier['random'] = {'entry_acc': rand_s['strict_acc_pct'], 'unique_acc': rand_s['unique_acc_pct'],
                      'fidelity_ok': rand_s['strict_acc_pct'] == archived[b_]['random']}
    all_fidelity_ok &= tier['random']['fidelity_ok']

    cands = [(m, s) for m, s in b2 if s['llm_cost_pct'] <= budget]
    conf_m, conf_s = max(cands, key=lambda t: t[1]['strict_acc_pct'])
    tier['confidence'] = {'entry_acc': conf_s['strict_acc_pct'], 'unique_acc': conf_s['unique_acc_pct'],
                          'config': {'c': conf_s['confidence_threshold'], 'cost': conf_s['llm_cost_pct']},
                          'fidelity_ok': conf_s['strict_acc_pct'] == archived[b_]['confidence']}
    all_fidelity_ok &= tier['confidence']['fidelity_ok']

    cands = [(m, s) for m, s in b3 if s['llm_cost_pct'] <= budget]
    ent_m, ent_s = max(cands, key=lambda t: t[1]['strict_acc_pct'])
    tier['entropy'] = {'entry_acc': ent_s['strict_acc_pct'], 'unique_acc': ent_s['unique_acc_pct'],
                       'config': {'h': ent_s['entropy_threshold'], 'cost': ent_s['llm_cost_pct']},
                       'fidelity_ok': ent_s['strict_acc_pct'] == archived[b_]['entropy']}
    all_fidelity_ok &= tier['entropy']['fidelity_ok']

    cands = []
    for q in json.load(open(os.path.join(RES, 'ours_fine_grid_gt2.json'))):
        m = ours_mask(q['mt'], q['rt'])
        cost = m.mean() * 100
        if cost <= budget + 1e-9:
            ok = pair_correct(m)
            cands.append((m, float(round(ok.sum() / N * 100, 2)),
                          float(round(ok[canon_mask].sum() / Nu * 100, 2)), q['mt'], q['rt']))
    ours_m, ours_e, ours_u, omt, ort = max(cands, key=lambda t: t[1])
    tier['ours'] = {'entry_acc': ours_e, 'unique_acc': ours_u,
                    'config': {'mt': omt, 'rt': ort}, 'fidelity_ok': ours_e == archived[b_]['ours']}
    all_fidelity_ok &= tier['ours']['fidelity_ok']

    ok_o_u = pair_correct(ours_m)[canon_mask]
    for name, m in (('random', rand_m), ('confidence', conf_m), ('entropy', ent_m)):
        ok_b_u = pair_correct(m)[canon_mask]
        bb, cc, p = mcnemar_exact(ok_o_u, ok_b_u)
        tier[name]['mcnemar_unique'] = {'ours_right': bb, 'baseline_right': cc, 'p': round(p, 5)}
    out['tiers'][b_] = tier

out['all_fidelity_ok'] = all_fidelity_ok
json.dump(out, open(os.path.join(RES, 'significance_equal_budget_unique_gt2.json'), 'w'), indent=1)

print('fidelity (entry-level vs archived):', 'PASS' if all_fidelity_ok else 'FAIL')
print('N entries %d -> unique %d' % (N, Nu))
print()
print('%-4s %-12s %-18s | %-18s' % ('tier', 'method', 'entry / unique acc', 'mcnemar (unique)'))
for b_ in ('20', '30', '50', '70', '90'):
    for name in ('random', 'confidence', 'entropy'):
        t = out['tiers'][b_][name]
        mc = t['mcnemar_unique']
        print('%-4s %-12s %6.2f / %6.2f    | +%d/-%d p=%.4f'
              % (b_, name, t['entry_acc'], t['unique_acc'], mc['ours_right'], mc['baseline_right'], mc['p']))
    t = out['tiers'][b_]['ours']
    print('%-4s %-12s %6.2f / %6.2f    |  (ours mt=%s rt=%s)'
          % (b_, 'OURS', t['entry_acc'], t['unique_acc'], t['config']['mt'], t['config']['rt']))
print('saved ->', os.path.join(RES, 'significance_equal_budget_unique_gt2.json'))
