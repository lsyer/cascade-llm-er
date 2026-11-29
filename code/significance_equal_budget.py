#!/usr/bin/env python3
"""significance_equal_budget.py — McNemar exact tests for the equal-budget table.

Replays the winning configuration of each method per budget tier (20/30/50/70/90)
EXACTLY as baseline_routing.py's budget-table section selects them:
  random     : seed-42 permutation, k = int(N*budget/100) escalated, argmax elsewhere
  confidence : escalate if max(p,1-p) < c, c swept 0.5..1.002 step 0.002
  entropy    : escalate if H(p) > h, h swept 0..1.0 step 0.002
  ours       : fine-grid two-threshold point with cost <= budget maximizing acc
Per-pair correctness under the strict convention (escalated+unresolved = wrong),
then two-sided exact binomial McNemar vs ours.

Fidelity gate: replayed strict accuracy of every cell must equal the archived
budget_table_gt2.json exactly before any test is reported.

Output: results/significance_equal_budget_gt2.json
"""
import json, os, math
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
pair_ids = [p_['pair_id'] for p_ in scored]
y = np.array([p_['label'] for p_ in scored])
N = len(y)

ckpt = json.load(open(os.path.join(RES, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')))
def l2(pid):
    v = str(ckpt.get(pid, {}).get('verdict', '')).strip().lower()
    return 1 if v == 'same' else (0 if v == 'different' else -1)
l2lab = np.array([l2(pid) for pid in pair_ids])
l2_valid = l2lab != -1

d = np.load(os.path.join(RES, 'oof_probabilities.npz'))
proba = d['lr_proba']
l1_argmax = (proba >= 0.5).astype(int)
l2_correct = np.where(l2_valid, (l2lab == y).astype(int), 0)

def pair_correct(esc):
    """Per-pair strict correctness for a given escalation mask."""
    int_ = ~esc
    ok = np.zeros(N, int)
    ok[int_] = (l1_argmax[int_] == y[int_]).astype(int)
    ok[esc] = l2_correct[esc]          # unresolved escalated stay 0 (wrong)
    return ok

def stats(esc):
    ok = pair_correct(esc)
    return {'strict_acc_pct': float(round(ok.sum() / N * 100, 2)),
            'llm_cost_pct': float(round(esc.mean() * 100, 2)),
            'unresolved': int((esc & ~l2_valid).sum())}

def mcnemar_exact(ok_a, ok_b):
    """Two-sided exact binomial McNemar (mid-p not used; plain exact)."""
    b = int(np.sum(ok_a & ~ok_b))   # a right, b wrong
    c = int(np.sum(~ok_a & ok_b))   # b right, a wrong
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    # two-sided exact: 2 * P(X <= k), X ~ Binom(n, 0.5), capped at 1
    pv = 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2**n
    return b, c, min(pv, 1.0)

# ---- replay sweeps exactly as baseline_routing.py ----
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

ours_pts = [q for q in json.load(open(os.path.join(RES, 'ours_fine_grid_gt2.json')))]
def ours_mask(mt, rt):
    return (proba < mt) & (proba > rt)

archived = json.load(open(os.path.join(RES, 'budget_table_gt2.json')))

# ---- per-tier: winners, fidelity check, McNemar vs ours ----
out = {'convention': 'strict; escalated unresolved = wrong; exact two-sided binomial',
       'n_pairs': N, 'tiers': {}}
all_fidelity_ok = True
for b in ('20', '30', '50', '70', '90'):
    budget = int(b)
    tier = {}
    # random winner
    cands = [(m, s) for m, s in b1 if s['budget_pct'] <= budget]
    rand_m, rand_s = max(cands, key=lambda t: t[1]['strict_acc_pct'])
    tier['random'] = {'replay_acc': rand_s['strict_acc_pct'],
                      'config': {'budget_pct': rand_s['budget_pct']},
                      'fidelity_ok': rand_s['strict_acc_pct'] == archived[b]['random']}
    # confidence winner
    cands = [(m, s) for m, s in b2 if s['llm_cost_pct'] <= budget]
    conf_m, conf_s = max(cands, key=lambda t: t[1]['strict_acc_pct'])
    tier['confidence'] = {'replay_acc': conf_s['strict_acc_pct'],
                          'config': {'c': conf_s['confidence_threshold'], 'cost': conf_s['llm_cost_pct']},
                          'fidelity_ok': conf_s['strict_acc_pct'] == archived[b]['confidence']}
    # entropy winner
    cands = [(m, s) for m, s in b3 if s['llm_cost_pct'] <= budget]
    ent_m, ent_s = max(cands, key=lambda t: t[1]['strict_acc_pct'])
    tier['entropy'] = {'replay_acc': ent_s['strict_acc_pct'],
                       'config': {'h': ent_s['entropy_threshold'], 'cost': ent_s['llm_cost_pct']},
                       'fidelity_ok': ent_s['strict_acc_pct'] == archived[b]['entropy']}
    # ours winner
    op = archived[b]['ours_point']
    cands = [q for q in ours_pts if q['cost'] <= budget]
    best = max(cands, key=lambda q: q['s'])
    om = ours_mask(best['mt'], best['rt'])
    os_ = stats(om)
    tier['ours'] = {'replay_acc': os_['strict_acc_pct'],
                    'config': {'mt': best['mt'], 'rt': best['rt'], 'cost': os_['llm_cost_pct']},
                    'fidelity_ok': os_['strict_acc_pct'] == archived[b]['ours']}
    # McNemar: ours vs each baseline
    ok_ours = pair_correct(om)
    for name, m_ in (('random', rand_m), ('confidence', conf_m), ('entropy', ent_m)):
        bb, cc, pv = mcnemar_exact(ok_ours, pair_correct(m_))
        tier[name]['mcnemar_ours_right_baseline_wrong'] = bb
        tier[name]['mcnemar_ours_wrong_baseline_right'] = cc
        tier[name]['mcnemar_p'] = round(pv, 4)
    tier['all_fidelity_ok'] = all(tier[k]['fidelity_ok'] for k in ('random', 'confidence', 'entropy', 'ours'))
    all_fidelity_ok &= tier['all_fidelity_ok']
    out['tiers'][b] = tier

out['fidelity_gate'] = 'PASS' if all_fidelity_ok else 'FAIL'
json.dump(out, open(os.path.join(RES, 'significance_equal_budget_gt2.json'), 'w'), indent=1)

print(f"fidelity gate: {out['fidelity_gate']}  (N={N})")
for b, tier in out['tiers'].items():
    print(f"--- budget {b}% (ours {tier['ours']['replay_acc']} @ mt/rt {tier['ours']['config']['mt']}/{tier['ours']['config']['rt']}) ---")
    for name in ('random', 'confidence', 'entropy'):
        t = tier[name]
        print(f"  vs {name:11s} acc {t['replay_acc']:6.2f}  +{t['mcnemar_ours_right_baseline_wrong']}/-{t['mcnemar_ours_wrong_baseline_right']}  p={t['mcnemar_p']}")
