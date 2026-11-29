#!/usr/bin/env python3
"""feedback_replay_gt2.py — Rebuild the feedback-convergence table under GT v2.

Protocol (matches the published table and run_experiments.py Step 7):
  round 0  = fixed-weight L1 baseline on all pairs (from run_experiments archives);
  round r (1..4) = train unified LR on the first r folds (cumulative 519/1037/
  1555/2073 pseudo-feedback pairs), apply the DEPLOYED L1-only-utility
  thresholds (0.55/0.40), evaluate on the held-out complement; pipeline =
  strict empirical accuracy (L1-correct on intercepted + GLM-correct on
  escalated) / eval size.
"""
import json, os
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')
scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
pids = [p['pair_id'] for p in scored]
y = np.array([p['label'] for p in scored])          # GT v2
feats = [p['features_v2'] for p in scored]
fnames = sorted({k for f in feats for k in f})
X = StandardScaler().fit_transform(
    np.array([[float(f.get(k, 0) or 0) for k in fnames] for f in feats]))
ck = json.load(open(os.path.join(RES, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')))
def lab(v):
    v = str(v).strip().lower()
    return 1 if v == 'same' else (0 if v == 'different' else -1)
glm = np.array([lab(ck.get(q, {}).get('verdict', '')) for q in pids])

skf = StratifiedKFold(5, shuffle=True, random_state=42)
folds = list(skf.split(X, y))
train_idx = [te for tr, te in folds]      # fold test sets are the feedback batches

# round 0: fixed baseline from archive
ts = json.load(open(os.path.join(RES, 'threshold_selection_experiments.json')))
fx = ts['fixed_reference']['empirical']
rounds = [{'round': 0, 'n_feedback': 0,
           'l1_acc': fx['l1_acc_pct'], 'interception': fx['intercept_pct'],
           'l2_pct': round(100 - fx['intercept_pct'], 1),
           'pipeline': fx['strict_pipeline_acc_pct']}]
for r in range(1, 5):
    tr = np.concatenate(train_idx[:r])
    ev = np.concatenate(train_idx[r:])
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X[tr], y[tr])
    # deployed L1-only-utility thresholds (same as run_experiments.py Step 7)
    mt, rt = 0.55, 0.40
    p_ev = lr.predict_proba(X[ev])[:, 1]
    dec = np.full(len(ev), -1)
    dec[p_ev >= mt] = 1
    dec[p_ev <= rt] = 0
    itc = dec != -1
    esc = ~itc
    l1ok = int((dec[itc] == y[ev][itc]).sum())
    l2ok = int((glm[ev][esc] == y[ev][esc]).sum())
    rounds.append({'round': r, 'n_feedback': int(len(tr)),
                   'l1_acc': round(l1ok / itc.sum() * 100, 1),
                   'interception': round(itc.mean() * 100, 1),
                   'l2_pct': round(esc.mean() * 100, 1),
                   'pipeline': round((l1ok + l2ok) / len(ev) * 100, 1)})

# ---- unique entity-pair protocol (2026-11-29): dedup evaluation, training/thresholds frozen ----
from collections import defaultdict
_groups = defaultdict(list)
for _i, _p in enumerate(scored):
    _groups[frozenset((_p['vid_a'], _p['vid_b']))].append(_i)
canon_mask = np.zeros(len(y), bool)
for _g in _groups.values():
    canon_mask[_g[0]] = True

# round 0 fixed baseline per-pair replay (string decisions)
_dm = {'merge': 1, 'reject': 0, 'escalate': -1}
dec0 = np.array([_dm.get(str(p.get('l1_decision_v2', 'escalate')), -1) for p in scored])
itc0 = dec0 != -1
l1ok0 = int((dec0[itc0] == y[itc0]).sum())
l2ok0 = int((glm[~itc0] == y[~itc0]).sum())
assert l1ok0 == fx['l1_correct'] and int(itc0.sum()) == fx['l1_decided'], 'fixed baseline replay mismatch'
u0 = canon_mask
l1ok0u = int((dec0[itc0 & u0] == y[itc0 & u0]).sum())
l2ok0u = int((glm[~itc0 & u0] == y[~itc0 & u0]).sum())
nu = int(u0.sum())
rounds_u = [{'round': 0, 'n_feedback': 0,
             'l1_acc': round(l1ok0u / int((itc0 & u0).sum()) * 100, 1),
             'interception': round((itc0 & u0).sum() / nu * 100, 1),
             'l2_pct': round((~itc0 & u0).sum() / nu * 100, 1),
             'pipeline': round((l1ok0u + l2ok0u) / nu * 100, 1)}]
for r in range(1, 5):
    tr = np.concatenate(train_idx[:r])
    ev = np.concatenate(train_idx[r:])
    evu = ev[canon_mask[ev]]
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X[tr], y[tr])
    mt, rt = 0.55, 0.40
    p_ev = lr.predict_proba(X[evu])[:, 1]
    dec = np.full(len(evu), -1)
    dec[p_ev >= mt] = 1
    dec[p_ev <= rt] = 0
    itc = dec != -1
    esc = ~itc
    l1ok = int((dec[itc] == y[evu][itc]).sum())
    l2ok = int((glm[evu[esc]] == y[evu][esc]).sum())
    rounds_u.append({'round': r, 'n_feedback': int(len(tr)),
                     'l1_acc': round(l1ok / itc.sum() * 100, 1),
                     'interception': round(itc.mean() * 100, 1),
                     'l2_pct': round(esc.mean() * 100, 1),
                     'pipeline': round((l1ok + l2ok) / len(evu) * 100, 1)})
json.dump({'entry_protocol': rounds, 'unique_protocol': rounds_u},
          open(os.path.join(RES, 'feedback_convergence_gt2.json'), 'w'), indent=1)
print('== entry protocol ==')
for r in rounds:
    print(r)
print('== unique protocol (n=%d) ==' % nu)
for r in rounds_u:
    print(r)
