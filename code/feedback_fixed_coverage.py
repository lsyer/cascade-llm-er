#!/usr/bin/env python3
"""Fixed-coverage feedback evaluation.
All rounds evaluated on the SAME held-out set (fold 5, never used as feedback),
unique-pair protocol, deployed thresholds 0.55/0.40. LR retrained per round
(cumulative folds 1..r as pseudo-feedback)."""
import json, os
from collections import defaultdict
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = '/root/workspace/tanshu-specs/experiments/release'
RES = os.path.join(BASE, 'results')
scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
y = np.array([p['label'] for p in scored])
feats = [p['features_v2'] for p in scored]
fnames = sorted({k for f in feats for k in f})
X = StandardScaler().fit_transform(
    np.array([[float(f.get(k, 0) or 0) for k in fnames] for f in feats]))
ck = json.load(open(os.path.join(RES, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')))
def lab(v):
    v = str(v).strip().lower()
    return 1 if v == 'same' else (0 if v == 'different' else -1)
glm = np.array([lab(ck.get(q, {}).get('verdict', '')) for q in [p['pair_id'] for p in scored]])

skf = StratifiedKFold(5, shuffle=True, random_state=42)
folds = list(skf.split(X, y))
train_idx = [te for tr, te in folds]
groups = defaultdict(list)
for i, p in enumerate(scored):
    groups[frozenset((p['vid_a'], p['vid_b']))].append(i)
canon = np.zeros(len(y), bool)
for g in groups.values(): canon[g[0]] = True

test = train_idx[4]                      # fixed held-out set: last fold, never feedback
testu = test[canon[test]]                # unique subset
print(f'fixed test set: {len(testu)} unique pairs (fold 5, never used as feedback)')

def eval_dec(dec, idxs):
    itc = dec != -1
    l1ok = int((dec[itc] == y[idxs][itc]).sum())
    l2ok = int((glm[idxs][~itc] == y[idxs][~itc]).sum())
    return {'l1_acc': round(l1ok / itc.sum() * 100, 1) if itc.sum() else None,
            'interception': round(itc.mean() * 100, 1),
            'pipeline': round((l1ok + l2ok) / len(idxs) * 100, 1),
            'n_eval': int(len(idxs))}

out = []
# round 0: fixed baseline
_dm = {'merge': 1, 'reject': 0, 'escalate': -1}
dec0 = np.array([_dm.get(str(scored[i].get('l1_decision_v2', 'escalate')), -1) for i in testu])
r0 = eval_dec(dec0, testu); r0['round'] = 0; r0['n_feedback'] = 0
out.append(r0)
for r in range(1, 5):
    tr = np.concatenate(train_idx[:r])
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X[tr], y[tr])
    p_ev = lr.predict_proba(X[testu])[:, 1]
    dec = np.full(len(testu), -1)
    dec[p_ev >= 0.55] = 1
    dec[p_ev <= 0.40] = 0
    rr = eval_dec(dec, testu); rr['round'] = r; rr['n_feedback'] = int(len(tr))
    out.append(rr)
for r in out: print(r)
json.dump({'protocol': 'fixed coverage: all rounds evaluated on fold 5 (never feedback), unique pairs, thresholds 0.55/0.40',
           'rounds': out}, open(os.path.join(RES, 'feedback_fixed_coverage.json'), 'w'), indent=1)
