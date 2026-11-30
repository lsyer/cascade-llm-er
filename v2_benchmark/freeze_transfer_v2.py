#!/usr/bin/env python3
"""freeze_transfer_v2.py — frozen v1 router, zero-tuning transfer to the v2 benchmark.

Frozen artifacts (v1, as deployed):
  - feature extractor: release/code/l1_scorer.py::extract_features (v1 field space)
  - router: LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
            + StandardScaler, trained on all 2,591 v1 labeled entries
  - operating point: 0.85/0.05 (escalate iff 0.05<p<0.85; L1 label = p>=0.5)
  - L2 for replay: glm-5.3-nothink (primary) and qwen3.8 (judge-swap variant)

Eval set: gold_v2_final.json — 2,984 labeled new pairs + 701 anchors (16 unknown excluded).
Labels: gold 'gold' / anchor 'v2_label' (consensus + 243 adjudications).

Fidelity gate: retrained full LR top-10 |coef| must match
results/unified_coefficients_gt2.json (rounded 4dp) before any v2 number is output.
"""
import json, os, sys
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.normpath(os.path.join(HERE, '..', 'release'))
sys.path.insert(0, os.path.join(RELEASE, 'code'))
from l1_scorer import extract_features  # noqa: E402

scored = json.load(open(os.path.join(RELEASE, 'results', 'scored_pairs.json')))
all_f = set()
for p in scored:
    all_f.update(p['features_v2'].keys())
feature_names = sorted(all_f)
X = np.array([[p['features_v2'].get(f, 0) for f in feature_names] for p in scored])
y = np.array([int(p['label']) for p in scored])
print(f"v1 matrix: {X.shape[0]} x {X.shape[1]} features, labels {Counter(y)}")

scaler = StandardScaler().fit(X)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(scaler.transform(X), y)

# ── fidelity gate: top-10 coefs vs archived unified coefficients ──
arch = json.load(open(os.path.join(RELEASE, 'results', 'unified_coefficients_gt2.json')))
assert arch['n_features'] == X.shape[1], (arch['n_features'], X.shape[1])
mine = sorted(zip(feature_names, lr.coef_[0]), key=lambda t: -abs(t[1]))
arch_map = dict(arch['coefficients'])
mine_map = {f: round(float(w), 4) for f, w in mine}
diffs = [(f, mine_map[f], arch_map[f]) for f in arch_map
         if abs(mine_map.get(f, 99) - arch_map[f]) > 1e-4]
gate1 = not diffs
print("fidelity gate (full-train LR == unified_coefficients_gt2):", "PASS" if gate1 else diffs)
assert gate1

# ── v2 feature extraction (frozen extractor, frozen field space) ──
ents2 = json.load(open(os.path.join(HERE, 'entities_v2.json')))
g2 = json.load(open(os.path.join(HERE, 'gold_v2_final.json')))
nt = json.load(open(os.path.join(HERE, 'glm53_nothink_ckpt.json')))
qw = json.load(open(os.path.join(HERE, 'qwen38_ckpt.json')))

def v2_verdict(ckpt, pid):
    v = str(ckpt.get(pid, {}).get('verdict', '')).strip().lower()
    return v if v in ('same', 'different') else None

rows = []
for r in g2['gold']:
    if r['gold'] in ('same', 'different'):
        rows.append({'pair_id': r['pair_id'], 'subset': 'new', 'etype': r['etype'],
                     'vid_a': r['vid_a'], 'vid_b': r['vid_b'],
                     'name_a': r['name_a'], 'name_b': r['name_b'],
                     'label': 1 if r['gold'] == 'same' else 0})
for a in g2['anchors']:
    rows.append({'pair_id': a['pair_id'], 'subset': 'anchor', 'etype': a['etype'],
                 'vid_a': a['vid_a'], 'vid_b': a['vid_b'],
                 'name_a': a['name_a'], 'name_b': a['name_b'],
                 'label': 1 if a['v2_label'] == 'same' else 0})
print(f"v2 eval set: {len(rows)} ({Counter(r['subset'] for r in rows)}), "
      f"labels {Counter(r['label'] for r in rows)}")

feat_missing = 0
Xv = np.zeros((len(rows), len(feature_names)))
for i, r in enumerate(rows):
    pa = (ents2.get(r['vid_a']) or {}).get('props') or {}
    pb = (ents2.get(r['vid_b']) or {}).get('props') or {}
    et = (r['etype'] or 'organization').replace('activity', 'event')
    fv = extract_features(pa, pb, et, r['name_a'] or '', r['name_b'] or '')
    if not fv:
        feat_missing += 1
    for j, f in enumerate(feature_names):
        Xv[i, j] = fv.get(f, 0)
print(f"v2 matrix: {Xv.shape}, pairs with zero feature dict: {feat_missing}")

proba = lr.predict_proba(scaler.transform(Xv))[:, 1]

def eval_pipeline(p, l2verdicts, name, mt=0.85, rt=0.05):
    n = len(rows)
    esc = (p < mt) & (p > rt)
    l1 = (p >= 0.5).astype(int)
    correct = np.zeros(n, int)
    unresolved = 0
    for i in range(n):
        if esc[i]:
            v = l2verdicts[i]
            if v is None:
                unresolved += 1            # strict: unresolved counts as wrong
            else:
                correct[i] = 1 if (v == 'same') == (rows[i]['label'] == 1) else 0
        else:
            correct[i] = 1 if l1[i] == rows[i]['label'] else 0
    out = {
        'pipeline': name, 'strict_acc': round(100 * correct.sum() / n, 2),
        'cost_pct': round(100 * esc.mean(), 2),
        'l1_intercept_acc': round(100 * (correct[~esc].sum() / max((~esc).sum(), 1)), 2),
        'l2_unresolved': unresolved,
        'n': n,
    }
    # subset split
    for sub in ('new', 'anchor'):
        m = np.array([r['subset'] == sub for r in rows])
        out[f'{sub}_acc'] = round(100 * correct[m].sum() / m.sum(), 2)
        out[f'{sub}_cost'] = round(100 * esc[m].mean(), 2)
    return out

def eval_pure(l2verdicts, name):
    n = len(rows)
    correct = np.zeros(n, int)
    unres = 0
    for i in range(n):
        v = l2verdicts[i]
        if v is None:
            unres += 1
        else:
            correct[i] = 1 if (v == 'same') == (rows[i]['label'] == 1) else 0
    out = {'judge': name, 'strict_acc': round(100 * correct.sum() / n, 2),
           'unresolved': unres, 'n': n}
    for sub in ('new', 'anchor'):
        m = np.array([r['subset'] == sub for r in rows])
        out[f'{sub}_acc'] = round(100 * correct[m].sum() / m.sum(), 2)
    return out

glm_v = [v2_verdict(nt, r['pair_id']) for r in rows]
qwen_v = [v2_verdict(qw, r['pair_id']) for r in rows]

res = {
    'protocol': ('frozen v1 router (full-train LR + scaler, thresholds 0.85/0.05, v1 field space), '
                 'zero-tuning transfer to v2 gold; L2 = glm-5.3-nothink / qwen3.8; strict acc '
                 '(unresolved counts wrong); eval excludes 16 unknown pairs'),
    'v1_gate': 'unified_coefficients_gt2 reproduced (max |diff| < 1e-4)',
    'v2_eval_n': len(rows),
    'proba_stats': {
        'mean': round(float(proba.mean()), 3), 'median': round(float(np.median(proba)), 3),
        'p10': round(float(np.percentile(proba, 10)), 3),
        'p90': round(float(np.percentile(proba, 90)), 3),
        'frac_esc_085_005': round(float(((proba < 0.85) & (proba > 0.05)).mean()), 3),
        'frac_p_ge_085': round(float((proba >= 0.85).mean()), 3),
        'frac_p_le_005': round(float((proba <= 0.05).mean()), 3),
    },
    'pure_l2': [eval_pure(glm_v, 'glm-5.3-nothink'), eval_pure(qwen_v, 'qwen3.8-flash-next')],
    'pipelines': [
        eval_pipeline(proba, glm_v, 'cascade(frozen L1) + glm-5.3-nothink'),
        eval_pipeline(proba, qwen_v, 'cascade(frozen L1) + qwen3.8'),
    ],
}
json.dump(res, open(os.path.join(HERE, 'freeze_transfer_v2.json'), 'w'), indent=1)
print(json.dumps(res, indent=1))
