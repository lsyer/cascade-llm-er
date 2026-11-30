#!/usr/bin/env python3
"""freeze_diagnostics.py — decompose the frozen-transfer result on v2.

Diagnostics:
  1. intercept accuracy by region (p>=0.85 vs p<=0.05)
  2. per-type cascade accuracy + intercept precision
  3. v1 feature aliveness on v2 (fraction of pairs with non-zero value) —
     quantifies the property-schema drift that broke the router
  4. McNemar-style win/loss: cascade vs pure L2 (glm) on v2
  5. anchors: why cost 97.3% — feature availability on anchor pairs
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
scaler = StandardScaler().fit(X)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr.fit(scaler.transform(X), y)

ents2 = json.load(open(os.path.join(HERE, 'entities_v2.json')))
g2 = json.load(open(os.path.join(HERE, 'gold_v2_final.json')))
nt = json.load(open(os.path.join(HERE, 'glm53_nothink_ckpt.json')))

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

Xv = np.zeros((len(rows), len(feature_names)))
featvals = []
for i, r in enumerate(rows):
    pa = (ents2.get(r['vid_a']) or {}).get('props') or {}
    pb = (ents2.get(r['vid_b']) or {}).get('props') or {}
    et = (r['etype'] or 'organization').replace('activity', 'event')
    fv = extract_features(pa, pb, et, r['name_a'] or '', r['name_b'] or '')
    featvals.append(fv)
    for j, f in enumerate(feature_names):
        Xv[i, j] = fv.get(f, 0)

proba = lr.predict_proba(scaler.transform(Xv))[:, 1]
yv = np.array([r['label'] for r in rows])

def glm_verdict(pid):
    v = str(nt.get(pid, {}).get('verdict', '')).strip().lower()
    return v if v in ('same', 'different') else None

out = {}

# 1. intercept regions
hi = proba >= 0.85
lo = proba <= 0.05
esc = (~hi) & (~lo)
l1 = (proba >= 0.5).astype(int)
out['regions'] = {
    'p_ge_085': {'n': int(hi.sum()),
                 'acc': round(100 * float((l1[hi] == yv[hi]).mean()), 2),
                 'label_dist': dict(Counter(int(v) for v in yv[hi]))},
    'p_le_005': {'n': int(lo.sum()),
                 'acc': round(100 * float((l1[lo] == yv[lo]).mean()), 2),
                 'label_dist': dict(Counter(int(v) for v in yv[lo]))},
    'escalated': {'n': int(esc.sum())},
}
glm_ok = np.array([(glm_verdict(r['pair_id']) is not None) and
                   ((glm_verdict(r['pair_id']) == 'same') == (r['label'] == 1))
                   for r in rows], int)
pure_ok = glm_ok.astype(int)
casc_ok = np.where(esc, pure_ok, (l1 == yv).astype(int))
b = (casc_ok == 1) & (pure_ok == 0)
c = (casc_ok == 0) & (pure_ok == 1)
from math import comb
n = len(rows)
tail = sum(comb(n, k) for k in range(0, min(b.sum(), c.sum()) + 1)) * 2
pbin = min(1.0, tail / 2 ** n) if n < 25 else None
out['cascade_vs_pure_glm_mcnemar'] = {
    'cascade_wins_b': int(b.sum()), 'pure_wins_c': int(c.sum()),
    'both_right': int(((casc_ok == 1) & (pure_ok == 1)).sum()),
    'both_wrong': int(((casc_ok == 0) & (pure_ok == 0)).sum()),
}

# 2. per-type
pt = {}
for t in sorted(set(r['etype'] for r in rows)):
    m = np.array([r['etype'] == t for r in rows])
    sub = {'n': int(m.sum()),
           'cascade_acc': round(100 * float(casc_ok[m].mean()), 2),
           'pure_glm_acc': round(100 * float(pure_ok[m].mean()), 2),
           'cost_pct': round(100 * float(esc[m].mean()), 2),
           'intercept_n': int((m & ~esc).sum())}
    if (m & ~esc).sum() > 0:
        sub['intercept_acc'] = round(100 * float(casc_ok[m & ~esc].mean()), 2)
    pt[t] = sub
out['per_type'] = pt

# 3. v1 feature aliveness on v2
alive = {}
for j, f in enumerate(feature_names):
    nz = float((Xv[:, j] != 0).mean())
    alive[f] = round(nz, 3)
out['v1_feature_aliveness_v2'] = alive
out['alive_features'] = sorted([f for f, v in alive.items() if v >= 0.01])

# 4. anchors feature availability
anch_m = np.array([r['subset'] == 'anchor' for r in rows])
new_m = ~anch_m
nz_per_pair = (Xv != 0).sum(1)
out['n_nonzero_features'] = {
    'anchor_mean': round(float(nz_per_pair[anch_m].mean()), 2),
    'new_mean': round(float(nz_per_pair[new_m].mean()), 2),
}
# raw props field availability on the two subsets
def props_fields(r):
    fs = set()
    for vid in (r['vid_a'], r['vid_b']):
        e = ents2.get(vid) or {}
        for k, v in (e.get('props') or {}).items():
            if k in ('confidence', 'created_at', 'updated_at', 'vid', 'id', 'source_pk',
                     'name_key', 'tag_name', 'pair_id'):
                continue
            if str(v or '').strip() not in ('', 'None', '__NULL__', '__EMPTY__', '{}', '[]'):
                fs.add(k)
    return fs
fa = Counter()
fn = Counter()
for r, m in zip(rows, anch_m):
    tgt = fa if m else fn
    tgt.update(props_fields(r))
out['top_v2_fields_anchor'] = dict(fa.most_common(10))
out['top_v2_fields_new'] = dict(fn.most_common(10))

json.dump(out, open(os.path.join(HERE, 'freeze_diagnostics.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != 'v1_feature_aliveness_v2'}, indent=1))
print("\nalive v1 features on v2:", out['alive_features'])
