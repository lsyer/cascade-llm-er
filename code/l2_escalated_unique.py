#!/usr/bin/env python3
"""l2_escalated_unique.py — unique-pair protocol for the escalated-set tables
(l2 model comparison + per-type L2 accuracy + fixed L1 profile buckets).

Fidelity gate: every metric first replays at ENTRY level and must equal the
published number (l2_comparison_gt2.json / per_type_l2_gt2.json / the paper's
Qwen per-type column); only then is the unique-level number reported.

Canonical mapping replicates v1_unique_protocol.py (frozenset(vid_a,vid_b),
first entry canonical, 2,427 unique).
Output: results/l2_escalated_unique_gt2.json
"""
import json, os
from collections import defaultdict

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
pair_ids = [p['pair_id'] for p in scored]
labels = [p['label'] for p in scored]
N = len(pair_ids)
idx = {pid: i for i, pid in enumerate(pair_ids)}

gt = json.load(open(os.path.join(BASE, 'data', 'minec_ground_truth_v2.json')))
type_of = {r['pair_id']: r['type'] for r in gt['records']}
types = [type_of[pid] for pid in pair_ids]

ds = json.load(open(os.path.join(BASE, 'data', 'dataset_v3_cleaned.json')))
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}

groups = defaultdict(list)
for pid in pair_ids:
    groups[frozenset(vid_of[pid])].append(pid)
canon = [idx[g[0]] for g in groups.values()]
canon_set = set(canon)
assert len(canon_set) == 2427, len(canon_set)

# fixed L1 escalation decisions: preds from v1_unique_protocol2 per_pair_preds
d2 = json.load(open(os.path.join(RES, 'v1_unique_protocol2_gt2.json')))
pp = d2['per_pair_preds']
assert pp['pair_ids'] == pair_ids
fixed_preds = pp['fixed']
escal_entry = [i for i in range(N) if fixed_preds[i] == -1]
escal_uniq = [i for i in escal_entry if i in canon_set]
assert len(escal_entry) == 1591, len(escal_entry)
assert len(escal_uniq) == 1486, len(escal_uniq)

def verdicts(fname):
    ck = json.load(open(os.path.join(RES, 'checkpoints_v3', fname)))
    out = {}
    for pid, rec in ck.items():
        v = str(rec.get('verdict', '')).strip().lower()
        if v == 'same':
            out[pid] = 1
        elif v == 'different':
            out[pid] = 0
        else:
            out[pid] = -1
    return out

MODELS = {
    'GLM-5-Turbo': 'glm-5-turbo_checkpoint.json',
    'GLM-4.5-Air': 'glm-4.5-air_checkpoint.json',
    'GLM-4.5': 'glm-4.5_checkpoint.json',
}
# Qwen: the l2-comparison paper numbers come from the full-2591 run
# (qwen_l2_full.json, 95.21% strict), not the older qwen3.6 checkpoint
# (which has 2 unparseable and 91.24% entry accuracy).
qwen_full = {r['pair_id']: (1 if r['verdict'] == 'same' else (0 if r['verdict'] == 'different' else -1))
             for r in json.load(open(os.path.join(RES, 'qwen_l2_full.json')))['records']}

# published entry-level anchors
pub_l2 = json.load(open(os.path.join(RES, 'l2_comparison_gt2.json')))
pub_pt = json.load(open(os.path.join(RES, 'per_type_l2_gt2.json')))

out = {'protocol': 'unique entity pairs, first entry canonical; fixed-L1 escalation set',
       'n_escalated_entry': len(escal_entry), 'n_escalated_unique': len(escal_uniq),
       'models': {}, 'fidelity_fails': []}

for name in list(MODELS) + ['Qwen3.6-35B-A3B']:
    if name in MODELS:
        v = verdicts(MODELS[name])
    else:
        v = qwen_full
    def acc(idxs):
        correct = unknown = 0
        for i in idxs:
            vv = v.get(pair_ids[i], -1)
            if vv == -1:
                unknown += 1
            elif vv == labels[i]:
                correct += 1
        return correct, unknown, len(idxs)
    ce, ue, ne = acc(escal_entry)
    cu, uu, nu = acc(escal_uniq)
    # fidelity gate
    if name in pub_l2:
        if ce != pub_l2[name]['correct'] or ue != pub_l2[name]['unknown']:
            out['fidelity_fails'].append((name, 'l2_comparison', ce, ue, pub_l2[name]))
    # per-type
    pt_e, pt_u = {}, {}
    for t in sorted(set(types)):
        ie = [i for i in escal_entry if types[i] == t]
        iu = [i for i in escal_uniq if types[i] == t]
        cE, uE, nE = acc(ie)
        cU, uU, nU = acc(iu)
        pt_e[t] = {'c': cE, 'n': nE, 'u': uE}
        pt_u[t] = {'c': cU, 'n': nU, 'u': uU}
        if name in pub_pt and t in pub_pt[name]:
            a = pub_pt[name][t]
            if cE != a['c'] or nE != a['n']:
                out['fidelity_fails'].append((name, 'per_type', t, cE, nE, a))
    out['models'][name] = {
        'entry': {'correct': ce, 'unknown': ue, 'total': ne,
                  'acc_pct': round(ce / ne * 100, 1)},
        'unique': {'correct': cu, 'unknown': uu, 'total': nu,
                   'acc_pct': round(cu / nu * 100, 1)},
        'per_type_entry': pt_e, 'per_type_unique': pt_u,
    }

# fixed L1 profile buckets (merge/reject/escalate) entry + unique
def bucket_stats(pred_val, idxs, denom):
    n = len(idxs)
    same = sum(1 for i in idxs if labels[i] == 1)
    return {'n': n, 'pct': round(n / denom * 100, 1), 'same_pct': round(same / n * 100, 1)}
prof = {}
for tag, want, sel in [('merge', 1, [i for i in range(N) if fixed_preds[i] == 1]),
                       ('reject', 0, [i for i in range(N) if fixed_preds[i] == 0]),
                       ('escalate', -1, escal_entry)]:
    prof[tag] = {'entry': bucket_stats(want, sel, N),
                 'unique': bucket_stats(want, [i for i in sel if i in canon_set], 2427)}
intercept_e = prof['merge']['entry']['n'] + prof['reject']['entry']['n']
intercept_u = prof['merge']['unique']['n'] + prof['reject']['unique']['n']
l1_correct_e = sum(1 for i in range(N) if fixed_preds[i] != -1 and fixed_preds[i] == labels[i])
l1_correct_u = sum(1 for i in range(N) if fixed_preds[i] != -1 and fixed_preds[i] == labels[i] and i in canon_set)
prof['intercept'] = {'entry_n': intercept_e, 'unique_n': intercept_u,
                     'entry_pct': round(intercept_e / N * 100, 1),
                     'unique_pct': round(intercept_u / 2427 * 100, 1)}
prof['l1_acc'] = {'entry_pct': round(l1_correct_e / intercept_e * 100, 1),
                  'unique_pct': round(l1_correct_u / intercept_u * 100, 1)}
out['fixed_profile'] = prof

json.dump(out, open(os.path.join(RES, 'l2_escalated_unique_gt2.json'), 'w'), indent=1)
print('fidelity_fails:', out['fidelity_fails'])
for name, m in out['models'].items():
    print(f"{name}: entry {m['entry']['correct']}/{m['entry']['total']} ({m['entry']['acc_pct']}%, unk {m['entry']['unknown']})  "
          f"unique {m['unique']['correct']}/{m['unique']['total']} ({m['unique']['acc_pct']}%, unk {m['unique']['unknown']})")
    print('  per_type unique:', {t: f"{d['c']}/{d['n']}" for t, d in m['per_type_unique'].items()})
print('fixed_profile:', json.dumps(prof, ensure_ascii=False))
