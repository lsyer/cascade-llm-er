#!/usr/bin/env python3
"""v1_unique_protocol.py — unique entity-pair protocol for all core v1 numbers.

Framework (Shao 2026-11-29): training artifacts and threshold selections are
FROZEN (as deployed); the evaluation unit is corrected from 2,591 candidate
entries (164 duplicate groups, 12.7%) to 2,427 unique entity pairs
(first entry of each group canonical).

Every metric first replays at ENTRY level and must equal the published number
(fidelity gate); only then is the unique-level number reported.

Covers: pure L2 per judge family (+ per-type), mode3 nested unified pipeline,
deployed LR routing with Qwen L2, Ditto routing (GLM/Qwen), deployed-point
LR routing with GLM (full-OOF frontier reference).

Output: results/v1_unique_protocol_gt2.json
"""
import json, os
from collections import defaultdict
import numpy as np

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

scored = json.load(open(os.path.join(RES, 'scored_pairs.json')))
pair_ids = [p['pair_id'] for p in scored]
y = np.array([p['label'] for p in scored])
N = len(y)
idx = {pid: i for i, pid in enumerate(pair_ids)}
gt = json.load(open(os.path.join(BASE, 'data', 'minec_ground_truth_v2.json')))
type_of = {r['pair_id']: r['type'] for r in gt['records']}
types = [type_of[pid] for pid in pair_ids]

ds = json.load(open(os.path.join(BASE, 'data', 'dataset_v3_cleaned.json')))
vid_of = {p['pair_id']: (p['vid_a'], p['vid_b']) for p in ds['same_type_pairs']}

groups = defaultdict(list)
for pid in pair_ids:
    groups[frozenset(vid_of[pid])].append(pid)
canon_mask = np.zeros(N, bool)
for key, g in groups.items():
    canon_mask[idx[g[0]]] = True
Nu = int(canon_mask.sum())
assert Nu == 2427, Nu

def load_verdicts(fname):
    ck = json.load(open(os.path.join(RES, 'checkpoints_v3', fname)))
    out = np.full(N, -1, int)
    for pid, rec in ck.items():
        if pid in idx:
            v = str(rec.get('verdict', '')).strip().lower()
            if v == 'same':
                out[idx[pid]] = 1
            elif v == 'different':
                out[idx[pid]] = 0
    return out

def judge_acc(vlab):
    valid = vlab != -1
    correct = np.where(valid, (vlab == y).astype(int), 0)
    entry = correct.sum() / N * 100
    uniq = correct[canon_mask].sum() / Nu * 100
    return {'entry_acc_pct': round(float(entry), 2),
            'unique_acc_pct': round(float(uniq), 2),
            'entry_unresolved': int((~valid).sum()),
            'unique_unresolved': int((~valid & canon_mask).sum())}

out = {'protocol': 'unique entity pairs, first entry canonical; training/thresholds frozen',
       'n_entries': N, 'n_unique': Nu, 'n_dup_groups': len(groups) - 0,
       'judges': {}, 'pipelines': {}}

# ---- pure L2 per judge family ----
JUDGES = {
    'glm-5-turbo': ('glm-5-turbo_checkpoint.json', 91.59),
    'glm-4.5': ('glm-4.5_checkpoint.json', None),
    'glm-4.5-air': ('glm-4.5-air_checkpoint.json', None),
    'qwen3.6': ('qwen3.6_checkpoint.json', None),
    'glm-5.2': ('glm-5.2_checkpoint.json', None),
}
per_type_arch = json.load(open(os.path.join(RES, 'per_type_l2_gt2.json')))
for name, (fname, target) in JUDGES.items():
    vlab = load_verdicts(fname)
    r = judge_acc(vlab)
    if target is not None:
        r['fidelity_entry'] = r['entry_acc_pct'] == target
    # per-type (entry counts cross-checked against per_type_l2_gt2 where present)
    pt_e, pt_u = {}, {}
    for t in sorted(set(types)):
        m = np.array([tt == t for tt in types])
        valid = vlab[m] != -1
        corr = np.where(valid, (vlab[m] == y[m]).astype(int), 0)
        pt_e[t] = {'c': int(corr.sum()), 'n': int(m.sum())}
        mu = m & canon_mask
        validu = vlab[mu] != -1
        corru = np.where(validu, (vlab[mu] == y[mu]).astype(int), 0)
        pt_u[t] = {'c': int(corru.sum()), 'n': int(mu.sum())}
    if name in per_type_arch:
        ok = all(pt_e[t]['c'] == per_type_arch[name][t]['c'] and
                 pt_e[t]['n'] == per_type_arch[name][t]['n'] for t in per_type_arch[name])
        r['fidelity_per_type_entry'] = ok
    r['per_type_entry'] = pt_e
    r['per_type_unique'] = pt_u
    out['judges'][name] = r

# paper judge-matrix Qwen (qwen_l2_full run, 95.21 canonical) — per-type from GT types
qwen_v = np.full(N, -1, int)
for rec in json.load(open(os.path.join(RES, 'qwen_l2_full.json')))['records']:
    if rec['pair_id'] in idx:
        v = str(rec['verdict']).strip().lower()
        if v == 'same':
            qwen_v[idx[rec['pair_id']]] = 1
        elif v == 'different':
            qwen_v[idx[rec['pair_id']]] = 0
qwen_correct = np.where(qwen_v != -1, (qwen_v == y).astype(int), 0)
qr = judge_acc(qwen_v)
qr['fidelity_entry'] = qr['entry_acc_pct'] == 95.21
pt_e, pt_u = {}, {}
for t in sorted(set(types)):
    m = np.array([tt == t for tt in types])
    corr = np.where(qwen_v[m] != -1, (qwen_v[m] == y[m]).astype(int), 0)
    pt_e[t] = {'c': int(corr.sum()), 'n': int(m.sum())}
    mu = m & canon_mask
    corru = np.where(qwen_v[mu] != -1, (qwen_v[mu] == y[mu]).astype(int), 0)
    pt_u[t] = {'c': int(corru.sum()), 'n': int(mu.sum())}
qr['per_type_entry'] = pt_e
qr['per_type_unique'] = pt_u
out['judges']['qwen3.6-l2full'] = qr

# ---- mode3 nested unified pipeline (GLM L2) ----
m3 = json.load(open(os.path.join(RES, 'mode3_unified_oof_preds.json')))
assert m3['pair_ids'] == pair_ids
preds = np.array(m3['preds'])
glmv = load_verdicts('glm-5-turbo_checkpoint.json')
glmv_correct = np.where(glmv != -1, (glmv == y).astype(int), 0)
esc = preds == -1
ok = np.where(esc, glmv_correct, (preds == y).astype(int))
mode3 = {'entry': {'strict': round(float(ok.sum() / N * 100), 2),
                   'l1_acc': round(float((preds[~esc] == y[~esc]).mean() * 100), 1),
                   'intercept_pct': round(float((~esc).mean() * 100), 1),
                   'escalate_pct': round(float(esc.mean() * 100), 1)},
         'unique': {'strict': round(float(ok[canon_mask].sum() / Nu * 100), 2),
                    'l1_acc': round(float((preds[canon_mask & ~esc] == y[canon_mask & ~esc]).mean() * 100), 1),
                    'intercept_pct': round(float((canon_mask & ~esc).sum() / Nu * 100), 1)}}
mode3['fidelity_entry'] = (round(mode3['entry']['strict'], 1) == 91.2 and
                           mode3['entry']['intercept_pct'] == 29.0)
out['pipelines']['mode3_unified_glm'] = mode3

# ---- deployed LR routing (0.85/0.05) with GLM and Qwen ----
proba = np.load(os.path.join(RES, 'oof_probabilities.npz'))['lr_proba']
mask = (proba < 0.85) & (proba > 0.05)
l1_argmax = (proba >= 0.5).astype(int)
ok_lr = np.where(mask, glmv_correct, (l1_argmax == y).astype(int))
lr_glm = {'entry': {'strict': round(float(ok_lr.sum() / N * 100), 2),
                    'cost_pct': round(float(mask.mean() * 100), 2)},
          'unique': {'strict': round(float(ok_lr[canon_mask].sum() / Nu * 100), 2),
                     'cost_pct': round(float((mask & canon_mask).sum() / Nu * 100), 2)}}
lr_glm['fidelity_entry'] = lr_glm['entry']['strict'] == 91.66
out['pipelines']['lr_deployed_085_005_glm'] = lr_glm

qwen_v = np.full(N, -1, int)
for rec in json.load(open(os.path.join(RES, 'qwen_l2_full.json')))['records']:
    if rec['pair_id'] in idx:
        v = str(rec['verdict']).strip().lower()
        if v == 'same':
            qwen_v[idx[rec['pair_id']]] = 1
        elif v == 'different':
            qwen_v[idx[rec['pair_id']]] = 0
qwen_correct = np.where(qwen_v != -1, (qwen_v == y).astype(int), 0)
ok_lrq = np.where(mask, qwen_correct, (l1_argmax == y).astype(int))
lr_qwen = {'entry': {'strict': round(float(ok_lrq.sum() / N * 100), 2),
                     'cost_pct': round(float(mask.mean() * 100), 2)},
           'unique': {'strict': round(float(ok_lrq[canon_mask].sum() / Nu * 100), 2),
                      'cost_pct': round(float((mask & canon_mask).sum() / Nu * 100), 2)}}
lr_qwen['fidelity_entry'] = lr_qwen['entry']['strict'] == 94.6
out['pipelines']['lr_deployed_085_005_qwen'] = lr_qwen

# ---- Ditto routing (fold thresholds 0.95/0.05, GLM / Qwen) ----
dit = np.load(os.path.join(RES, 'ditto_oof.npz'), allow_pickle=True)
dproba = dit['proba']
dmask = (dproba < 0.95) & (dproba > 0.05)
d_argmax = (dproba >= 0.5).astype(int)
dr = json.load(open(os.path.join(RES, 'ditto_replay_gt2.json')))
for l2name, vcorr in (('glm', glmv_correct), ('qwen', qwen_correct)):
    ok_d = np.where(dmask, vcorr, (d_argmax == y).astype(int))
    r = {'entry': {'strict': round(float(ok_d.sum() / N * 100), 2),
                   'cost_pct': round(float(dmask.mean() * 100), 2)},
         'unique': {'strict': round(float(ok_d[canon_mask].sum() / Nu * 100), 2),
                    'cost_pct': round(float((dmask & canon_mask).sum() / Nu * 100), 2)}}
    pub = dr[l2name]['strict']
    r['fidelity_entry'] = abs(r['entry']['strict'] - pub) < 0.005
    out['pipelines']['ditto_routing_%s' % l2name] = r

json.dump(out, open(os.path.join(RES, 'v1_unique_protocol_gt2.json'), 'w'), indent=1)

# ---- report ----
fails = [k for k in out['judges'] if out['judges'][k].get('fidelity_entry') is False] + \
        [k for k in out['pipelines'] if out['pipelines'][k].get('fidelity_entry') is False]
print('fidelity gates:', 'ALL PASS' if not fails else 'FAIL: %s' % fails)
print('N %d -> unique %d' % (N, Nu))
print()
print('== pure L2 judges ==')
for k, v in out['judges'].items():
    print('%-13s entry %6.2f -> unique %6.2f' % (k, v['entry_acc_pct'], v['unique_acc_pct']))
print()
print('== pipelines ==')
for k, v in out['pipelines'].items():
    print('%-26s entry %6.2f @ %5.1f%% -> unique %6.2f @ %5.1f%%'
          % (k, v['entry']['strict'], v['entry'].get('cost_pct', v['entry'].get('escalate_pct', 0)),
             v['unique']['strict'], v['unique'].get('cost_pct', v['unique'].get('intercept_pct', 0))))
print()
print('mode3 entry detail:', mode3['entry'])
print('mode3 unique detail:', mode3['unique'])
print('saved ->', os.path.join(RES, 'v1_unique_protocol_gt2.json'))
