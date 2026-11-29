#!/usr/bin/env python3
"""v1_unique_protocol2.py — unique entity-pair protocol for Table 2 (threshold
objective) and the hierarchy comparison, replicating run_experiments.py Step 8
training exactly (StandardScaler + StratifiedKFold(5, shuffle=True,
random_state=42), identical threshold selectors), then:
  1. entry-level fidelity vs results/threshold_selection_experiments.json
  2. unique-level stats (canonical entry of each duplicate entity pair)
  3. per-pair predictions dumped for every mode (archive gap: hybrid preds
     were never dumped; unified pipeline-aware came via
     mode3_unified_oof_preds.json)

Also: parity McNemar (deployed 0.85/0.05 vs pure L2) and classifier
operating points under the unique protocol.

Output: results/v1_unique_protocol2_gt2.json
"""
import json, os
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(BASE, 'results')

labeled = json.load(open(os.path.join(RES, 'scored_pairs.json')))
with open(os.path.join(RES, 'checkpoints_v3', 'glm-5-turbo_checkpoint.json')) as f:
    glm5_ckpt = json.load(f)

all_feature_names = set()
for p in labeled:
    all_feature_names.update(p['features_v2'].keys())
feature_names = sorted(all_feature_names)
X = np.array([[p['features_v2'].get(f, 0) for f in feature_names] for p in labeled])
y = np.array([p['label'] for p in labeled])
types = np.array([p['type_a'].replace('activity', 'event') for p in labeled])
pair_ids = np.array([p['pair_id'] for p in labeled])
N = len(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
TYPE_ORDER = sorted(set(types))


def verdict_to_label(verdict):
    return 1 if verdict == 'same' else (0 if verdict == 'different' else -1)


def empirical_pipeline_stats(preds, pids, gold_labels):
    total = len(gold_labels)
    l1_decided = l1_correct = l2_used = l2_correct = unresolved = 0
    for pred, pid, gold in zip(preds, pids, gold_labels):
        if pred != -1:
            l1_decided += 1
            if pred == gold:
                l1_correct += 1
        else:
            l2_used += 1
            lbl = verdict_to_label(glm5_ckpt.get(pid, {}).get('verdict', ''))
            if lbl == -1:
                unresolved += 1
            elif lbl == gold:
                l2_correct += 1
    resolved = l1_decided + l2_used - unresolved
    resolved_correct = l1_correct + l2_correct
    return {
        'total': int(total), 'resolved': int(resolved), 'unresolved': int(unresolved),
        'l1_decided': int(l1_decided), 'l1_correct': int(l1_correct),
        'l2_used': int(l2_used), 'l2_correct': int(l2_correct),
        'l1_acc_pct': (l1_correct / l1_decided * 100) if l1_decided else 0.0,
        'strict_pipeline_acc_pct': (resolved_correct / total * 100) if total else 0.0,
        'resolved_pipeline_acc_pct': (resolved_correct / resolved * 100) if resolved else 0.0,
        'intercept_pct': (l1_decided / total * 100) if total else 0.0,
    }


def apply_probability_thresholds(proba, merge_t, reject_t):
    preds = np.full(len(proba), -1)
    preds[proba >= merge_t] = 1
    preds[proba <= reject_t] = 0
    return preds


def select_thresholds(proba, y_true, min_acc=75):
    best_score = 0
    best = (0.7, 0.3)
    for mt in np.arange(0.55, 0.95, 0.05):
        for rt in np.arange(0.05, 0.45, 0.05):
            decisions = np.full(len(y_true), -1)
            decisions[proba >= mt] = 1
            decisions[proba <= rt] = 0
            decided = decisions != -1
            if decided.sum() < 5:
                continue
            correct = (decisions[decided] == y_true[decided]).sum()
            acc = correct / decided.sum() * 100
            interc = decided.sum() / len(y_true) * 100
            if acc < min_acc:
                continue
            if acc * interc > best_score:
                best_score = acc * interc
                best = (mt, rt)
    return best


def select_thresholds_empirical(proba, y_true, pids, target_mode='maximize_pipeline',
                                min_l1_acc=None, target_pipeline=None,
                                fixed_merge_t=0.6, fixed_reject_t=-0.4):
    fixed_merge_p = (fixed_merge_t + 1.0) / 2.0
    fixed_reject_p = (fixed_reject_t + 1.0) / 2.0
    best = None
    best_key = None
    grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
    candidates = []
    for mt in grid:
        for rt in grid:
            if rt >= mt:
                continue
            preds = apply_probability_thresholds(proba, mt, rt)
            stats = empirical_pipeline_stats(preds, pids, y_true)
            if stats['l1_decided'] < 5:
                continue
            if min_l1_acc is not None and stats['l1_acc_pct'] < min_l1_acc:
                continue
            candidates.append({'merge_t': mt, 'reject_t': rt, 'stats': stats})
    if not candidates:
        return fixed_merge_p, fixed_reject_p, {'selection_mode': target_mode, 'fallback': True,
                                               'reason': 'no candidate passed filters'}
    if target_mode == 'match_fixed_pipeline_max_intercept':
        if target_pipeline is None:
            raise ValueError('target_pipeline required')
        feasible = [c for c in candidates if c['stats']['strict_pipeline_acc_pct'] >= target_pipeline]
        pool = feasible if feasible else candidates
        for c in pool:
            s = c['stats']
            if feasible:
                key = (round(s['intercept_pct'], 6), round(s['strict_pipeline_acc_pct'], 6),
                       round(s['l1_acc_pct'], 6),
                       -abs(c['merge_t'] - fixed_merge_p) - abs(c['reject_t'] - fixed_reject_p))
            else:
                key = (-abs(s['strict_pipeline_acc_pct'] - target_pipeline),
                       round(s['intercept_pct'], 6), round(s['l1_acc_pct'], 6))
            if best_key is None or key > best_key:
                best_key = key
                best = c
    else:
        for c in candidates:
            s = c['stats']
            key = (round(s['strict_pipeline_acc_pct'], 6), round(s['intercept_pct'], 6),
                   round(s['l1_acc_pct'], 6),
                   -abs(c['merge_t'] - fixed_merge_p) - abs(c['reject_t'] - fixed_reject_p))
            if best_key is None or key > best_key:
                best_key = key
                best = c
    meta = {'selection_mode': target_mode, 'fallback': False,
            'candidate_count': len(candidates)}
    if target_pipeline is not None:
        meta['target_pipeline'] = round(target_pipeline, 4)
    return best['merge_t'], best['reject_t'], {**meta, **best['stats']}


# ---- fixed reference ----
fixed_preds = np.array([1 if p['l1_decision_v2'] == 'merge' else
                         (0 if p['l1_decision_v2'] == 'reject' else -1) for p in labeled])
fixed_empirical = empirical_pipeline_stats(fixed_preds, pair_ids, y)

# ---- canonical mask ----
from collections import defaultdict
_groups = defaultdict(list)
for _i, _p in enumerate(labeled):
    _groups[frozenset((_p['vid_a'], _p['vid_b']))].append(_i)
canon_mask = np.zeros(N, bool)
for _g in _groups.values():
    canon_mask[_g[0]] = True
canon_idx = np.where(canon_mask)[0]
Nu = len(canon_idx)

MODES = ('legacy', 'aligned', 'match_fixed', 'empirical')

# ---- unified LR ----
unified_preds = {m: np.full(N, -1) for m in MODES}
unified_thresholds = {m: [] for m in MODES}
for train_idx, test_idx in skf.split(X_scaled, y):
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_scaled[train_idx], y[train_idx])
    proba_train = lr.predict_proba(X_scaled[train_idx])[:, 1]
    train_pair_ids = pair_ids[train_idx]
    th = {}
    th['legacy'] = select_thresholds(proba_train, y[train_idx])
    th['empirical'] = select_thresholds_empirical(
        proba_train, y[train_idx], train_pair_ids, 'maximize_pipeline', min_l1_acc=75)[:2]
    th['match_fixed'] = select_thresholds_empirical(
        proba_train, y[train_idx], train_pair_ids, 'match_fixed_pipeline_max_intercept',
        min_l1_acc=75, target_pipeline=fixed_empirical['strict_pipeline_acc_pct'])[:2]
    th['aligned'] = (0.8, 0.3)
    for m in MODES:
        unified_thresholds[m].append({'merge_t': float(th[m][0]), 'reject_t': float(th[m][1])})
        proba = lr.predict_proba(X_scaled[test_idx])[:, 1]
        unified_preds[m][test_idx] = apply_probability_thresholds(proba, th[m][0], th[m][1])

# ---- hybrid (per-type, min_samples=50, unified fallback) ----
hybrid_preds = {m: np.full(N, -1) for m in MODES}
hybrid_thresholds = {m: [] for m in MODES}
for train_idx, test_idx in skf.split(X_scaled, y):
    lr_u = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr_u.fit(X_scaled[train_idx], y[train_idx])
    proba_train_u = lr_u.predict_proba(X_scaled[train_idx])[:, 1]
    train_pair_ids = pair_ids[train_idx]
    u_th = {}
    u_th['legacy'] = select_thresholds(proba_train_u, y[train_idx])
    u_th['empirical'] = select_thresholds_empirical(
        proba_train_u, y[train_idx], train_pair_ids, 'maximize_pipeline', min_l1_acc=75)[:2]
    u_th['match_fixed'] = select_thresholds_empirical(
        proba_train_u, y[train_idx], train_pair_ids, 'match_fixed_pipeline_max_intercept',
        min_l1_acc=75, target_pipeline=fixed_empirical['strict_pipeline_acc_pct'])[:2]
    u_th['aligned'] = (0.8, 0.3)
    for t in TYPE_ORDER:
        train_mask = types[train_idx] == t
        test_mask = types[test_idx] == t
        global_test = test_idx[test_mask]
        if len(global_test) == 0:
            continue
        X_test_t = X_scaled[test_idx][test_mask]
        if train_mask.sum() >= 50:
            X_tr = X_scaled[train_idx][train_mask]
            y_tr = y[train_idx][train_mask]
            pids_tr = train_pair_ids[train_mask]
            lr_t = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
            lr_t.fit(X_tr, y_tr)
            proba_tr = lr_t.predict_proba(X_tr)[:, 1]
            th = {}
            th['legacy'] = select_thresholds(proba_tr, y_tr)
            th['empirical'] = select_thresholds_empirical(
                proba_tr, y_tr, pids_tr, 'maximize_pipeline', min_l1_acc=75)[:2]
            th['match_fixed'] = select_thresholds_empirical(
                proba_tr, y_tr, pids_tr, 'match_fixed_pipeline_max_intercept',
                min_l1_acc=75, target_pipeline=fixed_empirical['strict_pipeline_acc_pct'])[:2]
            th['aligned'] = (0.8, 0.3)
            proba = lr_t.predict_proba(X_test_t)[:, 1]
            source = 'per_type'
        else:
            proba = lr_u.predict_proba(X_test_t)[:, 1]
            th = u_th
            source = 'unified_fallback'
        for m in MODES:
            hybrid_thresholds[m].append({'type': t, 'source': source,
                                         'merge_t': float(th[m][0]), 'reject_t': float(th[m][1])})
            hybrid_preds[m][global_test] = apply_probability_thresholds(proba, th[m][0], th[m][1])

# ---- stats: entry fidelity + unique ----
out = {'n_entries': N, 'n_unique': Nu,
       'fixed_reference': {'entry': {k: round(v, 1) if isinstance(v, float) else v
                                     for k, v in fixed_empirical.items()},
                           'unique': {k: round(v, 1) if isinstance(v, float) else v
                                      for k, v in empirical_pipeline_stats(
                                          fixed_preds[canon_idx], pair_ids[canon_idx], y[canon_idx]).items()}}}
arch = json.load(open(os.path.join(RES, 'threshold_selection_experiments.json')))
fails = []
for family, preds_d in (('unified', unified_preds), ('hybrid', hybrid_preds)):
    out[family] = {}
    for m in MODES:
        e = empirical_pipeline_stats(preds_d[m], pair_ids, y)
        u = empirical_pipeline_stats(preds_d[m][canon_idx], pair_ids[canon_idx], y[canon_idx])
        out[family][m] = {
            'thresholds': unified_thresholds[m] if family == 'unified' else hybrid_thresholds[m],
            'entry': {k: round(v, 1) if isinstance(v, float) else v for k, v in e.items()},
            'unique': {k: round(v, 1) if isinstance(v, float) else v for k, v in u.items()},
        }
        # fidelity vs archived (mode naming: legacy->? aligned->mode_1, match_fixed->mode_2, empirical->mode_3)
        arch_mode = {'aligned': 'mode_1_probability_aligned_to_fixed',
                     'match_fixed': 'mode_2_match_fixed_pipeline_max_intercept',
                     'empirical': 'mode_3_maximize_empirical_pipeline'}.get(m)
        if arch_mode:
            a = arch[arch_mode][family]
            for stat in ('l1_acc_pct', 'strict_pipeline_acc_pct', 'intercept_pct'):
                if abs(a[stat] - round(e[stat], 1)) > 0.05:
                    fails.append('%s/%s/%s: arch %.1f vs replay %.1f' % (family, m, stat, a[stat], e[stat]))

# ---- parity McNemar unique: deployed 0.85/0.05 vs pure L2 ----
oof = np.load(os.path.join(RES, 'oof_probabilities.npz'))['lr_proba']
glmv = np.full(N, -1)
for _i, _p in enumerate(labeled):
    glmv[_i] = verdict_to_label(glm5_ckpt.get(_p['pair_id'], {}).get('verdict', ''))
mask = (oof < 0.85) & (oof > 0.05)
l1_arg = (oof >= 0.5).astype(int)
ours = np.where(mask, glmv, l1_arg)
pure = glmv
cu = canon_idx
b = int(((ours[cu] == y[cu]) & (pure[cu] != y[cu])).sum())
c = int(((ours[cu] != y[cu]) & (pure[cu] == y[cu])).sum())
from math import comb
n_mn = b + c
p_two = sum(comb(n_mn, k) for k in range(min(b, c) + 1, n_mn)) * 2 / 2 ** n_mn if n_mn else 1.0
p_two = min(p_two, 1.0)
out['parity_mcnemar_unique'] = {'b_l1_only_correct': b, 'c_l2_only_correct': c,
                                'p_two_sided': round(p_two, 4),
                                'ours_acc': round(float((ours[cu] == y[cu]).mean() * 100), 2),
                                'pure_acc': round(float((pure[cu] == y[cu]).mean() * 100), 2)}

# ---- classifier operating points unique ----
co = json.load(open(os.path.join(RES, 'classifier_operating_points_gt2.json')))
cop = {}
for cl in ('unified_lr', 'random_forest', 'fixed_l1'):
    src = co[cl]
    if cl == 'fixed_l1':
        score = np.array([p['l1_score_v2'] for p in labeled])
        pv = np.full(N, -1)
        pv[score >= src['merge_t']] = 1
        pv[score <= src['reject_t']] = 0
    else:
        pv_oof = np.array(co['oof_probabilities']['rf' if cl == 'random_forest' else 'lr'])
        pv = np.full(N, -1)
        pv[pv_oof >= src['merge_t']] = 1
        pv[pv_oof <= src['reject_t']] = 0
    e = empirical_pipeline_stats(pv, pair_ids, y)
    u = empirical_pipeline_stats(pv[canon_idx], pair_ids[canon_idx], y[canon_idx])
    cop[cl] = {'entry': {k: round(v, 1) if isinstance(v, float) else v for k, v in e.items()},
               'unique': {k: round(v, 1) if isinstance(v, float) else v for k, v in u.items()}}
    for stat in ('l1_accuracy', 'interception', 'pipeline_strict'):
        if abs(src[stat] - round(e[stat.replace('pipeline_strict', 'strict_pipeline_acc_pct')
                                 if stat == 'pipeline_strict' else
                                 ('l1_acc_pct' if stat == 'l1_accuracy' else 'intercept_pct')], 1)) > 0.05:
            fails.append('cop/%s/%s' % (cl, stat))
out['classifier_operating_points'] = cop

out['fidelity_fails'] = fails

# ---- per-type L1 accuracy (fixed / unified legacy / hybrid legacy), entry + unique ----
arch_pt = json.load(open(os.path.join(RES, 'per_type_accuracy.json')))
per_type_out = {}
for t in sorted(set(types.tolist())):
    mask = types == t
    row = {'n_pairs': int(mask.sum()), 'n_unique': int((mask & canon_mask).sum())}
    for name, preds in (('fixed', fixed_preds), ('unified', unified_preds['legacy']),
                        ('hybrid', hybrid_preds['legacy'])):
        m = mask & (preds != -1)
        mu = m & canon_mask
        e = (preds[m] == y[m]).mean() * 100
        u = (preds[mu] == y[mu]).mean() * 100
        row[name] = {'entry_acc': round(float(e), 1), 'unique_acc': round(float(u), 1),
                     'entry_n': int(m.sum()), 'unique_n': int(mu.sum())}
        key = {'fixed': 'fixed_acc', 'unified': 'unified_acc', 'hybrid': 'hybrid_acc'}[name]
        if t in arch_pt and abs(arch_pt[t][key] - round(float(e), 1)) > 0.05:
            fails.append('per_type/%s/%s: arch %.1f vs replay %.1f' % (t, name, arch_pt[t][key], e))
    per_type_out[t] = row
out['per_type_l1'] = per_type_out

# ---- per-pair predictions dump (archive gap: hybrid/all-mode preds never dumped) ----
out['per_pair_preds'] = {
    'pair_ids': [str(p) for p in pair_ids],
    'unified': {m: [int(v) for v in unified_preds[m]] for m in MODES},
    'hybrid': {m: [int(v) for v in hybrid_preds[m]] for m in MODES},
    'fixed': [int(v) for v in fixed_preds],
    'canon_mask': [bool(v) for v in canon_mask],
}

json.dump(out, open(os.path.join(RES, 'v1_unique_protocol2_gt2.json'), 'w'), indent=1)

print('fidelity:', 'ALL PASS' if not fails else fails)
print('N %d unique %d' % (N, Nu))
print('\n== threshold-objective table (l1_acc / intercept / strict) ==')
print('fixed    entry  %.1f/%.1f/%.1f  unique  %.1f/%.1f/%.1f'
      % (out['fixed_reference']['entry']['l1_acc_pct'], out['fixed_reference']['entry']['intercept_pct'],
         out['fixed_reference']['entry']['strict_pipeline_acc_pct'],
         out['fixed_reference']['unique']['l1_acc_pct'], out['fixed_reference']['unique']['intercept_pct'],
         out['fixed_reference']['unique']['strict_pipeline_acc_pct']))
for family in ('unified', 'hybrid'):
    for m in MODES:
        r = out[family][m]
        print('%-8s %-11s entry  %.1f/%.1f/%.1f  unique  %.1f/%.1f/%.1f'
              % (family, m, r['entry']['l1_acc_pct'], r['entry']['intercept_pct'],
                 r['entry']['strict_pipeline_acc_pct'],
                 r['unique']['l1_acc_pct'], r['unique']['intercept_pct'],
                 r['unique']['strict_pipeline_acc_pct']))
print('\nparity McNemar unique:', json.dumps(out['parity_mcnemar_unique']))
print('\nclassifier operating points:')
for cl, r in cop.items():
    print('%-13s entry  %.1f/%.1f/%.1f  unique  %.1f/%.1f/%.1f'
          % (cl, r['entry']['l1_acc_pct'], r['entry']['intercept_pct'],
             r['entry']['strict_pipeline_acc_pct'],
             r['unique']['l1_acc_pct'], r['unique']['intercept_pct'],
             r['unique']['strict_pipeline_acc_pct']))
print('saved ->', os.path.join(RES, 'v1_unique_protocol2_gt2.json'))
